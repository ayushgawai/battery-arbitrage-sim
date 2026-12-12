"""DAgger (Dataset Aggregation) imitation-learning pipeline.

Rolls out a policy, labels each state with the expert action
(optimal MPC), aggregates the dataset, and re-trains the learner.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from battery_arbitrage.battery import Battery
from battery_arbitrage.prices import PriceData
from battery_arbitrage.policies import MPCValueFunction, OptimalPolicy, Policy
from battery_arbitrage.da_simulator import DASimulator

logger = logging.getLogger(__name__)


class DAggerPipeline:
    """DAgger training loop for battery dispatch imitation.

    Parameters
    ----------
    battery : Battery
    price_data : PriceData
    n_iterations : int
        Number of DAgger rounds.
    n_episodes_per_iter : int
        Roll-outs per iteration.
    output_dir : str | Path
        Directory for saving datasets and checkpoints.
    """

    def __init__(
        self,
        battery: Battery,
        price_data: PriceData,
        n_iterations: int = 10,
        n_episodes_per_iter: int = 5,
        output_dir: str | Path = "output",
    ):
        self.battery = battery
        self.price_data = price_data
        self.n_iterations = n_iterations
        self.n_episodes_per_iter = n_episodes_per_iter
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.expert = OptimalPolicy(battery, price_data)
        self.learner = MPCValueFunction(power_mw=battery.power_mw)

        self.dataset_X: list[np.ndarray] = []
        self.dataset_y: list[np.ndarray] = []
        self.history: list[dict[str, Any]] = []

    def _extract_features(self, soc: float, da_price: float, rt_price: float) -> np.ndarray:
        """Feature vector for the learner."""
        return np.array([soc, da_price - rt_price], dtype=np.float64)

    def _build_dataset(self) -> tuple[np.ndarray, np.ndarray]:
        """Convert collected samples to training arrays."""
        if not self.dataset_X:
            return np.empty((0, 2)), np.empty(0)
        X = np.vstack(self.dataset_X)
        y = np.concatenate(self.dataset_y)
        return X, y

    def _train_learner(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit a linear model expert_actions ~ features (ordinary least squares)."""
        if len(X) < 3:
            logger.warning("Too few samples (%d) for training", len(X))
            return
        # Add bias column
        ones = np.ones((X.shape[0], 1))
        Xb = np.hstack([X, ones])
        w, _, _, _ = np.linalg.lstsq(Xb, y, rcond=None)
        self.learner.set_weights(w)

    def _evaluate_learner(self) -> dict[str, float]:
        """Evaluate the learner on the full episode and return revenue."""
        sim = DASimulator(self.battery, self.price_data, self.learner)
        res = sim.run()
        return {"revenue": res["total_revenue"], "final_soc": res["final_soc"]}

    def run(self) -> dict[str, Any]:
        """Execute the full DAgger loop.

        Returns
        -------
        dict with final dataset, learner weights, and training history.
        """
        for it in range(self.n_iterations):
            logger.info("DAgger iteration %d / %d", it + 1, self.n_iterations)

            for ep in range(self.n_episodes_per_iter):
                self.battery.reset()
                self.expert.set_time(0)
                self.learner.reset()

                for t in range(self.price_data.n_steps):
                    soc = self.battery.soc
                    da_p = self.price_data.da_price[t]
                    rt_p = self.price_data.rt_price[t]
                    future_da = self.price_data.da_price[t + 1 :] if t + 1 < self.price_data.n_steps else np.array([])
                    future_rt = self.price_data.rt_price[t + 1 :] if t + 1 < self.price_data.n_steps else np.array([])

                    # Expert labels every state (DAgger correction step)
                    expert_action = self.expert.act(soc, da_p, rt_p, future_da, future_rt)

                    # Learner acts
                    learner_action = self.learner.act(soc, da_p, rt_p, future_rt, future_rt)

                    features = self._extract_features(soc, da_p, rt_p)
                    self.dataset_X.append(features)
                    self.dataset_y.append(np.array([expert_action], dtype=np.float64))

                    # Step battery with learner action
                    self.battery.step(learner_action, self.price_data.timesteps_h)

            # Re-train on aggregated dataset
            X, y = self._build_dataset()
            self._train_learner(X, y)

            # Evaluate
            eval_res = self._evaluate_learner()
            eval_res["iteration"] = it + 1
            eval_res["dataset_size"] = len(self.dataset_X)
            self.history.append(eval_res)
            logger.info("  revenue=%.2f  dataset=%d", eval_res["revenue"], eval_res["dataset_size"])

            self._save_checkpoint(it)

        # Save final dataset
        self._save_dataset()

        return {
            "learner_weights": self.learner.weights.tolist(),
            "dataset_size": len(self.dataset_X),
            "history": self.history,
        }

    def _save_checkpoint(self, iteration: int) -> None:
        path = self.output_dir / f"dagger_iter_{iteration + 1}.json"
        X, y = self._build_dataset()
        payload = {
            "iteration": iteration + 1,
            "weights": self.learner.weights.tolist(),
            "dataset_size": len(X),
            "revenue": self.history[-1]["revenue"],
        }
        path.write_text(json.dumps(payload, indent=2))

    def _save_dataset(self) -> None:
        X, y = self._build_dataset()
        np.savez(self.output_dir / "dagger_dataset.npz", X=X, y=y)
