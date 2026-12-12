"""Real-time arbitrage simulator.

Executes dispatches in the RT market at realised prices, with sub-hourly
resolution supported via multiple RT prices per DA interval.
"""

from __future__ import annotations

import numpy as np

from battery_arbitrage.prices import PriceData
from battery_arbitrage.policies import Policy
from battery_arbitrage.battery import Battery


class RTSimulator:
    """Simulates RT market participation for a single episode."""

    def __init__(
        self,
        battery: Battery,
        price_data: PriceData,
        policy: Policy,
        rt_quants_per_da: int = 4,
        seed: int | None = None,
    ):
        self.battery = battery
        self.price_data = price_data
        self.policy = policy
        self.rt_quants_per_da = rt_quants_per_da
        self.rng = np.random.default_rng(seed)

    def run(self) -> dict:
        """Run one episode in the RT market.

        Returns
        -------
        dict
            Revenue, SOC trajectory, dispatch, and metrics.
        """
        pd = self.price_data
        n = pd.n_steps
        dt_h = pd.timesteps_h / self.rt_quants_per_da
        total_steps = n * self.rt_quants_per_da
        soc_traj = np.zeros(total_steps + 1)
        dispatch = np.zeros(total_steps)
        revenue = np.zeros(total_steps)
        soc_traj[0] = self.battery.soc
        self.policy.reset()
        self.battery.reset()

        rt_sub = self._subsample_rt(pd.rt_price, self.rt_quants_per_da)

        for t in range(total_steps):
            price = rt_sub[t]
            p = self.policy.act(
                soc=soc_traj[t],
                da_price=0.0,
                rt_price=price,
                future_rt_prices=rt_sub[t + 1 :] if t + 1 < total_steps else np.array([]),
            )
            new_soc = self.battery.step(p, dt_h)
            soc_traj[t + 1] = new_soc
            dispatch[t] = p
            revenue[t] = -p * price * dt_h

        total_revenue = float(np.sum(revenue))
        return {
            "total_revenue": total_revenue,
            "soc_trajectory": soc_traj,
            "dispatch_mw": dispatch,
            "revenue_per_quant": revenue,
            "final_soc": float(soc_traj[-1]),
            "mean_soc": float(np.mean(soc_traj)),
            "total_discharged_mwh": float(np.sum(np.maximum(0, -dispatch) * dt_h)),
            "total_charged_mwh": float(np.sum(np.maximum(0, dispatch) * dt_h)),
        }

    @staticmethod
    def _subsample_rt(rt_prices: np.ndarray, n_quants: int) -> np.ndarray:
        """Sub-sample RT prices to higher resolution within each DA interval."""
        out = []
        for p in rt_prices:
            # Add micro-variations around the RT LMP
            base = p
            for _ in range(n_quants):
                out.append(base * (1.0 + np.random.uniform(-0.02, 0.02)))
        return np.array(out)
