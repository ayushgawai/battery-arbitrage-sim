"""Day-ahead arbitrage simulator.

Submits charge/discharge schedules in the DA market, then executes
them against realised RT prices, accounting for forecast error.
"""

from __future__ import annotations

import numpy as np

from battery_arbitrage.prices import PriceData
from battery_arbitrage.policies import Policy
from battery_arbitrage.battery import Battery


class DASimulator:
    """Simulates DA market participation for a single episode."""

    def __init__(
        self,
        battery: Battery,
        price_data: PriceData,
        policy: Policy,
        forecast_noise_std: float = 5.0,
        seed: int | None = None,
    ):
        self.battery = battery
        self.price_data = price_data
        self.policy = policy
        self.forecast_noise_std = forecast_noise_std
        self.rng = np.random.default_rng(seed)

    def run(self) -> dict:
        """Run one week-long episode in DA market.

        Returns
        -------
        dict
            Revenue, SOC trajectory, dispatch schedule, and metrics.
        """
        pd = self.price_data
        n = pd.n_steps
        soc_traj = np.zeros(n + 1)
        dispatch = np.zeros(n)
        revenue = np.zeros(n)
        soc_traj[0] = self.battery.soc
        self.policy.reset()
        self.battery.reset()

        for t in range(n):
            # Policy sees DA price (known) + forecast RT
            forecast_rt = pd.rt_price[t] + self.rng.normal(0, self.forecast_noise_std)
            p = self.policy.act(
                soc=soc_traj[t],
                da_price=pd.da_price[t],
                rt_price=pd.rt_price[t],
                future_da_prices=pd.da_price[t + 1 :] if t + 1 < n else np.array([]),
                future_rt_prices=np.full(max(0, n - t - 1), forecast_rt),
            )
            # DA market: dispatch at DA price
            new_soc = self.battery.step(p, pd.timesteps_h)
            soc_traj[t + 1] = new_soc
            dispatch[t] = p
            revenue[t] = -p * pd.da_price[t] * pd.timesteps_h

        total_revenue = float(np.sum(revenue))
        return {
            "total_revenue": total_revenue,
            "soc_trajectory": soc_traj,
            "dispatch_mw": dispatch,
            "revenue_per_hour": revenue,
            "final_soc": float(soc_traj[-1]),
            "mean_soc": float(np.mean(soc_traj)),
            "total_discharged_mwh": float(np.sum(np.maximum(0, -dispatch) * pd.timesteps_h)),
            "total_charged_mwh": float(np.sum(np.maximum(0, dispatch) * pd.timesteps_h)),
        }
