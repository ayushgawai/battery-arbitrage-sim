"""Backtest automation with policy-regression checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from battery_arbitrage.battery import Battery
from battery_arbitrage.prices import PriceData
from battery_arbitrage.policies import Policy
from battery_arbitrage.da_simulator import DASimulator
from battery_arbitrage.rt_simulator import RTSimulator

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Container for a single backtest result."""
    policy_name: str
    market: str
    total_revenue: float
    mean_soc: float
    std_soc: float
    total_charged_mwh: float
    total_discharged_mwh: float
    round_trip_efficiency: float
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy_name,
            "market": self.market,
            "revenue": self.total_revenue,
            "mean_soc": self.mean_soc,
            "std_soc": self.std_soc,
            "charged_mwh": self.total_charged_mwh,
            "discharged_mwh": self.total_discharged_mwh,
            "rt_efficiency": self.round_trip_efficiency,
        }


class BacktestEngine:
    """Run back-tests and check for policy regressions."""

    def __init__(
        self,
        battery: Battery,
        price_data: PriceData,
    ):
        self.battery = battery
        self.price_data = price_data
        self.results: list[BacktestResult] = []

    def run_policy(self, policy: Policy, market: str = "DA", **kwargs) -> BacktestResult:
        """Run a single policy in either DA or RT market.

        Parameters
        ----------
        policy : Policy
        market : str
            "DA" or "RT".
        **kwargs
            Extra simulator args.

        Returns
        -------
        BacktestResult
        """
        if market.upper() == "DA":
            sim = DASimulator(self.battery, self.price_data, policy, **kwargs)
            res = sim.run()
            rte = (
                res["total_discharged_mwh"] / res["total_charged_mwh"]
                if res["total_charged_mwh"] > 0
                else 0.0
            )
            result = BacktestResult(
                policy_name=policy.__class__.__name__,
                market="DA",
                total_revenue=res["total_revenue"],
                mean_soc=res["mean_soc"],
                std_soc=float(np.std(res["soc_trajectory"])),
                total_charged_mwh=res["total_charged_mwh"],
                total_discharged_mwh=res["total_discharged_mwh"],
                round_trip_efficiency=rte,
                detail=res,
            )
        else:
            sim = RTSimulator(self.battery, self.price_data, policy, **kwargs)
            res = sim.run()
            rte = (
                res["total_discharged_mwh"] / res["total_charged_mwh"]
                if res["total_charged_mwh"] > 0
                else 0.0
            )
            result = BacktestResult(
                policy_name=policy.__class__.__name__,
                market="RT",
                total_revenue=res["total_revenue"],
                mean_soc=res["mean_soc"],
                std_soc=float(np.std(res["soc_trajectory"])),
                total_charged_mwh=res["total_charged_mwh"],
                total_discharged_mwh=res["total_discharged_mwh"],
                round_trip_efficiency=rte,
                detail=res,
            )

        self.results.append(result)
        return result

    def check_regression(
        self,
        new_result: BacktestResult,
        baseline_result: BacktestResult,
        revenue_tolerance: float = 0.05,
    ) -> bool:
        """Return True if new policy regresses by more than ``revenue_tolerance``
        relative to baseline.

        Parameters
        ----------
        new_result : BacktestResult
        baseline_result : BacktestResult
        revenue_tolerance : float
            Fractional drop allowed (0.05 = 5 %).

        Returns
        -------
        bool
            True if a regression is detected.
        """
        if baseline_result.total_revenue == 0:
            return new_result.total_revenue < 0
        rel_drop = (baseline_result.total_revenue - new_result.total_revenue) / abs(
            baseline_result.total_revenue
        )
        if rel_drop > revenue_tolerance:
            logger.warning(
                "REGRESSION: %s revenue %.2f vs baseline %.2f (%.1f%% drop)",
                new_result.policy_name,
                new_result.total_revenue,
                baseline_result.total_revenue,
                rel_drop * 100,
            )
            return True
        return False

    def compare(self, policies: list[Policy], market: str = "DA") -> list[BacktestResult]:
        """Run all policies and return results."""
        results = []
        for policy in policies:
            results.append(self.run_policy(policy, market=market))
        return results

    def summary(self) -> str:
        """ASCII table of results."""
        if not self.results:
            return "No results."
        lines = []
        lines.append(f"{'Policy':<30} {'Market':<6} {'Revenue':>10} {'RT Eff':>8}")
        lines.append("-" * 58)
        for r in self.results:
            lines.append(
                f"{r.policy_name:<30} {r.market:<6} {r.total_revenue:>10.2f} "
                f"{r.round_trip_efficiency:>8.2%}"
            )
        return "\n".join(lines)
