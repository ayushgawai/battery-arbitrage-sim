"""Dispatch policies for battery energy storage.

Policies
--------
* RuleBasedPolicy  -- threshold-based charge/discharge rules
* OptimalPolicy    -- full lookahead MPC with known future prices
* MPCValueFunction -- approximated value-function policy (learned)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from battery_arbitrage.battery import Battery
    from battery_arbitrage.prices import PriceData


class Policy(ABC):
    """Abstract base for all dispatch policies."""

    @abstractmethod
    def act(
        self,
        soc: float,
        da_price: float,
        rt_price: float,
        future_da_prices: np.ndarray | None = None,
        future_rt_prices: np.ndarray | None = None,
    ) -> float:
        """Return the dispatch power in MW.

        Positive = charge, negative = discharge.
        """
        ...

    def reset(self) -> None:
        """Reset any internal state at episode start."""


class RuleBasedPolicy(Policy):
    """Simple threshold-based arbitrage rule.

    Charges when price is below a low threshold and discharges
    when above a high threshold.  Designed as a naive baseline.
    """

    def __init__(
        self,
        charge_threshold: float = 25.0,
        discharge_threshold: float = 50.0,
        power_mw: float = 25.0,
        min_soc: float = 0.05,
        max_soc: float = 0.95,
    ):
        self.charge_threshold = charge_threshold
        self.discharge_threshold = discharge_threshold
        self.power_mw = power_mw
        self.min_soc = min_soc
        self.max_soc = max_soc

    def act(
        self,
        soc: float,
        da_price: float,
        rt_price: float,
        future_da_prices: np.ndarray | None = None,
        future_rt_prices: np.ndarray | None = None,
    ) -> float:
        price = rt_price
        if price <= self.charge_threshold and soc < self.max_soc:
            return self.power_mw
        if price >= self.discharge_threshold and soc > self.min_soc:
            return -self.power_mw
        return 0.0


class OptimalPolicy(Policy):
    """Full-lookahead optimal dispatch via dynamic programming.

    Solves the finite-horizon optimal control problem exactly using
    backward induction over a discretised SOC grid.  This is the
    theoretical upper bound on arbitrage revenue.
    """

    def __init__(
        self,
        battery: "Battery",
        price_data: "PriceData",
        soc_bins: int = 51,
        power_bins: int = 5,
        discount: float = 1.0,
    ):
        self.battery = battery
        self.price_data = price_data
        self.soc_bins = soc_bins
        self.power_bins = power_bins
        self.discount = discount
        self.value_table: np.ndarray | None = None
        self.action_table: np.ndarray | None = None
        self._precompute()

    def _precompute(self) -> None:
        """Build value and action tables via backward induction."""
        pd = self.price_data
        n = pd.n_steps
        soc_grid = np.linspace(0.0, 1.0, self.soc_bins)
        # Discretise power actions
        power_grid = np.linspace(-self.battery.power_mw, self.battery.power_mw, self.power_bins)
        # Include zero action
        if 0.0 not in power_grid:
            power_grid = np.append(power_grid, 0.0)
            power_grid = np.unique(np.sort(power_grid))

        cap = self.battery.capacity_mwh
        eff_chg = self.battery.eff_chg
        eff_dis = self.battery.eff_dis

        # Pre-compute next-SOC transitions
        def next_soc(soc, p):
            dt = pd.timesteps_h
            if p >= 0:
                delta = (p * dt * eff_chg) / cap
            else:
                delta = (p * dt / eff_dis) / cap
            return np.clip(soc + delta, 0.0, 1.0)

        # Transition cost (revenue = -cost)
        def reward(soc, p, t):
            price = pd.rt_price[t]
            return price * (-p) * pd.timesteps_h

        V = np.zeros((n + 1, self.soc_bins))
        A = np.zeros((n, self.soc_bins))

        for t in range(n - 1, -1, -1):
            for i, s in enumerate(soc_grid):
                best_val = -np.inf
                best_a = 0.0
                for p in power_grid:
                    ns = next_soc(s, p)
                    # Interpolate future value
                    j = np.clip(int(ns * (self.soc_bins - 1)), 0, self.soc_bins - 1)
                    future = V[t + 1, j]
                    val = reward(s, p, t) + self.discount * future
                    if val > best_val:
                        best_val = val
                        best_a = p
                V[t, i] = best_val
                A[t, i] = best_a

        self.value_table = V
        self.action_table = A
        self.soc_grid = soc_grid

    def act(
        self,
        soc: float,
        da_price: float,
        rt_price: float,
        future_da_prices: np.ndarray | None = None,
        future_rt_prices: np.ndarray | None = None,
    ) -> float:
        if self.action_table is None:
            return 0.0
        t = getattr(self, "_current_t", 0)
        i = int(np.clip(round(soc * (self.soc_bins - 1)), 0, self.soc_bins - 1))
        return self.action_table[t, i]

    def set_time(self, t: int) -> None:
        """Set the current time index for look-up."""
        self._current_t = t


class MPCValueFunction(Policy):
    """Model-predictive control with an approximated value function.

    Uses a linear value function V(soc) = a * soc + b estimated from
    roll-outs.  Suitable for imitation learning / DAgger.
    """

    def __init__(self, weights: np.ndarray | None = None, power_mw: float = 25.0):
        self.weights = weights if weights is not None else np.array([0.0, 0.0])
        self.power_mw = power_mw

    def set_weights(self, weights: np.ndarray) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)

    def act(
        self,
        soc: float,
        da_price: float,
        rt_price: float,
        future_da_prices: np.ndarray | None = None,
        future_rt_prices: np.ndarray | None = None,
    ) -> float:
        price = rt_price
        if future_rt_prices is not None and len(future_rt_prices) > 0:
            avg_future = np.mean(future_rt_prices)
            price = 0.5 * price + 0.5 * avg_future

        spread = price - self.weights[1]  # intercept acts as threshold offset
        # Value gradient w.r.t. SOC
        val_grad = self.weights[0]

        if spread > val_grad and soc < 0.9:
            return self.power_mw
        if spread < -val_grad and soc > 0.1:
            return -self.power_mw
        return 0.0
