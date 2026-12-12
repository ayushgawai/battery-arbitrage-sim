"""Battery energy storage system model with physical constraints."""

from __future__ import annotations

import numpy as np


class Battery:
    """Grid-tied battery storage with realistic physical constraints."""

    def __init__(
        self,
        capacity_mwh: float = 100.0,
        power_mw: float = 25.0,
        eff_chg: float = 0.92,
        eff_dis: float = 0.92,
        initial_soc: float = 0.5,
        min_soc: float = 0.05,
        max_soc: float = 0.95,
        degradation_per_cycle: float = 0.0001,
    ):
        if not (0.0 <= initial_soc <= 1.0):
            raise ValueError("initial_soc must be in [0, 1]")
        if not (0.0 < eff_chg <= 1.0) or not (0.0 < eff_dis <= 1.0):
            raise ValueError("efficiencies must be in (0, 1]")

        self.capacity_mwh = capacity_mwh
        self.power_mw = power_mw
        self.eff_chg = eff_chg
        self.eff_dis = eff_dis
        self.initial_soc = initial_soc
        self.min_soc = min_soc
        self.max_soc = max_soc
        self.degradation_per_cycle = degradation_per_cycle
        self.cycles = 0.0

    def reset(self, initial_soc: float | None = None) -> None:
        """Reset SOC to initial value."""
        if initial_soc is not None:
            if not (0.0 <= initial_soc <= 1.0):
                raise ValueError("initial_soc must be in [0, 1]")
            self.initial_soc = initial_soc
        self.cycles = 0.0

    def step(self, power_mw: float, duration_h: float = 1.0) -> float:
        """Apply power dispatch and return new SOC.

        Positive power charges, negative power discharges.
        """
        clamped = np.clip(power_mw, -self.power_mw, self.power_mw)
        energy = clamped * duration_h

        if energy > 0:
            # charging: some energy lost to inefficiency
            soc_change = (energy * self.eff_chg) / self.capacity_mwh
        elif energy < 0:
            # discharging: available energy reduced by inefficiency
            soc_change = (energy / self.eff_dis) / self.capacity_mwh
        else:
            soc_change = 0.0

        current_soc = self.initial_soc + soc_change
        current_soc = np.clip(current_soc, self.min_soc, self.max_soc)

        # Track cycle wear
        self.cycles += abs(clamped) * duration_h / (2.0 * self.capacity_mwh)
        degradation = 1.0 - self.degradation_per_cycle * self.cycles
        self.capacity_mwh = max(10.0, self.capacity_mwh * max(degradation, 0.5))

        self.initial_soc = current_soc
        return current_soc

    @property
    def soc(self) -> float:
        return self.initial_soc

    @property
    def energy_mwh(self) -> float:
        return self.initial_soc * self.capacity_mwh
