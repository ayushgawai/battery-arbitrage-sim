"""Price data generation and loading for day-ahead and real-time markets."""

from __future__ import annotations

import numpy as np
from typing import Self


class PriceData:
    """Container for synchronized DA and RT price time series."""

    def __init__(
        self,
        da_price: np.ndarray,
        rt_price: np.ndarray,
        timesteps_h: float = 1.0,
    ):
        if len(da_price) != len(rt_price):
            raise ValueError("DA and RT price arrays must have equal length")
        if len(da_price) == 0:
            raise ValueError("Price arrays must not be empty")
        self.da_price = np.asarray(da_price, dtype=np.float64)
        self.rt_price = np.asarray(rt_price, dtype=np.float64)
        self.timesteps_h = timesteps_h
        self.n_steps = len(da_price)

    @classmethod
    def generate(
        cls,
        n_steps: int = 168,
        seed: int | None = None,
        timesteps_h: float = 1.0,
        da_noise_scale: float = 5.0,
        rt_noise_scale: float = 15.0,
        base_price: float = 35.0,
        amplitude: float = 25.0,
    ) -> Self:
        """Generate synthetic DA + RT price profiles.

        DA prices are smoother; RT prices have higher noise reflecting
        real-time volatility. Both have daily cycles plus weekly patterns.

        Parameters
        ----------
        n_steps : int
            Number of hourly timesteps (default 168 = one week).
        seed : int | None
            Random seed for reproducibility.
        timesteps_h : float
            Duration of each step in hours.
        da_noise_scale : float
            Std dev of Gaussian noise added to DA prices.
        rt_noise_scale : float
            Std dev of Gaussian noise for RT prices.
        base_price : float
            Baseline price level ($/MWh).
        amplitude : float
            Daily cycle amplitude.

        Returns
        -------
        PriceData
        """
        rng = np.random.default_rng(seed)
        t = np.arange(n_steps)
        hour_of_day = t % 24

        # Daily cycle: peaks at 6 and 18, trough at 0–5 and 21–23
        daily = amplitude * (
            np.sin((hour_of_day - 6) * 2 * np.pi / 24) ** 2
            + 0.3 * np.cos((hour_of_day - 12) * 4 * np.pi / 24)
        )
        # Weekly pattern (slightly lower on weekends)
        weekly = -5.0 * (t // 24 % 7 >= 5)

        da_signal = base_price + daily + weekly
        # Smooth DA prices
        da_price = np.maximum(5.0, da_signal + rng.normal(0, da_noise_scale, n_steps))

        # RT prices: add higher-frequency noise + forecast error
        rt_noise = rng.normal(0, rt_noise_scale, n_steps)
        rt_price = np.maximum(0.0, da_price + rt_noise)

        return cls(da_price=da_price, rt_price=rt_price, timesteps_h=timesteps_h)

    @classmethod
    def from_csv(
        cls,
        path: str,
        da_col: str = "da_price",
        rt_col: str = "rt_price",
        timesteps_h: float = 1.0,
        sep: str = ",",
    ) -> Self:
        """Load prices from a CSV file.

        Expected columns: timestep (optional), da_price, rt_price.

        Parameters
        ----------
        path : str
            Path to CSV file.
        da_col : str
            Column name for DA prices.
        rt_col : str
            Column name for RT prices.

        Returns
        -------
        PriceData
        """
        data = np.genfromtxt(path, delimiter=sep, skip_header=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        # Try to find columns by header
        with open(path) as f:
            header = f.readline().strip().lower().replace('"', '').replace("'", "")
        cols = [c.strip() for c in header.split(sep)]
        try:
            da_idx = cols.index(da_col.lower())
            rt_idx = cols.index(rt_col.lower())
            da_price = data[:, da_idx]
            rt_price = data[:, rt_idx]
        except (ValueError, IndexError):
            # Assume order: timestamp, da, rt, ...
            da_price = data[:, 1] if data.shape[1] > 1 else data[:, 0]
            rt_price = data[:, 2] if data.shape[1] > 2 else data[:, -1]

        return cls(da_price=da_price, rt_price=rt_price, timesteps_h=timesteps_h)
