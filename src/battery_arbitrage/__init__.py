"""Battery arbitrage simulator -- MPC and DAgger for grid energy storage dispatch."""

from battery_arbitrage.battery import Battery
from battery_arbitrage.prices import PriceData
from battery_arbitrage.policies import Policy, RuleBasedPolicy, OptimalPolicy, MPCValueFunction
from battery_arbitrage.da_simulator import DASimulator
from battery_arbitrage.rt_simulator import RTSimulator
from battery_arbitrage.dagger import DAggerPipeline
from battery_arbitrage.backtest import BacktestEngine, BacktestResult

__all__ = [
    "Battery",
    "PriceData",
    "Policy",
    "RuleBasedPolicy",
    "OptimalPolicy",
    "MPCValueFunction",
    "DASimulator",
    "RTSimulator",
    "DAggerPipeline",
    "BacktestEngine",
    "BacktestResult",
]

__version__ = "0.1.0"
