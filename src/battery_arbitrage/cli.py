#!/usr/bin/env python3
"""CLI entry-point for battery-arbitrage-sim.

Commands
--------
sim        -- run a single simulation (DA or RT market)
benchmark  -- compare multiple policies
bench      -- short alias for benchmark
dagger     -- run the DAgger imitation-learning pipeline
backtest   -- run back-tests with regression checks
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from battery_arbitrage import (
    Battery,
    DASimulator,
    DAggerPipeline,
    MPCValueFunction,
    OptimalPolicy,
    PriceData,
    RTSimulator,
    RuleBasedPolicy,
    BacktestEngine,
    BacktestResult,
)
from battery_arbitrage.backtest import BacktestEngine

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def cmd_sim(args: argparse.Namespace) -> None:
    """Run a single simulation."""
    np.random.seed(args.seed)
    pd = PriceData.generate(
        n_steps=args.steps, seed=args.seed, timesteps_h=args.dt
    )
    battery = Battery(capacity_mwh=args.capacity, power_mw=args.power)

    if args.policy == "rule":
        policy = RuleBasedPolicy(power_mw=battery.power_mw)
    elif args.policy == "optimal":
        policy = OptimalPolicy(battery, pd)
    elif args.policy == "mpc":
        policy = MPCValueFunction(power_mw=battery.power_mw)
    else:
        logger.error("Unknown policy: %s", args.policy)
        sys.exit(1)

    if args.market == "DA":
        sim = DASimulator(battery, pd, policy)
    else:
        sim = RTSimulator(battery, pd, policy)

    result = sim.run()
    print(f"Market   : {args.market}")
    print(f"Policy   : {args.policy}")
    print(f"Revenue  : ${result['total_revenue']:,.2f}")
    print(f"Final SOC: {result['final_soc']:.2%}")
    print(f"Charged  : {result['total_charged_mwh']:.1f} MWh")
    print(f"Discharged: {result['total_discharged_mwh']:.1f} MWh")
    if result["total_charged_mwh"] > 0:
        print(f"RT Eff  : {result['total_discharged_mwh'] / result['total_charged_mwh']:.2%}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run benchmark across policies."""
    np.random.seed(args.seed)
    pd = PriceData.generate(
        n_steps=args.steps, seed=args.seed, timesteps_h=args.dt
    )
    battery = Battery(capacity_mwh=args.capacity, power_mw=args.power)

    policies = [
        RuleBasedPolicy(power_mw=battery.power_mw),
        MPCValueFunction(power_mw=battery.power_mw),
        OptimalPolicy(battery, pd),
    ]

    engine = BacktestEngine(battery, pd)
    results = engine.compare(policies, market=args.market)
    print(engine.summary())

    # Revenue gap
    optimal_rev = next((r.total_revenue for r in results if r.policy_name == "OptimalPolicy"), 0)
    for r in results:
        gap = (optimal_rev - r.total_revenue) / abs(optimal_rev) * 100 if optimal_rev else 0
        print(f"  {r.policy_name} captures {100 - gap:.1f}% of optimal revenue")


def cmd_dagger(args: argparse.Namespace) -> None:
    """Run DAgger pipeline."""
    np.random.seed(args.seed)
    pd = PriceData.generate(
        n_steps=args.steps, seed=args.seed, timesteps_h=args.dt
    )
    battery = Battery(capacity_mwh=args.capacity, power_mw=args.power)

    pipeline = DAggerPipeline(
        battery=battery,
        price_data=pd,
        n_iterations=args.iterations,
        n_episodes_per_iter=args.episodes,
        output_dir=args.output,
    )
    result = pipeline.run()

    print(f"DAgger complete: {result['dataset_size']} samples, "
          f"weights={result['learner_weights']}")
    print("Revenue history:")
    for entry in result["history"]:
        print(f"  iter {entry['iteration']:2d}: "
              f"revenue=${entry['revenue']:,.2f}  "
              f"samples={entry['dataset_size']}")


def cmd_backtest(args: argparse.Namespace) -> None:
    """Run back-test with regression check."""
    np.random.seed(args.seed)
    pd = PriceData.generate(
        n_steps=args.steps, seed=args.seed, timesteps_h=args.dt
    )
    battery = Battery(capacity_mwh=args.capacity, power_mw=args.power)

    policies = [
        RuleBasedPolicy(power_mw=battery.power_mw),
        MPCValueFunction(power_mw=battery.power_mw),
        OptimalPolicy(battery, pd),
    ]

    engine = BacktestEngine(battery, pd)
    results = engine.compare(policies, market=args.market)

    baseline = next((r for r in results if r.policy_name == "OptimalPolicy"), None)
    if baseline:
        for r in results:
            regressed = engine.check_regression(r, baseline, revenue_tolerance=args.tolerance)
            status = "REGRESSION" if regressed else "OK"
            print(f"  {r.policy_name:<30} ${r.total_revenue:>10,.2f}  {status}")
    else:
        for r in results:
            print(f"  {r.policy_name:<30} ${r.total_revenue:>10,.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="battery-arbitrage-sim",
        description="MPC and DAgger simulator for grid battery storage dispatch",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--steps", type=int, default=168, help="Number of timesteps")
    parser.add_argument("--dt", type=float, default=1.0, help="Timestep duration (hours)")
    parser.add_argument("--capacity", type=float, default=100.0, help="Battery capacity (MWh)")
    parser.add_argument("--power", type=float, default=25.0, help="Battery power (MW)")

    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # sim
    p_sim = subparsers.add_parser("sim", help="Run a single simulation")
    p_sim.add_argument("--market", choices=["DA", "RT"], default="DA")
    p_sim.add_argument("--policy", choices=["rule", "optimal", "mpc"], default="rule")

    # benchmark
    p_bench = subparsers.add_parser("benchmark", help="Benchmark multiple policies",
                                     aliases=["bench"])
    p_bench.add_argument("--market", choices=["DA", "RT"], default="DA")

    # dagger
    p_dagger = subparsers.add_parser("dagger", help="Run DAgger pipeline")
    p_dagger.add_argument("--iterations", type=int, default=5)
    p_dagger.add_argument("--episodes", type=int, default=3)
    p_dagger.add_argument("--output", type=str, default="output")

    # backtest
    p_bt = subparsers.add_parser("backtest", help="Back-test with regression checks")
    p_bt.add_argument("--market", choices=["DA", "RT"], default="DA")
    p_bt.add_argument("--tolerance", type=float, default=0.10,
                      help="Max revenue drop before flagging (fraction)")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    dispatch = {
        "sim": cmd_sim,
        "benchmark": cmd_benchmark,
        "bench": cmd_benchmark,
        "dagger": cmd_dagger,
        "backtest": cmd_backtest,
    }
    dispatch[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
