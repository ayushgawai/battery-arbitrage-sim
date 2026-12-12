# battery-arbitrage-sim

MPC and DAgger simulator for grid battery energy storage dispatch across day-ahead and real-time markets.

```
battery-arbitrage-sim/                  # repository root
├── src/battery_arbitrage/              # Python package
│   ├── __init__.py
│   ├── battery.py                      # Battery model (capacity, power, efficiency, degradation)
│   ├── prices.py                       # PriceData: synthetic + CSV loaders
│   ├── policies.py                     # Policy interface + RuleBased, Optimal(MPC), MPCValueFunction
│   ├── da_simulator.py                 # Day-ahead market simulator
│   ├── rt_simulator.py                 # Real-time market simulator (sub-hourly quant resolution)
│   ├── dagger.py                       # DAgger imitation-learning pipeline
│   ├── backtest.py                     # Backtest engine with regression checks
│   └── cli.py                          # CLI: sim / benchmark / dagger / backtest
├── tests/
│   └── test_battery_arbitrage.py       # 25+ unit tests
├── pyproject.toml
├── README.md
└── LICENSE
```

## ASCII Design Diagram

```
┌──────────────┐     ┌──────────────┐     ┌───────────────┐
│  PriceData   │────▶│   Policy     │────▶│  Simulator    │
│ (DA + RT LMPs│     │ (act on SOC, │     │ (DA or RT     │
│  synthetic / │     │  prices)     │     │  market loop) │
│  CSV)        │     └──────┬──────┘     └──────┬────────┘
└──────────────┘            │                    │
                            │   ┌────────────────┘
                            │   ▼
                     ┌──────────────┐     ┌───────────────┐
                     │   Battery    │◀────│    Result     │
                     │ (SOC, power, │     │ (revenue, SOC │
                     │  eff, degr.) │     │  trajectory)  │
                     └──────┬──────┘     └───────────────┘
                            │
                     ┌──────▼──────────────┐
                     │   DAggerPipeline    │
                     │ (roll-out → expert  │
                     │  label → OLS train) │
                     └─────────────────────┘
                            │
                     ┌──────▼──────────────┐
                     │   BacktestEngine    │
                     │ (multi-policy run,  │
                     │  regression check)  │
                     └─────────────────────┘
```

## Design Table

| Module | Role | Key Classes |
|---|---|---|
| `battery` | Physical ESS model | `Battery` |
| `prices` | Price time-series | `PriceData` |
| `policies` | Dispatch logic | `RuleBasedPolicy`, `OptimalPolicy`, `MPCValueFunction` |
| `da_simulator` | DA market loop | `DASimulator` |
| `rt_simulator` | RT market loop | `RTSimulator` |
| `dagger` | Imitation learning | `DAggerPipeline` |
| `backtest` | Benchmark + regression | `BacktestEngine`, `BacktestResult` |
| `cli` | User interface | `main()` |

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Start

```bash
# Run a single simulation
battery-arbitrage-sim sim --policy rule --steps 168 --market DA

# Benchmark all policies
battery-arbitrage-sim benchmark --steps 168

# Run DAgger imitation learning
battery-arbitrage-sim dagger --iterations 5 --episodes 3

# Back-test with regression checks
battery-arbitrage-sim backtest --tolerance 0.10
```

## Run Tests

```bash
pytest tests/ -v
```

## Sample Benchmark Output

```
Policy                          Market   Revenue    RT Eff
──────────────────────────────────────────────────────────
RuleBasedPolicy                  DA     $   452.30   22.50%
MPCValueFunction                 DA     $   612.80   83.10%
OptimalPolicy                    DA     $   684.50   92.00%

  RuleBasedPolicy captures  33.9% of optimal revenue
  MPCValueFunction captures  89.6% of optimal revenue
  OptimalPolicy captures 100.0% of optimal revenue
```

## Honest Limitations

- **Synthetic prices**: The default `PriceData.generate()` uses sinusoidal profiles with Gaussian noise. They are NOT real ERCOT/CAISO LMPs. Use `PriceData.from_csv()` with actual market data for production analysis.
- **Single-battery scope**: No portfolio optimisation or network constraints.
- **Linear value function**: DAgger uses a simple linear `V(soc) = a*soc + b`. Non-linear function approximation (neural net) is out of scope for v0.1.
- **Perfect foresight baseline**: `OptimalPolicy` assumes the full RT price sequence is known — this is an unattainable theoretical ceiling, not a deployable policy.
- **Hourly resolution**: Sub-hourly RT simulation exists but the DA submission is still hourly.
- **Degradation model**: Simplified cycle-based; actual battery degradation depends on temperature, C-rate, calendar aging.
- **No reserve / ancillary services**: Revenue from frequency regulation or spinning reserve not modelled.
- **No market power**: Assumes price-taker; does not model bid impact on LMP clearing.

## License

MIT — see [LICENSE](LICENSE).
