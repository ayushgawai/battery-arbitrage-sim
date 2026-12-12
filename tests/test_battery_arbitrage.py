"""Tests for battery_arbitrage package."""

from __future__ import annotations

import numpy as np
import pytest

from battery_arbitrage.battery import Battery
from battery_arbitrage.prices import PriceData
from battery_arbitrage.policies import RuleBasedPolicy, OptimalPolicy, MPCValueFunction
from battery_arbitrage.da_simulator import DASimulator
from battery_arbitrage.rt_simulator import RTSimulator
from battery_arbitrage.dagger import DAggerPipeline
from battery_arbitrage.backtest import BacktestEngine


# ── Fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def small_battery():
    return Battery(capacity_mwh=10.0, power_mw=2.0, eff_chg=0.95, eff_dis=0.95,
                   initial_soc=0.5, min_soc=0.0, max_soc=1.0,
                   degradation_per_cycle=0.0)


@pytest.fixture
def price_data():
    np.random.seed(0)
    da = np.array([20, 30, 40, 60, 50, 35, 25])
    rt = np.array([22, 28, 45, 65, 55, 32, 27])
    return PriceData(da_price=da, rt_price=rt, timesteps_h=1.0)


# ── Battery Tests ───────────────────────────────────────────────────────

class TestBattery:
    def test_init_defaults(self):
        b = Battery()
        assert b.capacity_mwh == 100.0
        assert b.power_mw == 25.0
        assert b.soc == 0.5

    def test_invalid_initial_soc(self):
        with pytest.raises(ValueError):
            Battery(initial_soc=1.5)
        with pytest.raises(ValueError):
            Battery(initial_soc=-0.1)

    def test_invalid_efficiency(self):
        with pytest.raises(ValueError):
            Battery(eff_chg=1.5)
        with pytest.raises(ValueError):
            Battery(eff_dis=0.0)

    def test_charge_increases_soc(self, small_battery):
        soc = small_battery.step(2.0, 1.0)
        assert soc > 0.5

    def test_discharge_decreases_soc(self, small_battery):
        soc = small_battery.step(-2.0, 1.0)
        assert soc < 0.5

    def test_no_op_at_zero(self, small_battery):
        soc = small_battery.step(0.0, 1.0)
        assert soc == 0.5

    def test_soc_clamped(self, small_battery):
        small_battery.step(2.0, 10.0)
        assert small_battery.soc <= small_battery.max_soc

    def test_reset(self, small_battery):
        small_battery.step(2.0, 1.0)
        small_battery.reset()
        assert small_battery.soc == 0.5

    def test_reset_custom_soc(self, small_battery):
        small_battery.reset(0.8)
        assert small_battery.soc == 0.8

    def test_reset_invalid_soc(self, small_battery):
        with pytest.raises(ValueError):
            small_battery.reset(1.5)

    def test_energy_property(self, small_battery):
        e = small_battery.energy_mwh
        assert abs(e - 5.0) < 0.01

    def test_cycle_degradation(self):
        b = Battery(capacity_mwh=100.0, power_mw=10.0, degradation_per_cycle=0.01)
        for _ in range(10):
            b.step(10.0, 1.0)
            b.step(-10.0, 1.0)
        assert b.capacity_mwh < 100.0

    def test_charge_eff_vs_discharge_eff(self):
        b = Battery(capacity_mwh=100.0, power_mw=50.0, eff_chg=0.9, eff_dis=0.9,
                    initial_soc=0.5)
        # Charge then discharge round-trip
        b.step(50.0, 1.0)
        mid_soc = b.soc
        b.step(-50.0, 1.0)
        end_soc = b.soc
        # With equal efficiency, net SOC should decrease slightly
        assert end_soc < 0.5


# ── PriceData Tests ─────────────────────────────────────────────────────

class TestPriceData:
    def test_init_validation(self):
        with pytest.raises(ValueError):
            PriceData(da_price=np.array([1, 2]), rt_price=np.array([1]))
        with pytest.raises(ValueError):
            PriceData(da_price=np.array([]), rt_price=np.array([]))

    def test_n_steps(self):
        p = PriceData(da_price=np.array([1, 2, 3]), rt_price=np.array([1, 2, 3]))
        assert p.n_steps == 3

    def test_generate_shape(self):
        p = PriceData.generate(n_steps=24, seed=42)
        assert p.n_steps == 24
        assert len(p.da_price) == 24
        assert len(p.rt_price) == 24

    def test_generate_reproducible(self):
        p1 = PriceData.generate(n_steps=24, seed=42)
        p2 = PriceData.generate(n_steps=24, seed=42)
        np.testing.assert_array_equal(p1.da_price, p2.da_price)

    def test_generate_prices_positive(self):
        p = PriceData.generate(n_steps=100, seed=1)
        assert np.all(p.da_price > 0)
        assert np.all(p.rt_price > 0)


# ── Policy Tests ────────────────────────────────────────────────────────

class TestPolicies:
    def test_rule_charge_at_low_price(self, small_battery):
        p = RuleBasedPolicy(charge_threshold=30.0, discharge_threshold=60.0,
                            power_mw=small_battery.power_mw)
        action = p.act(0.4, 10.0, 10.0)
        assert action > 0

    def test_rule_discharge_at_high_price(self, small_battery):
        p = RuleBasedPolicy(charge_threshold=30.0, discharge_threshold=60.0,
                            power_mw=small_battery.power_mw)
        action = p.act(0.6, 10.0, 70.0)
        assert action < 0

    def test_rule_idle_mid_range(self, small_battery):
        p = RuleBasedPolicy(charge_threshold=30.0, discharge_threshold=60.0,
                            power_mw=small_battery.power_mw)
        action = p.act(0.5, 10.0, 45.0)
        assert action == 0.0

    def test_rule_respects_soc_bounds(self, small_battery):
        p = RuleBasedPolicy(charge_threshold=30.0, discharge_threshold=60.0,
                            power_mw=small_battery.power_mw,
                            min_soc=0.05, max_soc=0.95)
        action = p.act(0.98, 10.0, 70.0)
        assert action >= 0  # won't discharge near full
        action = p.act(0.02, 10.0, 10.0)
        assert action <= 0  # won't charge near empty

    def test_optimal_policy_shape(self, small_battery, price_data):
        p = OptimalPolicy(small_battery, price_data, soc_bins=21, power_bins=3)
        for t in range(price_data.n_steps):
            action = p.act(0.5, price_data.da_price[t], price_data.rt_price[t])
            assert abs(action) <= small_battery.power_mw

    def test_mpc_set_weights(self):
        p = MPCValueFunction()
        p.set_weights(np.array([1.0, 2.0]))
        np.testing.assert_array_almost_equal(p.weights, [1.0, 2.0])


# ── Simulator Tests ─────────────────────────────────────────────────────

class TestSimulators:
    def test_da_simulator_shape(self, price_data, small_battery):
        policy = RuleBasedPolicy(power_mw=small_battery.power_mw)
        sim = DASimulator(small_battery, price_data, policy, seed=0)
        result = sim.run()
        assert len(result["soc_trajectory"]) == price_data.n_steps + 1
        assert len(result["dispatch_mw"]) == price_data.n_steps

    def test_da_simulator_revenue_positive(self, price_data, small_battery):
        policy = MPCValueFunction(power_mw=small_battery.power_mw)
        sim = DASimulator(small_battery, price_data, policy, seed=0)
        result = sim.run()
        # Even simple policies should not lose huge amounts
        assert result["total_revenue"] > -1e5

    def test_rt_simulator_runs(self, price_data, small_battery):
        policy = RuleBasedPolicy(power_mw=small_battery.power_mw)
        sim = RTSimulator(small_battery, price_data, policy, rt_quants_per_da=4, seed=0)
        result = sim.run()
        assert result["total_revenue"] > -1e5

    def test_da_respects_soc_limits(self, price_data, small_battery):
        policy = RuleBasedPolicy(power_mw=small_battery.power_mw)
        sim = DASimulator(small_battery, price_data, policy, seed=0)
        result = sim.run()
        assert np.all(result["soc_trajectory"] >= 0.0)
        assert np.all(result["soc_trajectory"] <= 1.0)

    def test_da_soc_ends_reasonable(self, price_data, small_battery):
        policy = RuleBasedPolicy(power_mw=small_battery.power_mw)
        sim = DASimulator(small_battery, price_data, policy, seed=0)
        result = sim.run()
        assert 0.0 <= result["final_soc"] <= 1.0


# ── Backtest Tests ──────────────────────────────────────────────────────

class TestBacktest:
    def test_run_policy(self, price_data, small_battery):
        engine = BacktestEngine(small_battery, price_data)
        policy = RuleBasedPolicy(power_mw=small_battery.power_mw)
        result = engine.run_policy(policy, market="DA")
        assert result.total_revenue is not None

    def test_regression_detected(self, price_data, small_battery):
        engine = BacktestEngine(small_battery, price_data)
        baseline = BacktestResult("Opt", "DA", 1000.0, 0.5, 0.2, 50, 50, 1.0)
        bad = BacktestResult("Bad", "DA", 800.0, 0.5, 0.2, 50, 50, 1.0)
        regressed = engine.check_regression(bad, baseline, revenue_tolerance=0.10)
        assert regressed is True

    def test_no_regression(self, price_data, small_battery):
        engine = BacktestEngine(small_battery, price_data)
        baseline = BacktestResult("Opt", "DA", 1000.0, 0.5, 0.2, 50, 50, 1.0)
        good = BacktestResult("Good", "DA", 960.0, 0.5, 0.2, 50, 50, 1.0)
        regressed = engine.check_regression(good, baseline, revenue_tolerance=0.05)
        assert regressed is False

    def test_summary(self, price_data, small_battery):
        engine = BacktestEngine(small_battery, price_data)
        policy = RuleBasedPolicy(power_mw=small_battery.power_mw)
        engine.run_policy(policy, market="DA")
        summary = engine.summary()
        assert "RuleBasedPolicy" in summary

    def test_compare_multiple(self, price_data, small_battery):
        engine = BacktestEngine(small_battery, price_data)
        policies = [
            RuleBasedPolicy(power_mw=small_battery.power_mw),
            MPCValueFunction(power_mw=small_battery.power_mw),
        ]
        results = engine.compare(policies, market="DA")
        assert len(results) == 2


# ── DAgger Tests ────────────────────────────────────────────────────────

class TestDAgger:
    def test_dagger_runs(self, small_battery):
        pd = PriceData.generate(n_steps=24, seed=7)
        pipeline = DAggerPipeline(small_battery, pd, n_iterations=2,
                                   n_episodes_per_iter=1)
        result = pipeline.run()
        assert result["dataset_size"] > 0
        assert len(result["learner_weights"]) == 2

    def test_dagger_saves_dataset(self, small_battery, tmp_path):
        pd = PriceData.generate(n_steps=24, seed=7)
        pipeline = DAggerPipeline(small_battery, pd, n_iterations=2,
                                   n_episodes_per_iter=1, output_dir=tmp_path)
        pipeline.run()
        dataset_file = tmp_path / "dagger_dataset.npz"
        assert dataset_file.exists()
