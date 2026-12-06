import dataclasses
import datetime
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

bot_dir = os.path.dirname(os.path.abspath(__file__))
if bot_dir not in sys.path:
    sys.path.insert(0, bot_dir)

_tmp_state = tempfile.mkdtemp(prefix="statarb_test_")
os.environ["STATARB_DATA_DIR"] = _tmp_state  # never touch the real ledger during tests

import strategy_rules as sr
from cointegration_models import CointegrationAnalyzer, KalmanPairFilter, OrnsteinUhlenbeckModel
from data_fetcher import drop_incomplete_bar, last_completed_session_date, ET
from options_broker import OptionsBroker
from options_spread_pricer import VerticalSpreadPricer
from pead_momentum_engine import PEADMomentumEngine
from position_store import PositionStore


def cointegrated_pair(n=180, beta=1.25, alpha=0.5, theta=0.22, noise=0.012, seed=42):
    rng = np.random.default_rng(seed)
    log_b = 4.0 + np.cumsum(rng.normal(0.0005, 0.015, size=n))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = (1.0 - theta) * s[t - 1] + rng.normal(0.0, noise)
    return np.exp(alpha + beta * log_b + s), np.exp(log_b)


class TestMath(unittest.TestCase):
    def test_kalman_tracks_hedge_ratio(self):
        pa, pb = cointegrated_pair(n=160, beta=1.35, alpha=0.2)
        res = KalmanPairFilter(delta=1e-4).batch_filter(np.log(pa), np.log(pb))
        self.assertAlmostEqual(res["betas"][-1], 1.35, delta=0.15)

    def test_ou_half_life(self):
        rng = np.random.default_rng(1)
        s = np.zeros(500)
        for i in range(1, 500):
            s[i] = 0.85 * s[i - 1] + rng.normal(0, 0.02)
        ou = OrnsteinUhlenbeckModel.fit(s)
        self.assertTrue(ou["is_mean_reverting"])
        self.assertTrue(2.5 < ou["half_life"] < 7.5)

    def test_engle_granger_is_stricter_than_dickey_fuller(self):
        for tau in (-3.0, -3.2, -2.9):
            self.assertGreater(CointegrationAnalyzer._engle_granger_pvalue(tau),
                               CointegrationAnalyzer._mackinnon_adf_pvalue(tau))
        self.assertAlmostEqual(CointegrationAnalyzer._engle_granger_pvalue(-3.34), 0.05, places=3)

    def test_analyze_pair_reports_eg_and_legacy(self):
        pa, pb = cointegrated_pair(n=126)
        m = CointegrationAnalyzer.analyze_pair(pa, pb)
        for k in ("adf_pvalue", "adf_pvalue_legacy", "prev_ou_z", "ou_z"):
            self.assertIn(k, m)
        self.assertGreaterEqual(m["adf_pvalue"], m["adf_pvalue_legacy"] - 1e-12)

    def test_random_walks_not_cointegrated(self):
        rng = np.random.default_rng(3)
        pa = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.02, 126)))
        pb = 100 * np.exp(np.cumsum(rng.normal(-0.003, 0.02, 126)))
        self.assertGreater(CointegrationAnalyzer.analyze_pair(pa, pb)["adf_pvalue"], 0.06)


class TestStrategyRules(unittest.TestCase):
    base = {"ou_z": -1.6, "prev_ou_z": -2.1, "return_corr": 0.7, "adf_pvalue": 0.02, "max_5d_jump": 0.01,
            "is_mean_reverting": True, "half_life": 5.0, "hurst": 0.35}

    def test_engine_a_hook_entry(self):
        ok, d, _ = sr.engine_a_entry_signal(self.base)
        self.assertTrue(ok)
        self.assertEqual(d, "LONG_SPREAD")
        ok2, d2, _ = sr.engine_a_entry_signal({**self.base, "ou_z": 1.6, "prev_ou_z": 2.1})
        self.assertTrue(ok2)
        self.assertEqual(d2, "SHORT_SPREAD")

    def test_engine_a_rejections(self):
        self.assertFalse(sr.engine_a_entry_signal({**self.base, "prev_ou_z": -1.5})[0])   # no hook
        self.assertFalse(sr.engine_a_entry_signal({**self.base, "adf_pvalue": 0.2})[0])
        self.assertFalse(sr.engine_a_entry_signal({**self.base, "hurst": 0.6})[0])
        self.assertFalse(sr.engine_a_entry_signal({**self.base, "max_5d_jump": 0.08})[0])

    def test_twin_selection(self):
        self.assertEqual(sr.engine_a_select_trade("LONG_SPREAD", 100, 50, 98, 50, 0.4), ("A", "BULL_CALL"))
        self.assertEqual(sr.engine_a_select_trade("LONG_SPREAD", 90, 50, 100, 50, 0.4), ("B", "BEAR_PUT"))
        self.assertEqual(sr.engine_a_select_trade("SHORT_SPREAD", 100, 55, 100, 50, 0.6), ("B", "BULL_CALL"))
        self.assertEqual(sr.engine_a_select_trade("SHORT_SPREAD", 100, 45, 100, 50, 0.6), ("A", "BEAR_PUT"))

    def test_sizing_and_capacity(self):
        self.assertEqual(sr.contracts_for(400.0, 2500.0), 0)          # 16% > 14% cap
        self.assertEqual(sr.contracts_for(150.0, 2500.0), 2)          # 13% of 2500 = 325 -> 2
        self.assertFalse(sr.can_open_new(1999.0, 0, 0.0)[0])          # FINRA floor
        self.assertFalse(sr.can_open_new(2500.0, 3, 0.0)[0])          # small-account max 3
        self.assertTrue(sr.can_open_new(5000.0, 3, 0.0)[0])

    def test_exits(self):
        self.assertIsNone(sr.evaluate_exit("ENGINE_B_PEAD", 0.9, 0.9, 0))            # min hold
        self.assertEqual(sr.evaluate_exit("ENGINE_B_PEAD", 0.46, 0.46, 2), "PEAD_PROFIT_TARGET")
        self.assertEqual(sr.evaluate_exit("ENGINE_B_PEAD", -0.30, 0.0, 2), "SPREAD_STOP_LOSS")
        self.assertEqual(sr.evaluate_exit("ENGINE_B_PEAD", 0.10, 0.21, 2), "PEAD_TRAILING_LOCK")
        self.assertEqual(sr.evaluate_exit("ENGINE_A_STATARB", 0.0, 0.0, 3, "LONG_SPREAD", 0.0), "STATARB_MEAN_REVERSION")
        self.assertEqual(sr.evaluate_exit("ENGINE_A_STATARB", 0.0, 0.0, 14), "TIME_STOP")

    def test_cost_model_round_trip(self):
        c = sr.CostModel(0.04, 0.15)
        self.assertAlmostEqual(c.entry_cost_per_contract(100.0), 104.15)
        self.assertAlmostEqual(c.exit_value_per_contract(100.0), 95.85)


class TestPricingAndEngines(unittest.TestCase):
    def test_vertical_spread_pricing(self):
        k = VerticalSpreadPricer.select_optimal_spread_strikes(150.0, "BULL_CALL", 0.025)
        p = VerticalSpreadPricer.price_vertical_spread(150.0, k["k_long"], k["k_short"], 35, 0.25, "call")
        self.assertTrue(0 < p["cost_per_contract"] < p["width"] * 100)
        self.assertEqual(VerticalSpreadPricer.format_occ_symbol("AMD", datetime.date(2026, 11, 20), "call", 155.0),
                         "AMD261120C00155000")

    def test_pead_breakout_requires_volume(self):
        n = 80
        rets = np.array([0.008 if i % 2 == 0 else -0.005 for i in range(n - 1)] + [0.032])
        prices = 100.0 * np.exp(np.cumsum(rets))
        vols = np.full(n, 1e6)
        vols[-1] = 2.2e6
        self.assertEqual(PEADMomentumEngine.evaluate_ticker("X", prices, vols)["setup_type"], "PEAD_BREAKOUT")
        self.assertNotEqual(PEADMomentumEngine.evaluate_ticker("X", prices).get("setup_type"), "PEAD_BREAKOUT")


class TestDataAndState(unittest.TestCase):
    def test_incomplete_bar_dropped(self):
        idx = pd.to_datetime(["2026-10-15", "2026-10-16"])
        df = pd.DataFrame({"Close": [1.0, 2.0]}, index=idx)
        during = datetime.datetime(2026, 10, 16, 11, 0, tzinfo=ET)
        after = datetime.datetime(2026, 10, 16, 16, 30, tzinfo=ET)
        self.assertEqual(len(drop_incomplete_bar(df, during)), 1)
        self.assertEqual(len(drop_incomplete_bar(df, after)), 2)
        self.assertEqual(last_completed_session_date(datetime.datetime(2026, 10, 18, 12, 0, tzinfo=ET)),
                         datetime.date(2026, 10, 16))  # Sunday -> Friday

    def test_position_store_lifecycle(self):
        st = PositionStore(os.path.join(_tmp_state, "t.db"))
        sid = st.add_pending_open({"engine": "ENGINE_B_PEAD", "ticker": "F", "contracts": 2, "entry_cost_total": 300.0})
        self.assertEqual(len(st.active()), 1)
        st.update(sid, status="OPEN")
        st.update(sid, status="CLOSED", realized_pnl=25.0)
        self.assertEqual(len(st.active()), 0)
        st.set_cooldown("F", "2026-10-21")
        self.assertTrue(st.in_cooldown("F", "2026-10-20"))
        self.assertFalse(st.in_cooldown("F", "2026-10-21"))

    def test_dry_run_broker_matches_cost_model(self):
        b = OptionsBroker(None, None)
        hist = 100 * np.exp(np.cumsum(np.full(66, 0.001)))
        spec = b.build_spread("F", 12.0, "BULL_CALL", 0.025, hist, datetime.date(2026, 10, 19))
        self.assertEqual(spec["quote_source"], "MODEL")
        self.assertEqual(datetime.date.fromisoformat(spec["expiration"]).weekday(), 4)
        self.assertAlmostEqual(b.entry_limit(spec), round(spec["mid_debit"] * 1.04, 2))


class TestLiveBacktestParity(unittest.TestCase):
    def test_same_bars_same_decision(self):
        """The backtester and the live bot must reach the same Engine A decision from the same bars."""
        import hybrid_backtester as hb
        pa, pb = cointegrated_pair(n=300, seed=7)
        idx = pd.bdate_range("2025-01-01", periods=300)
        bt = hb.HybridOptionsStatArbBacktester(idx[200].strftime("%Y-%m-%d"), idx[-1].strftime("%Y-%m-%d"),
                                               pairs=[{"pair_id": "A_B", "ticker_a": "A", "ticker_b": "B"}])
        for tk, px in (("A", pa), ("B", pb), ("SPY", pb)):
            bt.ohlcv[tk] = pd.DataFrame({"Open": px, "High": px, "Low": px, "Close": px, "Volume": 1e6}, index=idx)
        bt.dates = [d for d in idx if bt.start_date <= d <= bt.end_date]
        bt.cache_dir = _tmp_state
        bt._precompute(["A", "B"], verbose=False)
        for i in (210, 250, 299):
            d = idx[i]
            live = CointegrationAnalyzer.analyze_pair(pa[i - 125: i + 1], pb[i - 125: i + 1])
            back = bt.pair_metrics["A_B"][d]
            self.assertEqual(sr.engine_a_entry_signal(live)[:2], sr.engine_a_entry_signal(back)[:2])
            self.assertAlmostEqual(live["ou_z"], back["ou_z"], places=10)


if __name__ == "__main__":
    unittest.main()
