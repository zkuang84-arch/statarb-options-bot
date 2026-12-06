"""
Honest portfolio backtester for the Options-Spread StatArb + PEAD hybrid.

Key properties (2026-10-18 audit fixes):
  * Uses the SAME decision functions as the live bot (strategy_rules.py) and the SAME
    pair statistics function (CointegrationAnalyzer.analyze_pair on a trailing window).
  * Decisions are made on day t's completed bar and FILLED AT DAY t+1's OPEN.
  * Engine B receives volume, so PEAD_BREAKOUT setups are actually exercised.
  * Realistic default costs (CostModel), plus a SPY buy-and-hold benchmark.
  * Option prices are still MODELLED (Black-Scholes, IV = 1.15 x 20d realized vol):
    there is no historical option-quote data. Treat results as an approximation.

Usage:
  python hybrid_backtester.py                 # in-sample tiers + SPY benchmark
  python hybrid_backtester.py --waterfall     # effect of each audit fix
  python hybrid_backtester.py --out-of-sample # frozen rules on 2021-07 -> 2024-06
  python hybrid_backtester.py --full-report   # everything above + cost sensitivity
"""

import argparse
import dataclasses
import io
import contextlib
import math
import os
import pickle
from collections import Counter

import numpy as np
import pandas as pd

import strategy_rules as sr
from cointegration_models import CointegrationAnalyzer
from data_fetcher import load_backtest_history
from options_spread_pricer import VerticalSpreadPricer
from pair_universe import DEFAULT_PAIR_UNIVERSE, get_unique_tickers
from pead_momentum_engine import PEADMomentumEngine

PRECOMPUTE_VERSION = "2026-10-18-audit-v1"
IN_SAMPLE = ("2024-06-25", "2026-10-16")
OUT_OF_SAMPLE = ("2021-07-01", "2024-06-24")
BENCHMARK = "SPY"


@dataclasses.dataclass(frozen=True)
class SimConfig:
    fill_mode: str = "next_open"        # 'next_open' (realistic) or 'same_close' (legacy, optimistic)
    use_volume: bool = True             # pass volume to Engine B (needed for PEAD_BREAKOUT)
    adf_field: str = "adf_pvalue"       # 'adf_pvalue' (Engle-Granger) or 'adf_pvalue_legacy'
    enable_engine_a: bool = True
    enable_engine_b: bool = True


class HybridOptionsStatArbBacktester:
    def __init__(self, start_date=IN_SAMPLE[0], end_date=IN_SAMPLE[1], pairs=None,
                 rules=sr.DEFAULT_RULES, cache_dir="market_data_cache"):
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.pairs = pairs if pairs is not None else DEFAULT_PAIR_UNIVERSE
        self.rules = rules
        self.lb = int(rules.lookback_bars)
        if not os.path.isabs(cache_dir):
            cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cache_dir)
        self.cache_dir = cache_dir

        self.ohlcv = {}            # {ticker: DataFrame(Open, High, Low, Close, Volume)}
        self.pair_metrics = {}     # {pair_id: {Timestamp: metrics dict}}
        self.pead_vol = {}         # {ticker: {Timestamp: signal}} with volume
        self.pead_novol = {}       # {ticker: {Timestamp: signal}} without volume (legacy)
        self.iv = {}               # {ticker: {Timestamp: iv}}
        self.sma50 = {}            # {ticker: {Timestamp: sma50}}
        self.breadth = {}          # {Timestamp: fraction of universe above SMA50}
        self.dates = []

    # ------------------------------------------------------------------ data
    def prepare_data(self, verbose=True):
        tickers = get_unique_tickers(self.pairs)
        if verbose:
            print(f"Loading adjusted daily OHLCV for {len(tickers)} tickers + {BENCHMARK}...")
        for tk in tickers + [BENCHMARK]:
            df = load_backtest_history(tk, self.cache_dir)
            if df is None or df.empty:
                print(f"  WARNING: no data for {tk}")
                continue
            self.ohlcv[tk] = df.astype(float)
        missing = [t for t in tickers if t not in self.ohlcv]
        if missing:
            print(f"  WARNING: missing tickers excluded: {missing}")

        bench = self.ohlcv[BENCHMARK]
        self.dates = [d for d in bench.index if self.start_date <= d <= self.end_date]
        self._precompute(tickers, verbose)

    def _cache_path(self):
        first = self.dates[0].strftime("%Y%m%d")
        last = self.dates[-1].strftime("%Y%m%d")
        return os.path.join(self.cache_dir, f"precomputed_{PRECOMPUTE_VERSION}_{self.lb}_{first}_{last}.pkl")

    def _precompute(self, tickers, verbose):
        path = self._cache_path()
        if os.path.exists(path):
            with open(path, "rb") as f:
                blob = pickle.load(f)
            (self.pair_metrics, self.pead_vol, self.pead_novol,
             self.iv, self.sma50, self.breadth) = blob
            if verbose:
                print("Loaded precomputed signals from cache.")
            return

        if verbose:
            print("Precomputing pair statistics with analyze_pair on trailing windows (one-time, cached)...")
        date_set = set(self.dates)
        keep = ("ou_z", "prev_ou_z", "return_corr", "adf_pvalue", "adf_pvalue_legacy", "max_5d_jump",
                "is_mean_reverting", "half_life", "hurst", "alpha_kalman", "beta_kalman", "ou_mu", "ou_sigma_eq")
        for pc in self.pairs:
            ta, tb = pc["ticker_a"], pc["ticker_b"]
            if ta not in self.ohlcv or tb not in self.ohlcv:
                continue
            joined = pd.DataFrame({"A": self.ohlcv[ta]["Close"], "B": self.ohlcv[tb]["Close"]}).dropna()
            pa = joined["A"].to_numpy(dtype=np.float64)
            pb = joined["B"].to_numpy(dtype=np.float64)
            out = {}
            for i in range(self.lb - 1, len(joined)):
                d = joined.index[i]
                if d not in date_set:
                    continue
                m = CointegrationAnalyzer.analyze_pair(pa[i - self.lb + 1: i + 1], pb[i - self.lb + 1: i + 1])
                row = {k: m[k] for k in keep}
                row["price_a"] = float(pa[i])
                row["price_b"] = float(pb[i])
                out[d] = row
            self.pair_metrics[pc["pair_id"]] = out

        above, total = Counter(), Counter()
        for tk in tickers:
            if tk not in self.ohlcv:
                continue
            df = self.ohlcv[tk]
            closes = df["Close"].to_numpy(dtype=np.float64)
            vols = df["Volume"].to_numpy(dtype=np.float64)
            sv, snv, ivm, smm = {}, {}, {}, {}
            for i in range(65, len(df)):
                d = df.index[i]
                if d not in date_set:
                    continue
                wp = closes[i - 65: i + 1]
                wv = vols[i - 65: i + 1]
                sma = float(np.mean(wp[-50:]))
                smm[d] = sma
                ivm[d] = VerticalSpreadPricer.estimate_implied_volatility(wp)
                sv[d] = PEADMomentumEngine.evaluate_ticker(tk, wp, wv)
                snv[d] = PEADMomentumEngine.evaluate_ticker(tk, wp)
                total[d] += 1
                if closes[i] > sma:
                    above[d] += 1
            self.pead_vol[tk], self.pead_novol[tk], self.iv[tk], self.sma50[tk] = sv, snv, ivm, smm
        self.breadth = {d: above[d] / total[d] for d in total}

        with open(path, "wb") as f:
            pickle.dump((self.pair_metrics, self.pead_vol, self.pead_novol, self.iv, self.sma50, self.breadth), f)

    # ------------------------------------------------------------ helpers
    def _px(self, tk, d, col):
        df = self.ohlcv.get(tk)
        if df is None or d not in df.index:
            return None
        v = float(df.at[d, col])
        if not math.isfinite(v) or v <= 0:
            v = float(df.at[d, "Close"])
        return v if math.isfinite(v) and v > 0 else None

    @staticmethod
    def _spread_mid(pos, spot, d, iv):
        rem = max(1, pos["entry_dte"] - (d - pos["entry_date"]).days)
        return VerticalSpreadPricer.price_vertical_spread(
            spot_price=spot, k_long=pos["k_long"], k_short=pos["k_short"],
            dte_days=rem, iv=iv, option_type=pos["option_type"],
        )["cost_per_contract"]

    def _build_spread(self, spot, direction, equity, iv, cost, rules):
        s = rules.sizing
        strikes = VerticalSpreadPricer.select_optimal_spread_strikes(
            spot, direction=direction, target_width_pct=sr.width_pct_for_equity(equity, rules))
        priced = VerticalSpreadPricer.price_vertical_spread(
            spot_price=spot, k_long=strikes["k_long"], k_short=strikes["k_short"],
            dte_days=s.target_dte, iv=iv, option_type=strikes["option_type"])
        all_in = cost.entry_cost_per_contract(priced["cost_per_contract"])
        if sr.needs_narrow_spread(all_in, equity, rules):
            strikes = VerticalSpreadPricer.select_optimal_spread_strikes(
                spot, direction=direction, target_width_pct=s.narrow_width_pct)
            priced = VerticalSpreadPricer.price_vertical_spread(
                spot_price=spot, k_long=strikes["k_long"], k_short=strikes["k_short"],
                dte_days=s.target_dte, iv=iv, option_type=strikes["option_type"])
            all_in = cost.entry_cost_per_contract(priced["cost_per_contract"])
        return priced, all_in

    # ---------------------------------------------------------- simulation
    def run(self, initial_capital=2500.0, cfg=SimConfig(), rules=None):
        rules = rules or self.rules
        cost = rules.cost
        if not self.dates:
            self.prepare_data()

        realized = 0.0
        open_pos = {}
        pending_entries, pending_exits = [], []
        cooldown = {}
        trades, curve = [], []
        prev_d = None

        def equity_now():
            return initial_capital + realized + sum(p["value"] - p["cost"] for p in open_pos.values())

        def close_position(pid, d, spot, iv, reason, t_idx):
            nonlocal realized
            p = open_pos.pop(pid)
            mid = self._spread_mid(p, spot, d, iv)
            exit_total = cost.exit_value_per_contract(mid) * p["contracts"]
            pnl = exit_total - p["cost"]
            realized += pnl
            won = pnl > 0
            cooldown[p["ticker"]] = t_idx + sr.cooldown_bars(won, False, rules)
            if p["pair_id"]:
                cooldown[p["pair_id"]] = t_idx + sr.cooldown_bars(won, True, rules)
            trades.append({**{k: p[k] for k in ("engine", "ticker", "direction", "setup", "contracts", "entry_date")},
                           "exit_date": d, "bars_held": p["bars_held"], "cost": p["cost"],
                           "profit": pnl, "pnl_pct": pnl / p["cost"], "exit_reason": reason})

        def open_position(cand, d, spot, iv):
            eq = equity_now()
            deployed = sum(p["cost"] for p in open_pos.values())
            ok, _ = sr.can_open_new(eq, len(open_pos), deployed, rules)
            if not ok or cand["ticker"] in {p["ticker"] for p in open_pos.values()}:
                return
            priced, all_in = self._build_spread(spot, cand["direction"], eq, iv, cost, rules)
            n = sr.contracts_for(all_in, eq, cand["size_mult"], rules)
            if n <= 0:
                return
            total = all_in * n
            open_pos[f"{cand['id']}_{d:%Y%m%d}"] = {
                **cand, "option_type": priced["option_type"], "k_long": priced["k_long"],
                "k_short": priced["k_short"], "entry_dte": rules.sizing.target_dte, "entry_date": d,
                "contracts": n, "cost": total,
                "value": cost.exit_value_per_contract(priced["cost_per_contract"]) * n,
                "peak": -1.0, "bars_held": 0,
            }

        for t_idx, d in enumerate(self.dates):
            # 1) Fill orders decided at the previous close, at today's open.
            if cfg.fill_mode == "next_open" and prev_d is not None:
                for pid, reason in pending_exits:
                    if pid in open_pos:
                        tk = open_pos[pid]["ticker"]
                        spot = self._px(tk, d, "Open")
                        iv = self.iv.get(tk, {}).get(prev_d, 0.26)
                        if spot:
                            close_position(pid, d, spot, iv, reason, t_idx)
                for cand in pending_entries:
                    spot = self._px(cand["ticker"], d, "Open")
                    iv = self.iv.get(cand["ticker"], {}).get(prev_d, 0.26)
                    if spot:
                        open_position(cand, d, spot, iv)
            pending_entries, pending_exits = [], []

            # 2) Mark to market at the close and evaluate exits.
            exits_now = []
            for pid, p in open_pos.items():
                spot = self._px(p["ticker"], d, "Close")
                if spot is None:
                    continue
                if p["entry_date"] < d:
                    p["bars_held"] += 1
                iv = self.iv.get(p["ticker"], {}).get(d, 0.26)
                p["value"] = cost.exit_value_per_contract(self._spread_mid(p, spot, d, iv)) * p["contracts"]
                pnl_pct = (p["value"] - p["cost"]) / p["cost"]
                p["peak"] = max(p["peak"], pnl_pct)
                locked_z = None
                if p["engine"] == "ENGINE_A_STATARB":
                    m = self.pair_metrics.get(p["pair_id"], {}).get(d)
                    if m:
                        locked_z = CointegrationAnalyzer.compute_locked_spread_z(
                            m["price_a"], m["price_b"], p["entry_alpha"], p["entry_beta"],
                            p["entry_mu"], p["entry_sigma"])
                reason = sr.evaluate_exit(p["engine"], pnl_pct, p["peak"], p["bars_held"],
                                          p.get("pair_dir"), locked_z, rules)
                if reason:
                    exits_now.append((pid, reason, spot, iv))
            for pid, reason, spot, iv in exits_now:
                if cfg.fill_mode == "same_close":
                    close_position(pid, d, spot, iv, reason, t_idx)
                else:
                    pending_exits.append((pid, reason))

            # 3) Generate entry candidates from today's completed bar.
            exiting = {pid for pid, _ in pending_exits}
            busy = {p["ticker"] for pid, p in open_pos.items() if pid not in exiting}
            eq = equity_now()
            breadth = self.breadth.get(d, 0.55)
            cands = []
            if cfg.enable_engine_a:
                for pc in self.pairs:
                    pid = pc["pair_id"]
                    m = self.pair_metrics.get(pid, {}).get(d)
                    if m is None or t_idx < cooldown.get(pid, 0):
                        continue
                    mm = dict(m)
                    mm["adf_pvalue"] = m[cfg.adf_field]
                    ok, pair_dir, _ = sr.engine_a_entry_signal(mm, rules)
                    if not ok:
                        continue
                    ta, tb = pc["ticker_a"], pc["ticker_b"]
                    leg, direction = sr.engine_a_select_trade(
                        pair_dir, m["price_a"], m["price_b"],
                        self.sma50.get(ta, {}).get(d, m["price_a"]),
                        self.sma50.get(tb, {}).get(d, m["price_b"]), breadth, rules)
                    tk = ta if leg == "A" else tb
                    if tk in busy or t_idx < cooldown.get(tk, 0):
                        continue
                    cands.append((sr.engine_a_priority(mm["adf_pvalue"]), {
                        "engine": "ENGINE_A_STATARB", "id": pid, "pair_id": pid, "pair_dir": pair_dir,
                        "ticker": tk, "direction": direction, "setup": "STATARB",
                        "size_mult": sr.engine_a_size_mult(mm["adf_pvalue"], rules),
                        "entry_alpha": m["alpha_kalman"], "entry_beta": m["beta_kalman"],
                        "entry_mu": m["ou_mu"], "entry_sigma": m["ou_sigma_eq"],
                    }))
            if cfg.enable_engine_b and sr.engine_b_allowed(breadth, rules):
                sigmap = self.pead_vol if cfg.use_volume else self.pead_novol
                for tk, smap in sigmap.items():
                    if tk in busy or t_idx < cooldown.get(tk, 0):
                        continue
                    s = smap.get(d)
                    if s and s.get("action") == "ENTER_PEAD":
                        cands.append((sr.engine_b_priority(s["score"], rules), {
                            "engine": "ENGINE_B_PEAD", "id": f"PEAD_{tk}", "pair_id": None, "pair_dir": None,
                            "ticker": tk, "direction": "BULL_CALL", "setup": s["setup_type"],
                            "size_mult": sr.engine_b_size_mult(s["setup_type"], rules),
                        }))
            cands.sort(key=lambda x: x[0], reverse=True)

            n_slots = sr.max_open_for_equity(eq, rules) - (len(open_pos) - len(exiting))
            chosen, seen = [], set(busy)
            for _, c in cands:
                if len(chosen) >= max(0, n_slots):
                    break
                if c["ticker"] in seen:
                    continue
                seen.add(c["ticker"])
                chosen.append(c)
            for c in chosen:
                if cfg.fill_mode == "same_close":
                    spot = self._px(c["ticker"], d, "Close")
                    if spot:
                        open_position(c, d, spot, self.iv.get(c["ticker"], {}).get(d, 0.26))
                else:
                    pending_entries.append(c)

            curve.append((d, equity_now()))
            prev_d = d

        return self._report(initial_capital, curve, trades)

    # -------------------------------------------------------------- report
    @staticmethod
    def _stats(initial, curve):
        eq = pd.Series([v for _, v in curve], index=[d for d, _ in curve])
        final = float(eq.iloc[-1])
        years = max(1e-9, (eq.index[-1] - eq.index[0]).days / 365.25)
        cagr = (final / initial) ** (1 / years) - 1 if final > 0 else -1.0
        dd = float(((eq - eq.cummax()) / eq.cummax()).min())
        r = eq.pct_change().dropna()
        sharpe = float(r.mean() / r.std() * math.sqrt(252)) if len(r) > 2 and r.std() > 1e-12 else 0.0
        return {"initial": initial, "final": final, "net": final - initial, "total_return": final / initial - 1,
                "cagr": cagr, "max_dd": dd, "sharpe": sharpe}

    def _report(self, initial, curve, trades):
        st = self._stats(initial, curve)
        wins = [t for t in trades if t["profit"] > 0]
        losses = [t for t in trades if t["profit"] <= 0]
        gl = abs(sum(t["profit"] for t in losses))
        st.update({
            "trades": len(trades),
            "win_rate": len(wins) / len(trades) if trades else 0.0,
            "profit_factor": (sum(t["profit"] for t in wins) / gl) if gl > 0 else float("inf"),
            "trade_list": trades,
        })
        return st

    def benchmark(self, initial):
        closes = self.ohlcv[BENCHMARK]["Close"]
        curve = [(d, initial * float(closes.at[d]) / float(closes.at[self.dates[0]])) for d in self.dates]
        return self._stats(initial, curve)


# ======================================================================
# Report printers
# ======================================================================
def _row(label, r, bench=None):
    s = (f"  {label:<38} net {r['net']:>+10,.2f}  ret {r['total_return']*100:>+7.1f}%  CAGR {r['cagr']*100:>+6.1f}%  "
         f"MDD {r['max_dd']*100:>6.1f}%  Sharpe {r['sharpe']:>5.2f}")
    if "trades" in r:
        s += f"  trades {r['trades']:>3}  win {r['win_rate']*100:>5.1f}%  PF {r['profit_factor']:>4.2f}"
    return s


def print_tiers(bt, tiers=(2500.0, 5000.0, 66513.09), cfg=SimConfig()):
    print(f"\nWindow {bt.dates[0]:%Y-%m-%d} -> {bt.dates[-1]:%Y-%m-%d} | fills: {cfg.fill_mode} | "
          f"costs: {bt.rules.cost.slippage_pct_per_side*100:.1f}% + ${bt.rules.cost.fee_per_spread_per_side:.2f}/side")
    for cap in tiers:
        r = bt.run(cap, cfg)
        b = bt.benchmark(cap)
        print(_row(f"Hybrid bot ${cap:,.0f}", r))
        print(_row(f"SPY buy & hold ${cap:,.0f}", b))
        tl = r["trade_list"]
        mix = Counter((t["engine"].replace("ENGINE_", ""), t["direction"], t["setup"]) for t in tl)
        by_eng = Counter()
        for t in tl:
            by_eng[t["engine"]] += t["profit"]
        print(f"    engine PnL: " + ", ".join(f"{k}={v:+,.2f}" for k, v in by_eng.items()))
        print(f"    trade mix : " + ", ".join(f"{k[0]}/{k[1]}/{k[2]}={v}" for k, v in sorted(mix.items())))


def print_waterfall(bt, caps=(2500.0, 5000.0)):
    legacy_rules = dataclasses.replace(
        sr.DEFAULT_RULES,
        cost=sr.CostModel(slippage_pct_per_side=0.015, fee_per_spread_per_side=0.08),
        sizing=dataclasses.replace(sr.DEFAULT_RULES.sizing, spread_alloc_pct=0.09),
        exits=dataclasses.replace(sr.DEFAULT_RULES.exits, a_profit_target=0.55, a_trail_activate=0.25,
                                  a_trail_giveback=0.12, a_stop_loss=-0.35, b_profit_target=0.55,
                                  b_trail_activate=0.24, b_trail_giveback=0.10, b_stop_loss=-0.32),
    )
    reverted = dataclasses.replace(legacy_rules, sizing=sr.DEFAULT_RULES.sizing, exits=sr.DEFAULT_RULES.exits)
    real_cost = dataclasses.replace(reverted, cost=sr.DEFAULT_RULES.cost)
    legacy_cfg = SimConfig(fill_mode="same_close", use_volume=False, adf_field="adf_pvalue_legacy")
    steps = [
        ("1. Old settings (shared-math engine)", legacy_rules, legacy_cfg),
        ("2. Revert undisclosed exit/size edits", reverted, legacy_cfg),
        ("3. + Realistic costs (4% + $0.15)", real_cost, legacy_cfg),
        ("4. + Next-day-open fills", real_cost, dataclasses.replace(legacy_cfg, fill_mode="next_open")),
        ("5. + Volume -> PEAD breakouts on", real_cost, dataclasses.replace(legacy_cfg, fill_mode="next_open", use_volume=True)),
        ("6. + Engle-Granger ADF (FINAL)", real_cost, SimConfig()),
    ]
    print("\nAUDIT-FIX WATERFALL (in-sample window; old backtester reported +55.3% @ $2,500, +55.4% @ $5,000)")
    for cap in caps:
        print(f" ${cap:,.0f} account:")
        for label, rules, cfg in steps:
            print(_row(label, bt.run(cap, cfg, rules)))
        print(_row("SPY buy & hold", bt.benchmark(cap)))


def print_cost_sensitivity(bt, caps=(2500.0, 5000.0)):
    print("\nCOST SENSITIVITY (final rules, next-open fills)")
    for slip in (0.02, 0.04, 0.06):
        rules = dataclasses.replace(sr.DEFAULT_RULES, cost=sr.CostModel(slippage_pct_per_side=slip))
        for cap in caps:
            print(_row(f"slippage {slip*100:.0f}%/side ${cap:,.0f}", bt.run(cap, SimConfig(), rules)))


def main():
    ap = argparse.ArgumentParser(description="Options-Spread StatArb + PEAD hybrid backtester (audited)")
    ap.add_argument("--start-date", default=IN_SAMPLE[0])
    ap.add_argument("--end-date", default=IN_SAMPLE[1])
    ap.add_argument("--waterfall", action="store_true")
    ap.add_argument("--out-of-sample", action="store_true")
    ap.add_argument("--full-report", action="store_true")
    args = ap.parse_args()

    bt = HybridOptionsStatArbBacktester(args.start_date, args.end_date)
    bt.prepare_data()
    print("=" * 110)
    print(" IN-SAMPLE RESULTS (rules were tuned on this window)")
    print("=" * 110)
    print_tiers(bt)
    if args.waterfall or args.full_report:
        print_waterfall(bt)
    if args.full_report:
        print_cost_sensitivity(bt)
    if args.out_of_sample or args.full_report:
        oos = HybridOptionsStatArbBacktester(*OUT_OF_SAMPLE)
        oos.prepare_data()
        print("\n" + "=" * 110)
        print(" OUT-OF-SAMPLE RESULTS (frozen rules, never tuned on this window; includes the 2022 bear market)")
        print("=" * 110)
        print_tiers(oos, tiers=(2500.0, 5000.0))
    print("\nNOTE: option prices are modelled (Black-Scholes on realized-vol IV), not historical quotes.")


if __name__ == "__main__":
    main()
