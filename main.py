"""
Options-Spread StatArb + PEAD Momentum hybrid bot - live / paper / dry-run runner.

Daily cycle (mirrors hybrid_backtester.py exactly):
  1. After the close (>= 16:10 ET) on COMPLETED daily bars:
       - mark open spreads, evaluate exits with strategy_rules.evaluate_exit  -> PENDING_CLOSE
       - generate Engine A / Engine B entry candidates with strategy_rules       -> pending entries
  2. At the next open (>= 09:35 ET): price spreads from live quotes and submit multi-leg limit orders
     (exits first, then entries, re-checking capacity and the daily-loss breaker).
  3. All day: reconcile order fills into the local position store.

Modes:
  python main.py --scan-once                  # preview today's decisions, no orders, nothing saved
  python main.py --status                     # show positions and equity
  python main.py --run                        # continuous scheduler (paper/live if Alpaca keys exist)
  python main.py --run --dry-run --paper-equity 2500   # simulated fills at model prices, no broker
"""

import argparse
import datetime
import time

import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import strategy_rules as sr
from cointegration_models import CointegrationAnalyzer
from data_fetcher import StatArbDataFetcher, last_completed_session_date, now_et
from logger import StatArbLogger, get_logger, local_data_dir, push_webhook
from options_broker import OptionsBroker, make_alpaca_clients
from options_spread_pricer import VerticalSpreadPricer
from pair_universe import DEFAULT_PAIR_UNIVERSE, get_unique_tickers
from pead_momentum_engine import PEADMomentumEngine
from position_store import PositionStore

logger = get_logger("HybridBot")
WINDOW = 66  # bars passed to PEAD / SMA50 / IV, identical to the backtester


def add_sessions(date, n):
    return pd.Timestamp(np.busday_offset(np.datetime64(date), int(n), roll="forward")).date()


class HybridStatArbPEADBot:
    def __init__(self, dry_run=False, paper_equity=None, rules=sr.DEFAULT_RULES):
        self.rules = rules
        tc, dc = (None, None) if dry_run else make_alpaca_clients()
        self.broker = OptionsBroker(tc, dc, rules)
        self.mode = "LIVE/PAPER" if self.broker.live else "DRY-RUN"
        self.store = PositionStore("hybrid_positions.db" if self.broker.live else "hybrid_positions_dryrun.db")
        self.data = StatArbDataFetcher()
        self.eval_log = StatArbLogger(db_file="hybrid_statarb_snapshots.db")
        self.pairs = DEFAULT_PAIR_UNIVERSE
        self.tickers = get_unique_tickers(self.pairs)
        if not self.broker.live:
            if self.store.get_meta("dry_start_equity") is None:
                self.store.set_meta("dry_start_equity", float(paper_equity or 2500.0))
            elif paper_equity is not None and float(paper_equity) != self.store.get_meta("dry_start_equity"):
                logger.warning("Existing dry-run ledger found; --paper-equity ignored. Delete "
                               f"{self.store.db_file} to restart the simulation.")
        logger.info(f"Mode: {self.mode} | state: {self.store.db_file}")

    # ------------------------------------------------------------ equity
    def equity(self):
        """Live: Alpaca equity (raises on failure). Dry-run: start + realized + open marks."""
        if self.broker.live:
            return self.broker.account_snapshot()["equity"]
        start = float(self.store.get_meta("dry_start_equity"))
        realized = sum(p["realized_pnl"] or 0.0 for p in self.store.closed())
        unreal = sum((p["last_mark_value"] if p["last_mark_value"] is not None else p["entry_cost_total"]) - p["entry_cost_total"]
                     for p in self.store.by_status("OPEN", "PENDING_CLOSE"))
        return start + realized + unreal

    # -------------------------------------------------------------- data
    def _load_market(self):
        bars = {}
        for tk in self.tickers:
            df = self.data.get_historical_dataframe(tk, lookback_days=self.rules.lookback_bars + 80)
            if df is not None and len(df) >= WINDOW:
                bars[tk] = df
        return bars

    @staticmethod
    def _breadth(bars):
        above = [float(df["Close"].iloc[-1]) > float(df["Close"].iloc[-50:].mean()) for df in bars.values()]
        return sum(above) / len(above) if above else 0.0

    # ------------------------------------------------------- decisions
    def compute_decisions(self, persist=True):
        sd = last_completed_session_date()
        bars = self._load_market()
        breadth = self._breadth(bars)
        last_bar = max(df.index[-1] for df in bars.values()).date() if bars else None
        report = {"session": sd, "last_bar": last_bar, "breadth": breadth, "exits": [], "entries": [], "notes": []}
        if last_bar is not None and last_bar < sd:
            report["notes"].append(f"Latest bar {last_bar} is older than session {sd} (holiday or stale data)")

        # 1) Exits on OPEN positions
        for pos in self.store.by_status("OPEN"):
            df = bars.get(pos["ticker"])
            if df is None:
                continue
            entry_day = pd.Timestamp(pos["entry_date"])
            bars_held = int((df.index > entry_day).sum())
            spot = float(df["Close"].iloc[-1])
            mid, _ = self.broker.mark_spread(pos, spot, df["Close"].to_numpy()[-WINDOW:])
            value = self.rules.cost.exit_value_per_contract(mid * 100.0) * pos["contracts"]
            pnl_pct = (value - pos["entry_cost_total"]) / pos["entry_cost_total"]
            peak = max(pos["peak_pnl_pct"] if pos["peak_pnl_pct"] is not None else -1.0, pnl_pct)
            locked_z = None
            if pos["engine"] == "ENGINE_A_STATARB" and pos["pair_id"]:
                pc = next(p for p in self.pairs if p["pair_id"] == pos["pair_id"])
                da, db = bars.get(pc["ticker_a"]), bars.get(pc["ticker_b"])
                if da is not None and db is not None:
                    locked_z = CointegrationAnalyzer.compute_locked_spread_z(
                        float(da["Close"].iloc[-1]), float(db["Close"].iloc[-1]),
                        pos["entry_alpha"], pos["entry_beta"], pos["entry_mu"], pos["entry_sigma"])
            reason = sr.evaluate_exit(pos["engine"], pnl_pct, peak, bars_held, pos["pair_dir"], locked_z, self.rules)
            report["exits"].append({"ticker": pos["ticker"], "pnl_pct": pnl_pct, "bars_held": bars_held, "reason": reason})
            if persist:
                self.store.update(pos["id"], bars_held=bars_held, peak_pnl_pct=peak, last_mark_value=value)
                if reason:
                    self.store.update(pos["id"], status="PENDING_CLOSE", exit_reason=reason)

        # 2) Entry candidates
        active = self.store.active()
        closing_ids = {p["id"] for p in active if p["status"] == "PENDING_CLOSE"}
        busy = {p["ticker"] for p in active if p["id"] not in closing_ids}
        try:
            eq = self.equity()
        except Exception as e:
            report["notes"].append(f"Could not read account equity ({e}); no new entries")
            eq = None
        cands = []
        if eq is not None:
            for pc in self.pairs:
                ta, tb = pc["ticker_a"], pc["ticker_b"]
                if ta not in bars or tb not in bars or self.store.in_cooldown(pc["pair_id"], sd):
                    continue
                j = pd.DataFrame({"A": bars[ta]["Close"], "B": bars[tb]["Close"]}).dropna().tail(self.rules.lookback_bars)
                if len(j) < self.rules.lookback_bars:
                    continue
                m = CointegrationAnalyzer.analyze_pair(j["A"].to_numpy(), j["B"].to_numpy())
                ok, pair_dir, why = sr.engine_a_entry_signal(m, self.rules)
                self.eval_log.log_evaluation(pc["pair_id"], ta, tb, float(j["A"].iloc[-1]), float(j["B"].iloc[-1]),
                                             m["beta_kalman"], m["adf_pvalue"], m["half_life"], m["hurst"],
                                             m["ou_z"], "ENTER" if ok else "PASS", why)
                if not ok:
                    continue
                pa, pb = float(j["A"].iloc[-1]), float(j["B"].iloc[-1])
                leg, direction = sr.engine_a_select_trade(
                    pair_dir, pa, pb, float(bars[ta]["Close"].iloc[-50:].mean()),
                    float(bars[tb]["Close"].iloc[-50:].mean()), breadth, self.rules)
                tk = ta if leg == "A" else tb
                if tk in busy or self.store.in_cooldown(tk, sd):
                    continue
                cands.append((sr.engine_a_priority(m["adf_pvalue"]), {
                    "engine": "ENGINE_A_STATARB", "setup": "STATARB", "pair_id": pc["pair_id"], "pair_dir": pair_dir,
                    "ticker": tk, "direction": direction, "size_mult": sr.engine_a_size_mult(m["adf_pvalue"], self.rules),
                    "entry_alpha": m["alpha_kalman"], "entry_beta": m["beta_kalman"], "entry_mu": m["ou_mu"],
                    "entry_sigma": m["ou_sigma_eq"],
                    "reason": f"{pc['pair_id']} {pair_dir} Z {m['prev_ou_z']:+.2f}->{m['ou_z']:+.2f} ADF(EG) p={m['adf_pvalue']:.3f}",
                }))
            if sr.engine_b_allowed(breadth, self.rules):
                for tk, df in bars.items():
                    if tk in busy or self.store.in_cooldown(tk, sd):
                        continue
                    s = PEADMomentumEngine.evaluate_ticker(tk, df["Close"].to_numpy()[-WINDOW:], df["Volume"].to_numpy()[-WINDOW:])
                    if s.get("action") == "ENTER_PEAD":
                        cands.append((sr.engine_b_priority(s["score"], self.rules), {
                            "engine": "ENGINE_B_PEAD", "setup": s["setup_type"], "pair_id": None, "pair_dir": None,
                            "ticker": tk, "direction": "BULL_CALL",
                            "size_mult": sr.engine_b_size_mult(s["setup_type"], self.rules), "reason": s["reason"],
                        }))
            else:
                report["notes"].append(f"Engine B off: breadth {breadth:.2f} < {self.rules.engine_b.min_breadth}")
        cands.sort(key=lambda x: x[0], reverse=True)
        n_slots = (sr.max_open_for_equity(eq, self.rules) - (len(active) - len(closing_ids))) if eq else 0
        seen = set(busy)
        for _, c in cands:
            if len(report["entries"]) >= max(0, n_slots):
                break
            if c["ticker"] in seen:
                continue
            seen.add(c["ticker"])
            report["entries"].append(c)
        report["equity"] = eq
        report["candidates_total"] = len(cands)
        if persist:
            self.store.set_meta("pending_entries", {"session": str(sd), "entries": report["entries"]})
            self.store.set_meta("last_decision_session", str(sd))
        return report

    # ------------------------------------------------------- execution
    def execute_at_open(self):
        today = now_et().date()
        bars = self._load_market()
        try:
            snap_eq = self.equity()
        except Exception as e:
            logger.error(f"Account equity unavailable ({e}); skipping execution this cycle")
            return
        # Exits first
        for pos in self.store.by_status("PENDING_CLOSE"):
            if pos["exit_order_id"]:
                continue
            df = bars.get(pos["ticker"])
            spot = float(df["Close"].iloc[-1]) if df is not None else None
            if spot is None:
                continue
            mid, natural = self.broker.mark_spread(pos, spot, df["Close"].to_numpy()[-WINDOW:])
            limit = self.broker.exit_limit(mid, natural)
            res = self.broker.submit_close(pos, limit)
            self.store.update(pos["id"], exit_order_id=res["order_id"], exit_limit=limit)
            if res["status"] == "filled":
                self._finalize_close(pos["id"], res["fill_price"])

        # Daily-loss breaker
        if self.broker.live:
            snap = self.broker.account_snapshot()
            if snap["last_equity"] > 0 and (snap["equity"] / snap["last_equity"] - 1) <= -self.rules.sizing.max_daily_loss_pct:
                logger.warning("Daily-loss breaker active: no new entries today")
                self.store.set_meta("pending_entries", {"session": None, "entries": []})
                return

        pend = self.store.get_meta("pending_entries", {"entries": []})
        for c in pend.get("entries", []):
            active = self.store.active()
            eq = self.equity()
            deployed = sum(p["entry_cost_total"] or 0.0 for p in active)
            ok, why = sr.can_open_new(eq, len(active), deployed, self.rules)
            if not ok:
                logger.info(f"Skip {c['ticker']}: {why}")
                break
            if c["ticker"] in {p["ticker"] for p in active}:
                continue
            df = bars.get(c["ticker"])
            if df is None:
                continue
            hist = df["Close"].to_numpy()[-WINDOW:]
            spot = float(df["Close"].iloc[-1])
            spec = self.broker.build_spread(c["ticker"], spot, c["direction"], sr.width_pct_for_equity(eq, self.rules), hist, today)
            if spec is None:
                continue
            limit = self.broker.entry_limit(spec)
            all_in = limit * 100.0 + self.rules.cost.fee_per_spread_per_side
            if sr.needs_narrow_spread(all_in, eq, self.rules):
                spec2 = self.broker.build_spread(c["ticker"], spot, c["direction"], self.rules.sizing.narrow_width_pct, hist, today)
                if spec2 is not None:
                    spec, limit = spec2, self.broker.entry_limit(spec2)
                    all_in = limit * 100.0 + self.rules.cost.fee_per_spread_per_side
            n = sr.contracts_for(all_in, eq, c["size_mult"], self.rules)
            if n <= 0:
                logger.info(f"Skip {c['ticker']}: one spread (${all_in:,.2f}) exceeds per-trade limit")
                continue
            res = self.broker.submit_open(spec, n, limit)
            sid = self.store.add_pending_open({
                **{k: c.get(k) for k in ("engine", "setup", "pair_id", "pair_dir", "ticker", "direction",
                                         "entry_alpha", "entry_beta", "entry_mu", "entry_sigma")},
                **{k: spec[k] for k in ("option_type", "occ_long", "occ_short", "k_long", "k_short", "expiration", "quote_source")},
                "contracts": n, "entry_limit": limit, "entry_order_id": res["order_id"],
                "entry_cost_total": all_in * n,
                "decision_date": pend.get("session"), "notes": c.get("reason"),
            })
            if res["status"] == "filled":
                self._finalize_open(sid, res["fill_price"])
            push_webhook("OPEN", f"{c['ticker']} {c['direction']} {n}x {spec['occ_long']}/{spec['occ_short']} @ {limit:.2f}")
        self.store.set_meta("pending_entries", {"session": None, "entries": []})

    def _finalize_open(self, sid, fill_px):
        p = self.store.get(sid)
        px = fill_px if fill_px is not None else p["entry_limit"]
        cost = (px * 100.0 + self.rules.cost.fee_per_spread_per_side) * p["contracts"]
        self.store.update(sid, status="OPEN", entry_fill=px, entry_cost_total=cost,
                          entry_date=now_et().date().isoformat(), last_mark_value=cost)

    def _finalize_close(self, sid, fill_px):
        p = self.store.get(sid)
        px = fill_px if fill_px is not None else p["exit_limit"]
        value = max(0.0, px * 100.0 - self.rules.cost.fee_per_spread_per_side) * p["contracts"]
        pnl = value - p["entry_cost_total"]
        today = now_et().date()
        self.store.update(sid, status="CLOSED", exit_fill=px, exit_value_total=value,
                          exit_date=today.isoformat(), realized_pnl=pnl)
        won = pnl > 0
        self.store.set_cooldown(p["ticker"], add_sessions(today, sr.cooldown_bars(won, False, self.rules)))
        if p["pair_id"]:
            self.store.set_cooldown(p["pair_id"], add_sessions(today, sr.cooldown_bars(won, True, self.rules)))
        push_webhook("CLOSE", f"{p['ticker']} {p['exit_reason']} PnL ${pnl:+,.2f}")

    def reconcile(self, end_of_day=False):
        for p in self.store.by_status("PENDING_OPEN"):
            status, px = self.broker.order_status(p["entry_order_id"])
            if status == "filled":
                self._finalize_open(p["id"], px)
            elif status in ("canceled", "cancelled", "expired", "rejected"):
                self.store.update(p["id"], status="CANCELLED")
            elif end_of_day:
                self.broker.cancel(p["entry_order_id"])
        for p in self.store.by_status("PENDING_CLOSE"):
            if not p["exit_order_id"]:
                continue
            status, px = self.broker.order_status(p["exit_order_id"])
            if status == "filled":
                self._finalize_close(p["id"], px)
            elif status in ("canceled", "cancelled", "expired", "rejected"):
                self.store.update(p["id"], exit_order_id=None)  # retry at the next open

    # -------------------------------------------------------- scheduler
    def run_forever(self, poll_seconds=60):
        logger.info("Scheduler started (decisions >= 16:10 ET, execution >= 09:35 ET, Ctrl+C to stop)")
        while True:
            try:
                n = now_et()
                is_weekday = n.weekday() < 5
                clock = self.broker.market_clock()
                today = n.date().isoformat()
                if clock["is_open"] and n.time() >= datetime.time(9, 35) and self.store.get_meta("last_exec_date") != today:
                    self.execute_at_open()
                    self.store.set_meta("last_exec_date", today)
                self.reconcile(end_of_day=clock["is_open"] and n.time() >= datetime.time(15, 55))
                sd = str(last_completed_session_date(n))
                if is_weekday and n.time() >= datetime.time(16, 10) and self.store.get_meta("last_decision_session") != sd:
                    self.print_report(self.compute_decisions(persist=True))
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.exception(f"Cycle error: {e}")
            time.sleep(poll_seconds)

    # ------------------------------------------------------------ output
    def print_report(self, r):
        eq = r.get("equity")
        print("\n" + "=" * 100)
        print(f" HYBRID BOT [{self.mode}] | session {r['session']} | last bar {r['last_bar']} | breadth {r['breadth']:.2f} | "
              f"equity {'n/a' if eq is None else f'${eq:,.2f}'}")
        print("=" * 100)
        for note in r["notes"]:
            print(f"  NOTE: {note}")
        if r["exits"]:
            print("  Open positions:")
            for x in r["exits"]:
                print(f"    {x['ticker']:<6} pnl {x['pnl_pct']*100:+6.1f}%  held {x['bars_held']} bars  -> {x['reason'] or 'hold'}")
        if r["entries"]:
            print(f"  Entries queued for next open ({len(r['entries'])} of {r['candidates_total']} candidates):")
            for c in r["entries"]:
                print(f"    {c['engine']:<17} {c['ticker']:<6} {c['direction']:<9} {c['setup']:<14} {c['reason']}")
        else:
            print(f"  No new entries ({r['candidates_total']} candidates).")
        print("=" * 100 + "\n")

    def print_status(self):
        try:
            eq = self.equity()
        except Exception as e:
            eq = None
            print(f"Equity unavailable: {e}")
        print(f"\n[{self.mode}] equity: {'n/a' if eq is None else f'${eq:,.2f}'} | state: {self.store.db_file}")
        for p in self.store.active():
            print(f"  {p['status']:<13} {p['ticker']:<6} {p['direction']:<9} {p['contracts']}x {p['occ_long']}/{p['occ_short']} "
                  f"cost {p['entry_cost_total'] or 0:,.2f} held {p['bars_held']}")
        closed = self.store.closed()
        if closed:
            tot = sum(p["realized_pnl"] for p in closed)
            wins = sum(1 for p in closed if p["realized_pnl"] > 0)
            print(f"  Closed trades: {len(closed)} | win rate {wins/len(closed)*100:.1f}% | realized ${tot:+,.2f}")


def main():
    ap = argparse.ArgumentParser(description="Options-Spread StatArb + PEAD hybrid bot")
    ap.add_argument("--scan-once", action="store_true", help="Preview decisions on completed bars (no orders, nothing saved)")
    ap.add_argument("--run", action="store_true", help="Run the daily scheduler")
    ap.add_argument("--status", action="store_true", help="Show positions and equity")
    ap.add_argument("--dry-run", action="store_true", help="Ignore Alpaca keys; simulate fills at model prices")
    ap.add_argument("--paper-equity", "--account-size", dest="paper_equity", type=float, default=None,
                    help="Starting equity for a NEW dry-run ledger (ignored in live/paper mode)")
    ap.add_argument("--poll", type=int, default=60)
    args = ap.parse_args()

    bot = HybridStatArbPEADBot(dry_run=args.dry_run, paper_equity=args.paper_equity)
    if bot.broker.live and args.paper_equity is not None:
        logger.warning("--paper-equity/--account-size is ignored in live/paper mode; using real Alpaca equity.")
    if args.status:
        bot.print_status()
    elif args.run:
        bot.run_forever(args.poll)
    else:
        bot.print_report(bot.compute_decisions(persist=False))


if __name__ == "__main__":
    main()
