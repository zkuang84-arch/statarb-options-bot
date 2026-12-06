"""
Single source of truth for the Options-Spread StatArb + PEAD hybrid strategy.

Both `main.py` (live / paper) and `hybrid_backtester.py` import these rules so the
strategy that is traded is exactly the strategy that was tested.

Every parameter value here is FROZEN. Changing any value is a strategy change and
must be followed by re-running the in-sample AND out-of-sample backtests
(`python hybrid_backtester.py --full-report`).

Frozen-parameter provenance (2026-10-18 audit):
  - Engine A / B entry thresholds, strike widths and sizing: as used in the
    pre-consolidation backtester (tuned in-sample on 2024-06 -> 2026-10).
  - Exit rules: the ORIGINAL pre-consolidation values. The consolidation rewrite had
    silently changed them (and the fee) and was reverted during the audit fixes.
  - Cost model: raised to realistic retail levels (see CostModel).
"""

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CostModel:
    # Slippage paid vs. the theoretical / mid spread value, per side, as a fraction of
    # the spread value. Retail 2-leg debit spreads costing $1-$5 typically fill
    # 2%-8% away from mid per side; 4% is a moderate default.
    slippage_pct_per_side: float = 0.04
    # $ per spread (2 legs) per side. Commission-free brokers still pass through
    # regulatory/clearing fees (~$0.03-$0.07 per contract leg).
    fee_per_spread_per_side: float = 0.15

    def entry_cost_per_contract(self, mid_cost_per_contract):
        return float(mid_cost_per_contract) * (1.0 + self.slippage_pct_per_side) + self.fee_per_spread_per_side

    def exit_value_per_contract(self, mid_value_per_contract):
        return max(0.0, float(mid_value_per_contract) * (1.0 - self.slippage_pct_per_side) - self.fee_per_spread_per_side)


# ---------------------------------------------------------------------------
# Engine A (cointegrated pairs -> vertical spread) entry rules
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EngineARules:
    hook_z: float = 1.90            # previous bar must be beyond +/- hook_z
    min_abs_z: float = 1.25         # current |Z| band after hooking back toward the mean
    max_abs_z: float = 3.25
    min_return_corr: float = 0.45
    max_adf_pvalue: float = 0.06    # Engle-Granger p-value on the full lookback spread
    max_5d_jump: float = 0.040      # largest 1-day log-spread move over the last 5 days
    min_half_life: float = 1.5
    max_half_life: float = 18.0
    max_hurst: float = 0.48
    high_conviction_adf: float = 0.03
    high_conviction_size_mult: float = 1.15
    # Twin selection
    long_spread_sma_tolerance: float = 0.97
    breadth_bull_threshold: float = 0.50


# ---------------------------------------------------------------------------
# Engine B (PEAD breakout / momentum hook) gating
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EngineBRules:
    min_breadth: float = 0.48
    score_weight: float = 0.65
    breakout_size_mult: float = 1.10


# ---------------------------------------------------------------------------
# Portfolio sizing / spread construction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SizingRules:
    min_margin_equity: float = 2000.0       # FINRA Rule 4210 margin-account minimum
    spread_alloc_pct: float = 0.13          # target $ risk per spread as % of equity
    max_cost_per_contract_pct: float = 0.14 # skip if ONE contract (all-in) exceeds this % of equity
    narrow_trigger_pct: float = 0.12        # try a 1-step-wide spread if one contract exceeds this
    max_deployed_pct: float = 0.55          # max total debit at risk as % of equity
    max_open_spreads: int = 4
    small_account_equity: float = 3200.0
    small_account_max_open: int = 3
    width_pct_small: float = 0.025
    width_pct_large: float = 0.040
    narrow_width_pct: float = 0.008
    target_dte: int = 35
    min_dte: int = 25
    max_dte: int = 50
    max_daily_loss_pct: float = 0.04        # live circuit breaker: no new entries after a 4% down day


# ---------------------------------------------------------------------------
# Exit rules (evaluated on completed daily bars)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExitRules:
    a_profit_target: float = 0.42
    a_trail_activate: float = 0.22
    a_trail_giveback: float = 0.10
    a_stop_loss: float = -0.32
    a_time_stop_bars: int = 14
    a_reversion_z: float = 0.05
    a_reversion_min_pnl: float = -0.05
    b_profit_target: float = 0.45
    b_trail_activate: float = 0.20
    b_trail_giveback: float = 0.09
    b_stop_loss: float = -0.28
    b_time_stop_bars: int = 10
    min_hold_bars: int = 1                  # never open and close on the same day (PDT)
    win_cooldown_bars: int = 2
    loss_cooldown_ticker_bars: int = 6
    loss_cooldown_pair_bars: int = 7


@dataclass(frozen=True)
class StrategyRules:
    cost: CostModel = field(default_factory=CostModel)
    engine_a: EngineARules = field(default_factory=EngineARules)
    engine_b: EngineBRules = field(default_factory=EngineBRules)
    sizing: SizingRules = field(default_factory=SizingRules)
    exits: ExitRules = field(default_factory=ExitRules)
    lookback_bars: int = 126


DEFAULT_RULES = StrategyRules()


# ---------------------------------------------------------------------------
# Shared decision functions
# ---------------------------------------------------------------------------
def engine_a_entry_signal(metrics, rules=DEFAULT_RULES):
    """
    metrics: dict from CointegrationAnalyzer.analyze_pair (or an equivalent precomputed row).
    Returns (ok: bool, pair_dir: 'LONG_SPREAD'|'SHORT_SPREAD'|None, reason: str).
    """
    r = rules.engine_a
    cur_z = float(metrics["ou_z"])
    prev_z = float(metrics["prev_ou_z"])
    long_hook = prev_z <= -r.hook_z and cur_z > prev_z and -r.max_abs_z <= cur_z <= -r.min_abs_z
    short_hook = prev_z >= r.hook_z and cur_z < prev_z and r.min_abs_z <= cur_z <= r.max_abs_z
    if not (long_hook or short_hook):
        return False, None, f"No Z hook (prev={prev_z:+.2f}, cur={cur_z:+.2f})"
    checks = [
        (metrics["return_corr"] >= r.min_return_corr, f"corr {metrics['return_corr']:.2f} < {r.min_return_corr}"),
        (metrics["adf_pvalue"] <= r.max_adf_pvalue, f"ADF p {metrics['adf_pvalue']:.3f} > {r.max_adf_pvalue}"),
        (metrics["max_5d_jump"] <= r.max_5d_jump, f"5d jump {metrics['max_5d_jump']:.3f} > {r.max_5d_jump}"),
        (bool(metrics["is_mean_reverting"]), "spread not mean-reverting"),
        (r.min_half_life <= metrics["half_life"] <= r.max_half_life, f"half-life {metrics['half_life']:.1f}d out of range"),
        (metrics["hurst"] <= r.max_hurst, f"Hurst {metrics['hurst']:.2f} > {r.max_hurst}"),
    ]
    for ok, why in checks:
        if not ok:
            return False, None, why
    return True, ("LONG_SPREAD" if cur_z < 0 else "SHORT_SPREAD"), "Cointegrated Z hook"


def engine_a_select_trade(pair_dir, price_a, price_b, sma50_a, sma50_b, breadth, rules=DEFAULT_RULES):
    """
    Converts a pair signal into a single-name vertical spread.
    Returns (leg: 'A'|'B', direction: 'BULL_CALL'|'BEAR_PUT').
    """
    r = rules.engine_a
    if pair_dir == "LONG_SPREAD":
        # A is cheap vs B
        if price_a >= sma50_a * r.long_spread_sma_tolerance or breadth >= r.breadth_bull_threshold:
            return "A", "BULL_CALL"
        return "B", "BEAR_PUT"
    # SHORT_SPREAD: A is rich vs B
    if price_b >= sma50_b and breadth >= r.breadth_bull_threshold:
        return "B", "BULL_CALL"
    return "A", "BEAR_PUT"


def engine_a_priority(adf_pvalue):
    return 2.0 - float(adf_pvalue) * 10.0


def engine_a_size_mult(adf_pvalue, rules=DEFAULT_RULES):
    return rules.engine_a.high_conviction_size_mult if adf_pvalue <= rules.engine_a.high_conviction_adf else 1.0


def engine_b_allowed(breadth, rules=DEFAULT_RULES):
    return breadth >= rules.engine_b.min_breadth


def engine_b_priority(score, rules=DEFAULT_RULES):
    return float(score) * rules.engine_b.score_weight


def engine_b_size_mult(setup_type, rules=DEFAULT_RULES):
    return rules.engine_b.breakout_size_mult if setup_type == "PEAD_BREAKOUT" else 1.0


def width_pct_for_equity(equity, rules=DEFAULT_RULES):
    s = rules.sizing
    return s.width_pct_small if equity <= s.small_account_equity else s.width_pct_large


def max_open_for_equity(equity, rules=DEFAULT_RULES):
    s = rules.sizing
    return s.small_account_max_open if equity < s.small_account_equity else s.max_open_spreads


def can_open_new(equity, n_open, deployed_cost, rules=DEFAULT_RULES):
    s = rules.sizing
    if equity < s.min_margin_equity:
        return False, f"Equity ${equity:,.2f} below ${s.min_margin_equity:,.0f} margin floor"
    if n_open >= max_open_for_equity(equity, rules):
        return False, "Max open spreads reached"
    if deployed_cost >= equity * s.max_deployed_pct:
        return False, "Max deployed capital reached"
    return True, ""


def needs_narrow_spread(all_in_cost_per_contract, equity, rules=DEFAULT_RULES):
    return all_in_cost_per_contract > equity * rules.sizing.narrow_trigger_pct


def contracts_for(all_in_cost_per_contract, equity, size_mult=1.0, rules=DEFAULT_RULES):
    """Number of spreads to buy given the ALL-IN (slippage + fees) cost of one spread."""
    s = rules.sizing
    c = float(all_in_cost_per_contract)
    if c <= 0 or c > equity * s.max_cost_per_contract_pct:
        return 0
    budget = equity * s.spread_alloc_pct * float(size_mult)
    return max(1, int(budget // c))


def evaluate_exit(engine, pnl_pct, peak_pnl_pct, bars_held, pair_dir=None, locked_z=None, rules=DEFAULT_RULES):
    """
    engine: 'ENGINE_A_STATARB' or 'ENGINE_B_PEAD'. pnl_pct is net of exit costs.
    Returns exit reason string or None.
    """
    x = rules.exits
    if bars_held < x.min_hold_bars:
        return None
    if engine == "ENGINE_A_STATARB":
        if locked_z is not None and pnl_pct > x.a_reversion_min_pnl:
            if pair_dir == "LONG_SPREAD" and locked_z >= -x.a_reversion_z:
                return "STATARB_MEAN_REVERSION"
            if pair_dir == "SHORT_SPREAD" and locked_z <= x.a_reversion_z:
                return "STATARB_MEAN_REVERSION"
        if pnl_pct >= x.a_profit_target:
            return "SPREAD_PROFIT_TARGET"
        if peak_pnl_pct >= x.a_trail_activate and pnl_pct <= peak_pnl_pct - x.a_trail_giveback:
            return "TRAILING_SPREAD_LOCK"
        if pnl_pct <= x.a_stop_loss:
            return "SPREAD_STOP_LOSS"
        if bars_held >= x.a_time_stop_bars:
            return "TIME_STOP"
        return None
    if pnl_pct >= x.b_profit_target:
        return "PEAD_PROFIT_TARGET"
    if peak_pnl_pct >= x.b_trail_activate and pnl_pct <= peak_pnl_pct - x.b_trail_giveback:
        return "PEAD_TRAILING_LOCK"
    if pnl_pct <= x.b_stop_loss:
        return "SPREAD_STOP_LOSS"
    if bars_held >= x.b_time_stop_bars:
        return "TIME_STOP"
    return None


def cooldown_bars(won, is_pair, rules=DEFAULT_RULES):
    x = rules.exits
    if won:
        return x.win_cooldown_bars
    return x.loss_cooldown_pair_bars if is_pair else x.loss_cooldown_ticker_bars
