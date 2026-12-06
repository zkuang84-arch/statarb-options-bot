"""
Options broker adapter for vertical debit spreads.

LIVE / PAPER mode (Alpaca keys present):
  * Expirations and strikes come from Alpaca's option-contract listings (no guessed OCC symbols).
  * Prices come from the latest bid/ask quotes of both legs.
  * Orders are submitted as ONE multi-leg (order_class='mleg') limit order, so both legs fill
    together. Debits are positive limit prices, credits are negative (Alpaca convention).

DRY-RUN mode (no keys, or --dry-run):
  * Expiration = the Friday on/after today + target DTE; strikes from the standard-increment model.
  * Prices from VerticalSpreadPricer (Black-Scholes on realized-vol IV), quote_source='MODEL'.
  * Orders "fill" immediately at mid +/- the strategy cost model, exactly like the backtester.
"""

import datetime
import math
import os
import uuid

from logger import get_logger
from options_spread_pricer import VerticalSpreadPricer
import strategy_rules as sr

logger = get_logger("OptionsBroker")

try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetOptionContractsRequest, LimitOrderRequest, OptionLegRequest
    from alpaca.trading.enums import (AssetStatus, ContractType, OrderClass, OrderSide,
                                      PositionIntent, TimeInForce)
    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.data.requests import OptionLatestQuoteRequest
    ALPACA_AVAILABLE = True
except ImportError:  # pragma: no cover
    ALPACA_AVAILABLE = False


def make_alpaca_clients():
    """Returns (trading_client, option_data_client) or (None, None) if keys/library are missing."""
    key = os.getenv("ALPACA_API_KEY", "")
    secret = os.getenv("ALPACA_SECRET_KEY", "")
    if not ALPACA_AVAILABLE or not key or not secret or "your_" in key.lower() or "your_" in secret.lower():
        return None, None
    paper = "paper" in os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    try:
        return TradingClient(key, secret, paper=paper), OptionHistoricalDataClient(key, secret)
    except Exception as e:
        logger.error(f"Could not create Alpaca clients: {e}")
        return None, None


def _round_cents_up(x):
    return math.ceil(round(x * 100.0, 6)) / 100.0


def _round_cents_down(x):
    return math.floor(round(x * 100.0, 6)) / 100.0


class OptionsBroker:
    # Fraction of the distance from mid toward the natural price we are willing to pay/give up.
    LIMIT_AGGRESSION = 0.30

    def __init__(self, trading_client=None, data_client=None, rules=sr.DEFAULT_RULES):
        self.tc = trading_client
        self.dc = data_client
        self.rules = rules
        self.live = trading_client is not None and data_client is not None
        self.feed = os.getenv("ALPACA_OPTIONS_FEED", "indicative")  # 'opra' needs a paid data plan

    # ------------------------------------------------------------ contracts
    def _list_contracts(self, underlying, option_type, today):
        s = self.rules.sizing
        req = GetOptionContractsRequest(
            underlying_symbols=[underlying],
            status=AssetStatus.ACTIVE,
            type=ContractType.CALL if option_type == "call" else ContractType.PUT,
            expiration_date_gte=today + datetime.timedelta(days=s.min_dte),
            expiration_date_lte=today + datetime.timedelta(days=s.max_dte),
            limit=1000,
        )
        out = []
        while True:
            resp = self.tc.get_option_contracts(req)
            out.extend(c for c in (resp.option_contracts or []) if getattr(c, "tradable", True))
            token = getattr(resp, "next_page_token", None)
            if not token:
                break
            req.page_token = token
        return out

    @staticmethod
    def _model_expiration(today, target_dte):
        exp = today + datetime.timedelta(days=target_dte)
        return exp + datetime.timedelta(days=(4 - exp.weekday()) % 7)

    def _quotes(self, symbols):
        res = self.dc.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=list(symbols), feed=self.feed))
        out = {}
        for sym in symbols:
            q = res.get(sym)
            if q is None:
                return None
            bid, ask = float(q.bid_price or 0.0), float(q.ask_price or 0.0)
            if ask <= 0 or bid < 0 or ask < bid:
                return None
            out[sym] = (bid, ask)
        return out

    # --------------------------------------------------------- build spread
    def build_spread(self, underlying, spot, direction, width_pct, prices_history, today=None):
        """
        Returns a spread spec with real (live) or modelled (dry-run) contracts and prices, or None.
        Prices are PER SHARE; multiply by 100 for per-contract dollars.
        """
        today = today or datetime.date.today()
        target = VerticalSpreadPricer.select_optimal_spread_strikes(spot, direction=direction, target_width_pct=width_pct)
        opt = target["option_type"]
        if not self.live:
            exp = self._model_expiration(today, self.rules.sizing.target_dte)
            iv = VerticalSpreadPricer.estimate_implied_volatility(prices_history)
            priced = VerticalSpreadPricer.price_vertical_spread(
                spot_price=spot, k_long=target["k_long"], k_short=target["k_short"],
                dte_days=(exp - today).days, iv=iv, option_type=opt)
            mid = priced["spread_mark"]
            return {
                "ticker": underlying, "direction": direction, "option_type": opt,
                "k_long": target["k_long"], "k_short": target["k_short"], "expiration": exp.isoformat(),
                "occ_long": VerticalSpreadPricer.format_occ_symbol(underlying, exp, opt, target["k_long"]),
                "occ_short": VerticalSpreadPricer.format_occ_symbol(underlying, exp, opt, target["k_short"]),
                "mid_debit": mid, "natural_debit": mid, "quote_source": "MODEL", "iv": iv,
            }

        contracts = self._list_contracts(underlying, opt, today)
        if not contracts:
            logger.warning(f"No listed {opt} contracts for {underlying} in DTE window")
            return None
        tgt_exp = today + datetime.timedelta(days=self.rules.sizing.target_dte)
        exps = sorted({c.expiration_date for c in contracts}, key=lambda e: (abs((e - tgt_exp).days), e))
        exp = exps[0]
        chain = {float(c.strike_price): c.symbol for c in contracts if c.expiration_date == exp}
        strikes = sorted(chain)
        k_long = min(strikes, key=lambda k: abs(k - target["k_long"]))
        if opt == "call":
            cands = [k for k in strikes if k > k_long]
        else:
            cands = [k for k in strikes if k < k_long]
        if not cands:
            return None
        k_short = min(cands, key=lambda k: abs(k - target["k_short"]))
        sym_l, sym_s = chain[k_long], chain[k_short]
        q = self._quotes([sym_l, sym_s])
        if q is None:
            logger.warning(f"Missing/invalid quotes for {sym_l} / {sym_s}")
            return None
        (bl, al), (bs, as_) = q[sym_l], q[sym_s]
        mid = (bl + al) / 2.0 - (bs + as_) / 2.0
        natural = al - bs
        width = abs(k_short - k_long)
        if mid <= 0.05 or natural >= width:
            return None
        return {
            "ticker": underlying, "direction": direction, "option_type": opt,
            "k_long": k_long, "k_short": k_short, "expiration": exp.isoformat(),
            "occ_long": sym_l, "occ_short": sym_s, "mid_debit": mid, "natural_debit": natural,
            "quote_source": "LIVE", "leg_quotes": q,
        }

    # ----------------------------------------------------------------- mark
    def mark_spread(self, pos, spot, prices_history, today=None):
        """Returns (mid_value, natural_credit) per share for an open spread."""
        today = today or datetime.date.today()
        if self.live:
            q = self._quotes([pos["occ_long"], pos["occ_short"]])
            if q is not None:
                (bl, al), (bs, as_) = q[pos["occ_long"]], q[pos["occ_short"]]
                return max(0.0, (bl + al) / 2.0 - (bs + as_) / 2.0), max(0.0, bl - as_)
            logger.warning(f"Quote unavailable for {pos['ticker']} spread; using model mark")
        exp = datetime.date.fromisoformat(pos["expiration"])
        iv = VerticalSpreadPricer.estimate_implied_volatility(prices_history)
        priced = VerticalSpreadPricer.price_vertical_spread(
            spot_price=spot, k_long=pos["k_long"], k_short=pos["k_short"],
            dte_days=max(1, (exp - today).days), iv=iv, option_type=pos["option_type"])
        return priced["spread_mark"], priced["spread_mark"]

    # --------------------------------------------------------------- orders
    def entry_limit(self, spec):
        if spec["quote_source"] != "LIVE":
            return round(spec["mid_debit"] * (1.0 + self.rules.cost.slippage_pct_per_side), 2)
        m, n = spec["mid_debit"], spec["natural_debit"]
        return _round_cents_up(min(n, m + self.LIMIT_AGGRESSION * (n - m)))

    def exit_limit(self, mid_value, natural_credit, live_quote=True):
        if not self.live or not live_quote:
            return round(max(0.01, mid_value * (1.0 - self.rules.cost.slippage_pct_per_side)), 2)
        return max(0.01, _round_cents_down(max(natural_credit, mid_value - self.LIMIT_AGGRESSION * (mid_value - natural_credit))))

    def submit_open(self, spec, contracts, limit_debit):
        cid = f"hyb_open_{uuid.uuid4().hex[:12]}"
        if not self.live:
            logger.info(f"[DRY RUN] OPEN {contracts}x {spec['occ_long']} / -{spec['occ_short']} @ {limit_debit:.2f} debit")
            return {"order_id": f"dry_{cid}", "status": "filled", "fill_price": limit_debit}
        req = LimitOrderRequest(
            qty=int(contracts), order_class=OrderClass.MLEG, time_in_force=TimeInForce.DAY,
            limit_price=round(float(limit_debit), 2), client_order_id=cid,
            legs=[
                OptionLegRequest(symbol=spec["occ_long"], ratio_qty=1, side=OrderSide.BUY,
                                 position_intent=PositionIntent.BUY_TO_OPEN),
                OptionLegRequest(symbol=spec["occ_short"], ratio_qty=1, side=OrderSide.SELL,
                                 position_intent=PositionIntent.SELL_TO_OPEN),
            ],
        )
        o = self.tc.submit_order(order_data=req)
        logger.info(f"Submitted OPEN mleg {contracts}x {spec['occ_long']}/{spec['occ_short']} @ {limit_debit:.2f} (id={o.id})")
        return {"order_id": str(o.id), "status": str(o.status.value if hasattr(o.status, 'value') else o.status), "fill_price": None}

    def submit_close(self, pos, limit_credit):
        cid = f"hyb_close_{uuid.uuid4().hex[:12]}"
        if not self.live:
            logger.info(f"[DRY RUN] CLOSE {pos['contracts']}x {pos['occ_long']} / -{pos['occ_short']} @ {limit_credit:.2f} credit")
            return {"order_id": f"dry_{cid}", "status": "filled", "fill_price": limit_credit}
        req = LimitOrderRequest(
            qty=int(pos["contracts"]), order_class=OrderClass.MLEG, time_in_force=TimeInForce.DAY,
            limit_price=-round(float(limit_credit), 2), client_order_id=cid,
            legs=[
                OptionLegRequest(symbol=pos["occ_long"], ratio_qty=1, side=OrderSide.SELL,
                                 position_intent=PositionIntent.SELL_TO_CLOSE),
                OptionLegRequest(symbol=pos["occ_short"], ratio_qty=1, side=OrderSide.BUY,
                                 position_intent=PositionIntent.BUY_TO_CLOSE),
            ],
        )
        o = self.tc.submit_order(order_data=req)
        logger.info(f"Submitted CLOSE mleg {pos['contracts']}x {pos['occ_long']}/{pos['occ_short']} @ {limit_credit:.2f} credit (id={o.id})")
        return {"order_id": str(o.id), "status": str(o.status.value if hasattr(o.status, 'value') else o.status), "fill_price": None}

    def order_status(self, order_id):
        """Returns (status, abs_fill_price_per_share or None)."""
        if order_id.startswith("dry_"):
            return "filled", None
        o = self.tc.get_order_by_id(order_id)
        status = str(o.status.value if hasattr(o.status, "value") else o.status).lower()
        px = o.filled_avg_price
        return status, (abs(float(px)) if px is not None else None)

    def cancel(self, order_id):
        if order_id.startswith("dry_"):
            return
        try:
            self.tc.cancel_order_by_id(order_id)
        except Exception as e:
            logger.warning(f"Cancel failed for {order_id}: {e}")

    # -------------------------------------------------------------- account
    def account_snapshot(self):
        """Returns dict(equity, last_equity) from Alpaca. Raises on failure (never silently guesses)."""
        a = self.tc.get_account()
        return {"equity": float(a.equity), "last_equity": float(a.last_equity)}

    def market_clock(self):
        if self.live:
            c = self.tc.get_clock()
            return {"is_open": bool(c.is_open)}
        from data_fetcher import now_et
        n = now_et()
        return {"is_open": n.weekday() < 5 and datetime.time(9, 30) <= n.time() < datetime.time(16, 0)}
