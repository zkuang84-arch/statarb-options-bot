import datetime
import math
import numpy as np
import scipy.stats as si


class VerticalSpreadPricer:
    """
    Black-Scholes-Merton pricing for defined-risk vertical debit spreads.

    Limitations: implied volatility is ESTIMATED from realized volatility (x1.15), and the skew
    term is a small linear adjustment. Real option quotes can differ materially; the live broker
    (options_broker.py) prices from actual bid/ask quotes whenever Alpaca keys are configured.
    """

    @staticmethod
    def estimate_implied_volatility(prices, window=20, vrp_markup=1.15, min_iv=0.16, max_iv=0.85):
        """
        Estimates annualized Implied Volatility (IV) from historical close prices using realized
        log-return volatility plus the empirical Variance Risk Premium (VRP) markup (~15%).
        """
        p = np.asarray(prices, dtype=np.float64)
        p = p[np.isfinite(p) & (p > 0)]
        if len(p) < 6:
            return 0.28
        w = min(int(window), len(p) - 1)
        log_rets = np.diff(np.log(p[-(w + 1) :]))
        if len(log_rets) < 2:
            return 0.28
        realized_vol = float(np.std(log_rets, ddof=1) * math.sqrt(252.0))
        iv = realized_vol * float(vrp_markup)
        return float(max(min_iv, min(max_iv, iv)))

    @staticmethod
    def black_scholes_leg(S, K, T, r, sigma, option_type="call", q=0.0):
        """
        Computes exact Black-Scholes-Merton price and first-order Greeks (Delta, Theta/day, Vega)
        for a single European/American-approximated equity option leg.
        """
        S = float(S)
        K = float(K)
        T = max(0.0, float(T))
        r = float(r)
        sigma = max(0.05, float(sigma))
        opt = str(option_type).lower()

        if T <= 1e-6:
            intrinsic = max(0.0, S - K) if opt == "call" else max(0.0, K - S)
            delta = (1.0 if S > K else 0.0) if opt == "call" else (-1.0 if S < K else 0.0)
            return {
                "price": intrinsic,
                "delta": delta,
                "theta_daily": 0.0,
                "vega": 0.0,
            }

        sqrt_T = math.sqrt(T)
        d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T

        nd1 = float(si.norm.pdf(d1))
        exp_qt = math.exp(-q * T)
        exp_rt = math.exp(-r * T)

        if opt == "call":
            Nd1 = float(si.norm.cdf(d1))
            Nd2 = float(si.norm.cdf(d2))
            price = S * exp_qt * Nd1 - K * exp_rt * Nd2
            delta = exp_qt * Nd1
            theta_annual = (
                -(S * sigma * exp_qt * nd1) / (2.0 * sqrt_T)
                - r * K * exp_rt * Nd2
                + q * S * exp_qt * Nd1
            )
        else:
            N_neg_d1 = float(si.norm.cdf(-d1))
            N_neg_d2 = float(si.norm.cdf(-d2))
            price = K * exp_rt * N_neg_d2 - S * exp_qt * N_neg_d1
            delta = -exp_qt * N_neg_d1
            theta_annual = (
                -(S * sigma * exp_qt * nd1) / (2.0 * sqrt_T)
                + r * K * exp_rt * N_neg_d2
                - q * S * exp_qt * N_neg_d1
            )

        vega_pct = S * exp_qt * sqrt_T * nd1 * 0.01
        return {
            "price": max(0.01, float(price)),
            "delta": float(delta),
            "theta_daily": float(theta_annual / 365.0),
            "vega": float(vega_pct),
        }

    @staticmethod
    def select_optimal_spread_strikes(spot_price, direction="BULL_CALL", target_width_pct=0.045):
        """
        Selects standard OCC option strikes (k_long, k_short) for a defined-risk vertical debit spread:
          - Long Leg: Slightly In-The-Money (~1.2% ITM, ~0.62 - 0.68 Delta) for high intrinsic responsiveness
          - Short Leg: Out-of-The-Money (~3.3% OTM, ~0.30 - 0.35 Delta) to finance Theta & Vega
        """
        S = float(spot_price)
        if S <= 0:
            raise ValueError(f"spot_price must be positive, got {spot_price}")

        # Standard option chain strike increments ($0.50, $1.00, $2.50, $5.00)
        if S < 25.0:
            step = 0.50
        elif S < 120.0:
            step = 1.00
        elif S < 320.0:
            step = 2.50
        else:
            step = 5.00

        raw_width = max(step, S * float(target_width_pct))
        width = round(raw_width / step) * step
        width = max(step, width)

        dir_up = str(direction).upper()
        if dir_up in ("BULL_CALL", "LONG_CALL_SPREAD", "BULL"):
            # Buy slightly ITM call (~1.2% below spot), sell OTM call (k_long + width)
            k_long = round((S * 0.988) / step) * step
            k_short = k_long + width
            opt_type = "call"
        else:
            # Bear Put Vertical Debit Spread: Buy slightly ITM put (~1.2% above spot), sell OTM put (k_long - width)
            k_long = round((S * 1.012) / step) * step
            k_short = max(step, k_long - width)
            opt_type = "put"

        return {
            "option_type": opt_type,
            "k_long": float(round(k_long, 2)),
            "k_short": float(round(k_short, 2)),
            "width": float(round(abs(k_short - k_long), 2)),
        }

    @classmethod
    def price_vertical_spread(
        cls,
        spot_price,
        k_long,
        k_short,
        dte_days,
        iv,
        option_type="call",
        risk_free_rate=0.045,
        skew_slope=0.10,
    ):
        """
        Prices a 2-leg vertical debit spread (Long k_long, Short k_short) including realistic
        volatility skew across strikes.
        Returns per-share and per-contract (100x) metrics and net Greeks.
        """
        S = float(spot_price)
        T = max(0.0, float(dte_days) / 365.0)
        base_iv = max(0.08, float(iv))
        opt = str(option_type).lower()

        # Apply modest empirical volatility skew (OTM calls have slightly lower IV; OTM puts have higher IV)
        moneyness_long = (k_long - S) / S
        moneyness_short = (k_short - S) / S
        iv_long = max(0.08, base_iv * (1.0 - skew_slope * moneyness_long))
        iv_short = max(0.08, base_iv * (1.0 - skew_slope * moneyness_short))

        leg_long = cls.black_scholes_leg(S, k_long, T, risk_free_rate, iv_long, option_type=opt)
        leg_short = cls.black_scholes_leg(S, k_short, T, risk_free_rate, iv_short, option_type=opt)

        width = abs(float(k_short) - float(k_long))
        raw_debit = max(0.05, leg_long["price"] - leg_short["price"])
        spread_mark = min(width - 0.02, raw_debit)

        net_delta = leg_long["delta"] - leg_short["delta"]
        net_theta = leg_long["theta_daily"] - leg_short["theta_daily"]
        net_vega = leg_long["vega"] - leg_short["vega"]

        cost_per_contract = spread_mark * 100.0
        max_Value_per_contract = width * 100.0
        max_profit_per_contract = max(1.0, max_Value_per_contract - cost_per_contract)

        # Effective leverage: % change in spread value for a 1% move in underlying stock
        effective_leverage = (abs(net_delta) * S) / spread_mark if spread_mark > 0.05 else 1.0

        return {
            "option_type": opt,
            "k_long": float(k_long),
            "k_short": float(k_short),
            "width": width,
            "dte_days": float(dte_days),
            "spread_mark": float(spread_mark),
            "cost_per_contract": float(cost_per_contract),
            "max_profit_per_contract": float(max_profit_per_contract),
            "max_payout_per_contract": float(max_Value_per_contract),
            "net_delta": float(net_delta),
            "net_theta_daily": float(net_theta),
            "net_vega": float(net_vega),
            "effective_leverage": float(effective_leverage),
            "long_leg_price": float(leg_long["price"]),
            "short_leg_price": float(leg_short["price"]),
        }

    @staticmethod
    def format_occ_symbol(ticker, expiration_date, option_type, strike):
        """
        Builds standard 21-character OCC Option Symbol:
        e.g. 'UPS261120C00135000'
        """
        root = str(ticker).upper().strip()
        if isinstance(expiration_date, (datetime.date, datetime.datetime)):
            exp_str = expiration_date.strftime("%y%m%d")
        else:
            exp_str = str(expiration_date).replace("-", "")[-6:]
        cp = "C" if str(option_type).lower().startswith("c") else "P"
        strike_int = int(round(float(strike) * 1000.0))
        return f"{root}{exp_str}{cp}{strike_int:08d}"
