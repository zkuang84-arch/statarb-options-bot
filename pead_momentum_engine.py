import math
import numpy as np


class PEADMomentumEngine:
    """
    Engine B of the hybrid bot: price/volume catalyst breakouts and momentum pullback hooks.

    NOTE: despite the 'PEAD' name, NO earnings dates or earnings-surprise data are used.
    'PEAD_BREAKOUT' is a proxy: a >= +2.4%, >= 1.75-sigma up day on >= 1.15x average volume that
    breaks the 20-day high inside a Stage-2 uptrend (Price > SMA20 > SMA50). It fires on any
    catalyst, not only earnings. 'MOMENTUM_HOOK' is a high 40-day information-ratio stock that
    pulled back toward SMA10/SMA20 and turned up. Volume MUST be supplied for PEAD_BREAKOUT.
    """

    @staticmethod
    def compute_rsi(prices, period=14):
        p = np.asarray(prices, dtype=np.float64)
        if len(p) < period + 2:
            return 50.0
        deltas = np.diff(p[-(period + 1) :])
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_gain = float(np.mean(gains))
        avg_loss = float(np.mean(losses))
        if avg_loss <= 1e-12:
            return 100.0 if avg_gain > 0 else 50.0
        rs = avg_gain / avg_loss
        return float(100.0 - (100.0 / (1.0 + rs)))

    @classmethod
    def evaluate_ticker(cls, ticker, prices, volumes=None):
        """
        Evaluates a single ticker's historical close series for a high-conviction PEAD or
        Cross-Sectional Momentum breakout setup suitable for a 35-DTE Bull Call Vertical Spread.
        Returns a signal dictionary with action in ('ENTER_PEAD', 'HOLD').
        """
        p = np.asarray(prices, dtype=np.float64)
        p = p[np.isfinite(p) & (p > 0)]
        if len(p) < 60:
            return {"action": "HOLD", "ticker": ticker, "reason": "Insufficient history (< 60 bars)"}

        cur_price = float(p[-1])
        prev_price = float(p[-2])
        ret_1d = (cur_price / prev_price) - 1.0
        ret_3d = (cur_price / float(p[-4])) - 1.0
        ret_20d = (cur_price / float(p[-21])) - 1.0
        ret_40d = (cur_price / float(p[-41])) - 1.0

        sma_10 = float(np.mean(p[-10:]))
        sma_20 = float(np.mean(p[-20:]))
        sma_50 = float(np.mean(p[-50:]))
        high_20_prev = float(np.max(p[-21:-1]))

        log_rets_20 = np.diff(np.log(p[-21:]))
        daily_vol = max(1e-6, float(np.std(log_rets_20, ddof=1)))
        ann_vol = daily_vol * math.sqrt(252.0)

        # Volatility-adjusted 40-day Information Ratio (risk-adjusted momentum score)
        vol_40d = daily_vol * math.sqrt(40.0)
        info_ratio_40d = ret_40d / vol_40d if vol_40d > 1e-6 else 0.0
        shock_sigma_1d = ret_1d / daily_vol if daily_vol > 1e-6 else 0.0

        rsi_14 = cls.compute_rsi(p, period=14)
        rsi_3 = cls.compute_rsi(p, period=3)

        vol_ratio = 1.0
        if volumes is not None and len(volumes) >= 21:
            v = np.asarray(volumes, dtype=np.float64)
            avg_v20 = float(np.mean(v[-21:-1]))
            if avg_v20 > 0 and math.isfinite(v[-1]):
                vol_ratio = float(v[-1]) / avg_v20

        # Strict Stage-2 Uptrend Gate: Price > SMA20 > SMA50 and positive 20d/40d momentum
        in_uptrend = (cur_price > sma_20 > sma_50) and (ret_20d > 0.02) and (ret_40d > 0.05)
        if not in_uptrend:
            return {
                "action": "HOLD",
                "ticker": ticker,
                "price": cur_price,
                "score": info_ratio_40d,
                "reason": "Not in Stage-2 uptrend",
            }

        # Setup 1: Post-Earnings / Catalyst Breakout (PEAD)
        # Sudden >= 1.8-sigma positive 1-day jump (>= +2.4%) breaking 20-day high without extreme exhaustion
        is_pead_breakout = (
            ret_1d >= 0.024
            and shock_sigma_1d >= 1.75
            and cur_price >= high_20_prev * 0.998
            and 54.0 <= rsi_14 <= 76.0
            and vol_ratio >= 1.15
            and ann_vol <= 0.55
        )

        # Setup 2: High-Information-Ratio Momentum Pullback Hook
        # Top-tier momentum leader (IR_40d >= 1.45) that pulled back for 2-3 days toward SMA10/SMA20
        # and hooked back up today (ret_1d >= +0.8%)
        prev_dip = (float(p[-2]) <= sma_10 * 1.008) and (float(p[-2]) >= sma_20 * 0.985)
        is_momentum_hook = (
            info_ratio_40d >= 1.45
            and prev_dip
            and ret_1d >= 0.008
            and cur_price > sma_10
            and 45.0 <= rsi_14 <= 68.0
            and rsi_3 <= 65.0
            and ann_vol <= 0.50
        )

        if not (is_pead_breakout or is_momentum_hook):
            return {
                "action": "HOLD",
                "ticker": ticker,
                "price": cur_price,
                "score": info_ratio_40d,
                "reason": "No catalyst breakout or momentum hook",
            }

        setup_type = "PEAD_BREAKOUT" if is_pead_breakout else "MOMENTUM_HOOK"
        conviction_score = info_ratio_40d + (0.60 if is_pead_breakout else 0.30) + 0.15 * min(3.0, shock_sigma_1d)

        return {
            "action": "ENTER_PEAD",
            "setup_type": setup_type,
            "ticker": ticker,
            "direction": "BULL_CALL",
            "price": cur_price,
            "ret_1d": ret_1d,
            "ret_20d": ret_20d,
            "ret_40d": ret_40d,
            "info_ratio_40d": info_ratio_40d,
            "shock_sigma_1d": shock_sigma_1d,
            "rsi_14": rsi_14,
            "ann_vol": ann_vol,
            "sma_20": sma_20,
            "score": float(conviction_score),
            "reason": f"{setup_type} (IR={info_ratio_40d:.2f}, 1d={ret_1d*100:+.1f}%, RSI={rsi_14:.1f})",
        }
