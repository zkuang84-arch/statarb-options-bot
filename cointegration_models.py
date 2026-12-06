import math
import numpy as np
import scipy.stats as si


class KalmanPairFilter:
    """
    2-State Recursive Linear Kalman Filter for dynamic pairs trading.
    Models the log-price relationship:
        y_t = alpha_t + beta_t * x_t + v_t,   v_t ~ N(0, R)
        theta_t = theta_{t-1} + w_t,          w_t ~ N(0, Q)
    where theta_t = [alpha_t, beta_t]^T is the slowly-varying structural intercept and hedge ratio.
    """

    def __init__(self, delta=1e-4, obs_variance=1e-3, init_alpha=0.0, init_beta=1.0):
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if obs_variance <= 0.0:
            raise ValueError(f"obs_variance must be positive, got {obs_variance}")

        self.delta = float(delta)
        self.R = float(obs_variance)
        self.trans_cov = (self.delta / (1.0 - self.delta)) * np.eye(2, dtype=np.float64)

        self.theta = np.array([float(init_alpha), float(init_beta)], dtype=np.float64)
        self.P = np.eye(2, dtype=np.float64) * 0.01
        self.is_initialized = False
        self.n_obs = 0

    def reset(self, init_alpha=0.0, init_beta=1.0):
        self.theta = np.array([float(init_alpha), float(init_beta)], dtype=np.float64)
        self.P = np.eye(2, dtype=np.float64) * 0.01
        self.is_initialized = False
        self.n_obs = 0

    def update(self, y_val, x_val):
        y = float(y_val)
        x = float(x_val)
        if not (math.isfinite(y) and math.isfinite(x)):
            raise ValueError(f"Kalman inputs must be finite, got y={y_val}, x={x_val}")

        if not self.is_initialized:
            if abs(x) > 1e-8 and self.n_obs == 0:
                self.theta = np.array([0.0, y / x], dtype=np.float64)
            self.is_initialized = True

        prior_alpha = float(self.theta[0])
        prior_beta = float(self.theta[1])

        P_prior = self.P + self.trans_cov
        H = np.array([1.0, x], dtype=np.float64)

        y_pred = float(np.dot(H, self.theta))
        innovation = y - y_pred

        F = float(np.dot(H, np.dot(P_prior, H)) + self.R)
        F = max(F, 1e-12)
        innovation_std = math.sqrt(F)
        kalman_z = innovation / innovation_std

        K = np.dot(P_prior, H) / F
        self.theta = self.theta + K * innovation

        I_KH = np.eye(2, dtype=np.float64) - np.outer(K, H)
        self.P = np.dot(I_KH, np.dot(P_prior, I_KH.T)) + np.outer(K, K) * self.R

        self.n_obs += 1
        if self.n_obs > 15:
            self.R = 0.97 * self.R + 0.03 * max(2e-4, min(0.02, innovation * innovation))

        return {
            "alpha": prior_alpha,
            "beta": prior_beta,
            "post_alpha": float(self.theta[0]),
            "post_beta": float(self.theta[1]),
            "spread": float(innovation),
            "innovation": float(innovation),
            "innovation_std": float(innovation_std),
            "kalman_z": float(kalman_z),
        }

    def batch_filter(self, y_series, x_series):
        y_arr = np.asarray(y_series, dtype=np.float64)
        x_arr = np.asarray(x_series, dtype=np.float64)
        if len(y_arr) != len(x_arr) or len(y_arr) < 5:
            raise ValueError("y_series and x_series must have matching length >= 5")

        seed_n = min(30, len(y_arr))
        X_seed = np.column_stack([np.ones(seed_n), x_arr[:seed_n]])
        try:
            params, _, _, _ = np.linalg.lstsq(X_seed, y_arr[:seed_n], rcond=None)
            init_alpha, init_beta = float(params[0]), float(params[1])
            resid_var = float(np.var(y_arr[:seed_n] - (init_alpha + init_beta * x_arr[:seed_n])))
        except Exception:
            init_alpha, init_beta = 0.0, 1.0
            resid_var = 1e-3

        self.reset(init_alpha=init_alpha, init_beta=init_beta)
        self.P = np.eye(2, dtype=np.float64) * 0.005
        self.R = max(2e-4, resid_var if resid_var > 0 else 1e-3)
        self.is_initialized = True

        n = len(y_arr)
        alphas = np.zeros(n, dtype=np.float64)
        betas = np.zeros(n, dtype=np.float64)
        spreads = np.zeros(n, dtype=np.float64)
        innovations = np.zeros(n, dtype=np.float64)
        innovation_stds = np.zeros(n, dtype=np.float64)
        kalman_zs = np.zeros(n, dtype=np.float64)

        for i in range(n):
            res = self.update(y_arr[i], x_arr[i])
            alphas[i] = res["alpha"]
            betas[i] = res["beta"]
            spreads[i] = res["spread"]
            innovations[i] = res["innovation"]
            innovation_stds[i] = res["innovation_std"]
            kalman_zs[i] = res["kalman_z"]

        return {
            "alphas": alphas,
            "betas": betas,
            "spreads": spreads,
            "innovations": innovations,
            "innovation_stds": innovation_stds,
            "kalman_zs": kalman_zs,
        }


class OrnsteinUhlenbeckModel:
    """
    Calibrates a continuous-time Ornstein-Uhlenbeck (OU) mean-reverting stochastic process:
        dS_t = kappa * (mu - S_t) dt + sigma_ou dW_t
    from discrete spread observations S_0, S_1, ..., S_n via exact AR(1) / Maximum Likelihood mapping.
    """

    @staticmethod
    def fit(spread_series, dt=1.0):
        s = np.asarray(spread_series, dtype=np.float64)
        s = s[np.isfinite(s)]
        if len(s) < 15:
            return {
                "kappa": 0.0,
                "mu": float(np.mean(s)) if len(s) > 0 else 0.0,
                "sigma_ou": 0.0,
                "sigma_eq": 1.0,
                "half_life": float("inf"),
                "z_score": 0.0,
                "prev_z_score": 0.0,
                "ar1_b": 1.0,
                "is_mean_reverting": False,
            }

        x = s[:-1]
        y = s[1:]
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        x_dev = x - x_mean
        denom = float(np.dot(x_dev, x_dev))

        if denom <= 1e-14:
            return {
                "kappa": 0.0,
                "mu": y_mean,
                "sigma_ou": 0.0,
                "sigma_eq": 1.0,
                "half_life": float("inf"),
                "z_score": 0.0,
                "prev_z_score": 0.0,
                "ar1_b": 1.0,
                "is_mean_reverting": False,
            }

        b = float(np.dot(x_dev, y - y_mean) / denom)
        a = y_mean - b * x_mean
        residuals = y - (a + b * x)
        sigma_u = float(np.std(residuals, ddof=2)) if len(residuals) > 2 else float(np.std(residuals))

        sample_std = max(1e-8, float(np.std(s, ddof=1)))
        sample_mean = float(np.mean(s))

        if not (0.001 < b < 0.9995):
            return {
                "kappa": 0.0,
                "mu": sample_mean,
                "sigma_ou": sigma_u,
                "sigma_eq": sample_std,
                "half_life": float("inf"),
                "z_score": float((s[-1] - sample_mean) / sample_std),
                "prev_z_score": float((s[-2] - sample_mean) / sample_std) if len(s) >= 2 else 0.0,
                "ar1_b": b,
                "is_mean_reverting": False,
            }

        kappa = -math.log(b) / float(dt)
        mu_ou = a / (1.0 - b)
        sigma_eq = sigma_u / math.sqrt(max(1e-12, 1.0 - b * b))
        sigma_ou = sigma_eq * math.sqrt(2.0 * kappa)
        half_life = math.log(2.0) / kappa

        # Anchor equilibrium mean to the rolling window sample mean so it never extrapolates outside the data range
        robust_mu = sample_mean
        robust_sigma = max(1e-8, 0.5 * sigma_eq + 0.5 * sample_std)

        z_score = float((s[-1] - robust_mu) / robust_sigma)
        prev_z = float((s[-2] - robust_mu) / robust_sigma) if len(s) >= 2 else z_score

        return {
            "kappa": float(kappa),
            "mu": float(robust_mu),
            "mu_asymptotic": float(mu_ou),
            "sigma_ou": float(sigma_ou),
            "sigma_eq": float(robust_sigma),
            "half_life": float(half_life),
            "z_score": z_score,
            "prev_z_score": prev_z,
            "ar1_b": float(b),
            "is_mean_reverting": True,
        }


class CointegrationAnalyzer:
    """
    Econometric testing suite for pairs trading:
      1. Augmented Dickey-Fuller (ADF) stationarity test with MacKinnon p-value approximation
      2. Shrinkage-regularized Kalman + OLS cointegration hedge ratio (preserving dollar/sector neutrality)
      3. Variance-Ratio Hurst Exponent estimator (H < 0.5 indicates mean reversion)
    """

    @staticmethod
    def adf_test(series, max_lags=1, method="df"):
        """
        Augmented Dickey-Fuller regression with constant.
        method='df' -> plain Dickey-Fuller critical values (series observed directly).
        method='eg' -> Engle-Granger residual-based critical values (2 variables, constant),
                       which are the correct ones when the series is a spread built from an
                       estimated hedge ratio (5% critical value ~ -3.34 instead of -2.86).
        """
        y = np.asarray(series, dtype=np.float64)
        y = y[np.isfinite(y)]
        n = len(y)
        if n < 20:
            return {
                "adf_stat": 0.0,
                "p_value": 1.0,
                "is_stationary_5pct": False,
                "is_stationary_10pct": False,
            }

        dy = np.diff(y)
        p = max(0, int(max_lags))
        if p == 0:
            y_lag = y[:-1]
            target = dy
            X = np.column_stack([np.ones(len(target)), y_lag])
        else:
            target = dy[p:]
            y_lag = y[p:-1]
            cols = [np.ones(len(target)), y_lag]
            for lag in range(1, p + 1):
                cols.append(dy[p - lag : len(dy) - lag])
            X = np.column_stack(cols)

        try:
            beta_hat, _, _, _ = np.linalg.lstsq(X, target, rcond=None)
            resid = target - np.dot(X, beta_hat)
            dof = max(1, len(target) - X.shape[1])
            s2 = float(np.dot(resid, resid)) / dof
            cov_beta = s2 * np.linalg.pinv(np.dot(X.T, X))
            se_gamma = math.sqrt(max(1e-16, float(cov_beta[1, 1])))
            adf_stat = float(beta_hat[1] / se_gamma)
        except Exception:
            adf_stat = 0.0

        if method == "eg":
            p_val = CointegrationAnalyzer._engle_granger_pvalue(adf_stat)
            crit5, crit10 = -3.34, -3.04
        else:
            p_val = CointegrationAnalyzer._mackinnon_adf_pvalue(adf_stat, n=len(target))
            crit5, crit10 = -2.86, -2.57
        return {
            "adf_stat": adf_stat,
            "p_value": p_val,
            "is_stationary_5pct": adf_stat <= crit5,
            "is_stationary_10pct": adf_stat <= crit10,
        }

    @staticmethod
    def _mackinnon_adf_pvalue(tau, n=100):
        if not math.isfinite(tau):
            return 1.0
        tau_grid = np.array([-6.0, -4.0, -3.43, -3.12, -2.86, -2.57, -2.10, -1.53, -0.90, -0.30, 0.50, 2.0])
        p_grid = np.array([0.0001, 0.0015, 0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 0.999])
        if tau <= tau_grid[0]:
            return 0.0001
        if tau >= tau_grid[-1]:
            return 0.999
        return float(np.interp(tau, tau_grid, p_grid))

    @staticmethod
    def _engle_granger_pvalue(tau):
        """
        Approximate p-values for the Engle-Granger residual ADF test (2 variables, constant).
        Anchored on MacKinnon (2010) asymptotic critical values: 1% -3.90, 2.5% -3.59,
        5% -3.34, 10% -3.04; remaining points interpolated from the response-surface shape.
        """
        if not math.isfinite(tau):
            return 1.0
        tau_grid = np.array([-6.5, -4.6, -3.90, -3.59, -3.34, -3.04, -2.58, -2.00, -1.38, -0.75, 0.10, 2.0])
        p_grid = np.array([0.0001, 0.0015, 0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 0.999])
        if tau <= tau_grid[0]:
            return 0.0001
        if tau >= tau_grid[-1]:
            return 0.999
        return float(np.interp(tau, tau_grid, p_grid))

    @staticmethod
    def calculate_hurst_exponent(series, max_lag=20):
        ts = np.asarray(series, dtype=np.float64)
        ts = ts[np.isfinite(ts)]
        n = len(ts)
        if n < 30:
            return 0.5

        upper_lag = min(int(max_lag), n // 3)
        if upper_lag < 4:
            return 0.5

        lags = range(2, upper_lag + 1)
        tau = []
        valid_lags = []
        for lag in lags:
            diff = ts[lag:] - ts[:-lag]
            std_val = float(np.std(diff))
            if std_val > 1e-12:
                tau.append(std_val)
                valid_lags.append(lag)

        if len(valid_lags) < 3:
            return 0.5

        poly = np.polyfit(np.log(valid_lags), np.log(tau), 1)
        hurst = float(poly[0])
        return max(0.01, min(0.99, hurst))

    @staticmethod
    def regularize_hedge_ratio(raw_beta):
        """
        Bayesian shrinkage of raw Kalman/OLS beta toward 1.0 (equal dollar neutrality)
        bounded within [0.75, 1.30] so that a pair trade never takes a massive unhedged
        directional sector bet while still adapting to relative volatility differences.
        """
        if not math.isfinite(raw_beta) or raw_beta <= 0:
            return 1.0
        shrunk = 0.65 * 1.0 + 0.35 * float(raw_beta)
        return float(max(0.75, min(1.30, shrunk)))

    @staticmethod
    def analyze_pair(prices_a, prices_b, kalman_delta=1e-4, adf_lags=1):
        pa = np.asarray(prices_a, dtype=np.float64)
        pb = np.asarray(prices_b, dtype=np.float64)
        if len(pa) != len(pb) or len(pa) < 30:
            raise ValueError("prices_a and prices_b must have equal length >= 30")
        if np.any(pa <= 0) or np.any(pb <= 0):
            raise ValueError("All prices must be strictly positive")

        log_a = np.log(pa)
        log_b = np.log(pb)

        # 1. Fit OLS cointegration regression on formation window
        X_ols = np.column_stack([np.ones(len(log_b)), log_b])
        ols_params, _, _, _ = np.linalg.lstsq(X_ols, log_a, rcond=None)
        alpha_ols, beta_ols = float(ols_params[0]), float(ols_params[1])

        # 2. Adaptive Kalman Filter pass
        kf = KalmanPairFilter(delta=kalman_delta)
        kf_res = kf.batch_filter(log_a, log_b)
        raw_kf_beta = float(kf_res["betas"][-1])
        kalman_z = float(kf_res["kalman_zs"][-1])
        prev_kalman_z = float(kf_res["kalman_zs"][-2]) if len(kf_res["kalman_zs"]) >= 2 else kalman_z

        # Regularize execution beta so spread measurement & share holdings are strictly aligned
        exec_beta = CointegrationAnalyzer.regularize_hedge_ratio(0.5 * beta_ols + 0.5 * raw_kf_beta)
        full_spread = log_a - exec_beta * log_b

        # Use 60-day rolling OU equilibrium window (~1 quarter) and measure secular regime drift
        ou_window = min(60, len(log_a))
        exec_alpha = float(np.mean(full_spread[-ou_window:]))
        recent_spread = full_spread[-ou_window:] - exec_alpha

        half_n = len(full_spread) // 2
        full_std = max(1e-8, float(np.std(full_spread, ddof=1)))
        if half_n >= 15:
            secular_drift_z = abs(float(np.mean(full_spread[half_n:])) - float(np.mean(full_spread[:half_n]))) / full_std
        else:
            secular_drift_z = 0.0

        # 3. Stationarity (ADF) & Hurst Exponent on the exact tradeable spread.
        # Primary: one Engle-Granger residual test on the full lookback spread (no
        # min-of-two-tests, which inflated significance). Legacy value kept for comparison only.
        adf_eg = CointegrationAnalyzer.adf_test(full_spread, max_lags=adf_lags, method="eg")
        adf_full = CointegrationAnalyzer.adf_test(full_spread, max_lags=adf_lags)
        adf_recent = CointegrationAnalyzer.adf_test(recent_spread, max_lags=adf_lags)
        legacy_p_value = min(adf_full["p_value"], adf_recent["p_value"])
        best_p_value = adf_eg["p_value"]
        best_adf_stat = adf_eg["adf_stat"]

        hurst = CointegrationAnalyzer.calculate_hurst_exponent(full_spread, max_lag=min(20, len(full_spread) // 3))

        # 4. Ornstein-Uhlenbeck calibration on the exact tradeable spread
        ou_full = OrnsteinUhlenbeckModel.fit(full_spread)
        ou_recent = OrnsteinUhlenbeckModel.fit(recent_spread)

        ou_z = ou_recent["z_score"]
        prev_ou_z = ou_recent["prev_z_score"]
        half_life = ou_recent["half_life"] if math.isfinite(ou_recent["half_life"]) else ou_full["half_life"]

        composite_z = ou_z
        prev_composite_z = prev_ou_z
        z_velocity_1d = abs(composite_z - prev_composite_z)

        ret_a = np.diff(log_a)
        ret_b = np.diff(log_b)
        if len(ret_a) > 2 and np.std(ret_a) > 1e-12 and np.std(ret_b) > 1e-12:
            return_corr = float(np.corrcoef(ret_a, ret_b)[0, 1])
        else:
            return_corr = 0.0

        # Idiosyncratic News / Earnings Shock Detector (Engelberg, Gao & Jagannathan 2009):
        # Measure largest single-day relative spread jump over the last 5 trading days
        spread_diffs = np.abs(np.diff(full_spread[-6:])) if len(full_spread) >= 6 else np.abs(np.diff(full_spread))
        max_5d_jump = float(np.max(spread_diffs)) if len(spread_diffs) > 0 else 0.0

        return {
            "alpha_ols": alpha_ols,
            "beta_ols": beta_ols,
            "alpha_kalman": exec_alpha,
            "beta_kalman": exec_beta,
            "raw_beta_kalman": raw_kf_beta,
            "adf_stat": best_adf_stat,
            "adf_pvalue": best_p_value,
            "adf_pvalue_legacy": legacy_p_value,
            "secular_drift_z": secular_drift_z,
            "hurst": hurst,
            "half_life": half_life,
            "ou_mu": ou_recent["mu"],
            "ou_sigma_eq": ou_recent["sigma_eq"],
            "ou_z": ou_z,
            "prev_ou_z": prev_ou_z,
            "kalman_z": kalman_z,
            "composite_z": composite_z,
            "prev_composite_z": prev_composite_z,
            "z_velocity_1d": z_velocity_1d,
            "max_5d_jump": max_5d_jump,
            "return_corr": return_corr,
            "spread_last": float(recent_spread[-1]),
            "is_mean_reverting": bool(ou_full["is_mean_reverting"] or ou_recent["is_mean_reverting"]),
        }

    @staticmethod
    def compute_locked_spread_z(price_a, price_b, entry_alpha, entry_beta, entry_mu, entry_sigma):
        """
        Computes the exact Z-score of an open trade against its locked entry cointegrating vector
        (entry_alpha, entry_beta, entry_mu, entry_sigma).
        Because entry_beta is the exact ratio of dollar holdings (D_B / D_A = entry_beta),
        any move of locked_spread from negative Z to 0 (or positive Z to 0) is strictly proportional
        to the dollar PnL of the pair position!
        """
        if price_a <= 0 or price_b <= 0 or entry_sigma <= 1e-10:
            return 0.0
        locked_spread = math.log(float(price_a)) - float(entry_beta) * math.log(float(price_b)) - float(entry_alpha)
        return float((locked_spread - float(entry_mu)) / float(entry_sigma))
