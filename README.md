# Options-Spread StatArb + PEAD Hybrid Bot (audited 2026-10-18)

> [!WARNING]
> **Current verdict: do not trade real money with this strategy.** After the audit fixes, the honest backtest
> shows roughly break-even in-sample and **large losses out-of-sample** (2021-07 → 2024-06), even before costs.
> SPY buy-and-hold beat it in both windows. Use paper / dry-run mode only.

## What it does
* **Engine A** – cointegrated pairs (Kalman + OU + Engle-Granger ADF + Hurst). A "Z hook" back toward the mean
  is converted into a single-name 35-DTE vertical debit spread on one twin.
* **Engine B** – price/volume breakouts (`PEAD_BREAKOUT`, a proxy – **no earnings data is used**) and momentum
  pullback hooks, traded as 35-DTE bull call spreads when universe breadth ≥ 0.48.
* All rules, sizing, costs and exits live in **`strategy_rules.py`** and are shared by the live bot and the backtester.

## Files
```text
strategy_rules.py        Single source of truth: entries, twin selection, sizing, cost model, exits (frozen values)
main.py                  Live / paper / dry-run runner (decisions after close, multi-leg limit orders at next open)
options_broker.py        Alpaca option chain + quotes + mleg orders; model-priced dry-run fallback
position_store.py        Local SQLite ledger: positions, pending orders, cooldowns
hybrid_backtester.py     Honest backtester: next-open fills, volume, realistic costs, SPY benchmark, OOS mode
cointegration_models.py  Kalman filter, OU fit, ADF (Dickey-Fuller and Engle-Granger p-values), Hurst
pead_momentum_engine.py  Engine B setups
options_spread_pricer.py Black-Scholes spread pricing (used for dry-run and backtests only)
data_fetcher.py          Adjusted daily OHLCV (completed bars only for live decisions; long history for backtests)
pair_universe.py         18 pairs / 35 tickers
logger.py                Logging + evaluation DB (stored in %LOCALAPPDATA%\StatArbBot, not on Google Drive)
test_stat_arb.py         17 tests incl. live-vs-backtest parity
```

## Honest backtest results (frozen rules, next-day-open fills, 4% slippage + $0.15 fee per side)
| Window | Account | Bot return | Max DD | SPY buy & hold |
|---|---|---|---|---|
| In-sample 2024-06 → 2026-10 | $2,500 | **+0.7%** | −39.0% | +43.8% |
| In-sample 2024-06 → 2026-10 | $5,000 | **+7.6%** | −44.0% | +43.8% |
| Out-of-sample 2021-07 → 2024-06 | $2,500 | **−22.5%** (hit $2,000 floor) | −28.7% | +31.8% |
| Out-of-sample 2021-07 → 2024-06 | $5,000 | **−60.2%** | −60.7% | +31.8% |

Out-of-sample at **zero** trading cost: −32.9% ($5,000). Option prices are modelled (no historical quotes).
Reproduce with `python hybrid_backtester.py --full-report` (also prints the audit-fix waterfall and cost sensitivity).

## Usage
```powershell
pip install -r requirements.txt
python test_stat_arb.py -v                                   # 17 tests
python hybrid_backtester.py --full-report                    # in-sample, waterfall, costs, out-of-sample
python main.py --scan-once                                   # preview decisions on completed bars (no orders)
python main.py --run --dry-run --paper-equity 2500           # simulated trading ledger, no broker
python main.py --run                                         # Alpaca PAPER trading once keys are in .env
python main.py --status                                      # positions, equity, realized PnL
```
Copy `.env.example` to `.env` and add **paper** keys to use Alpaca. With keys, contracts and prices come from
Alpaca's real option chain and quotes, and both legs are sent as one multi-leg limit order.

## Known limitations
* Backtest option prices are Black-Scholes estimates (IV = 1.15 × realized vol), not historical quotes.
* Cheap spreads (e.g. $0.20 debit on low-priced stocks) usually cost more than 4% per side to trade.
* No earnings calendar: Engine B can buy right before an earnings release.
* The 18 pairs were chosen with hindsight.
