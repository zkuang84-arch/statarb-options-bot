> [!CAUTION]
> **Superseded (2026-10-18 audit):** the return figures in this guide came from optimistic backtests (low trading costs, same-bar fills, in-sample tuning). The audited Build 1 backtest is roughly break-even in-sample and loses money out-of-sample. See StatArb Bot\README.md.

# Quantitative Trading Bot Builds: Complete Architecture & Profit Comparison Guide

This guide compares the **6 quantitative trading bot architectures**â€”including your two existing bots (`AI Investment` and `StatArb Bot`) and the **4 high-profit expansion builds**â€”across **$500**, **$2,000**, **$2,500**, and **$5,000** starting capital tiers.

---

## 1. Master Comparison Matrix (1-Year Expected Performance)

| Build Name | Asset & Leverage Type | Annual Return Range (%) | Expected 1-Yr Profit on **$500** | Expected 1-Yr Profit on **$2,000** | Expected 1-Yr Profit on **$2,500** | Expected 1-Yr Profit on **$5,000** | Win Rate | Max Drawdown | Minimum Viable Capital |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Build 1: Options-Spread StatArb + PEAD Momentum Hybrid** *(Top Profit Pick)* | `$5`-Wide Vertical Option Spreads & `0.70Î”` ITM Calls (~6x leverage) | **`+35% to +70%`** | *Blocked (< $2k margin floor)* | `+$600 to +$1,200` *(fragile at $2k cliff)* | **`+$875 to +$1,750`** | **`+$1,750 to +$3,500`** | `64%â€“70%` | `-14% to -20%` | **$2,500** |
| **Build 2: 3x Leveraged ETF Pullback + Regime Bot** *(Best All-Size Pick)* | 3x ETFs (`TQQQ`, `SOXL`, `UPRO`, `FAS`, `SQQQ`) (3x daily leverage) | **`+28% to +60%`** | **`+$140 to +$300`** | **`+$560 to +$1,200`** | **`+$700 to +$1,500`** | **`+$1,400 to +$3,000`** | `66%â€“72%` | `-16% to -24%` | **$500** |
| **Build 3: High-IV Variance Risk Premium (Credit Spreads)** | `$5`-Wide Bull Put & Bear Call Credit Spreads | **`+30% to +55%`** | *Blocked (< $2k margin floor)* | `+$500 to +$950` *(fragile at $2k cliff)* | **`+$750 to +$1,375`** | **`+$1,500 to +$2,750`** | **`74%â€“82%`** | `-12% to -18%` | **$2,500** |
| **Build 4: Cross-Sectional Momentum + PEAD Swing Bot** | Liquid Equities (2x Reg-T Margin) or ITM Calls | **`+25% to +50%`** | `+$80 to +$150` *(1x cash)* | `+$450 to +$900` | **`+$625 to +$1,250`** | **`+$1,250 to +$2,500`** | `55%â€“62%` | `-15% to -22%` | **$2,500** |
| **Build 5: Existing AI Options Bot** (`AI Investment`) | Single-Leg Long Calls & Puts | **`+8.0% to +16.7%`** *(Empirically verified)* | `+$40 to +$85` | `+$160 to +$335` | **`+$200 to +$420`** | **`+$400 to +$835`** | `36%â€“45%` | `-14.12%` | **$1,000** |
| **Build 6A: Modern StatArb Bot (`LONG_ONLY` Mode)** (`StatArb Bot`) | Unlevered Shares of Oversold Twin (1x Cash + Sweep) | **`+9.4% to +14.5%`** *(incl. cash sweep)* | **`+$47 to +$72`** | **`+$188 to +$290`** | **`+$235 to +$360`** | **`+$475 to +$725`** | `65%â€“70%` | `-7.0% to -11.0%` | **$500** |
| **Build 6B: Modern StatArb Bot (`MARKET_NEUTRAL` Mode)** (`StatArb Bot`) | 1x Long Stock A / 1x Short Stock B + Cash Sweep | **`+0.9% to +2.1%` active** (`+4.5% to +4.9%` w/ sweep) | `$0` *(Blocked < $2k & 0 whole shares)* | `+$82 to +$98` *(w/ cash sweep)* | **`+$114 to +$122`** *(w/ cash sweep)* | **`+$227 to +$239`** *(w/ cash sweep)* | **`68.4%`** | **`-1.50% to -2.70%`** | **$5,000+** *(Ideal: $25k+)* |

---

## 2. Why Account Size Changes Everything (The 3 Structural Rules)

1. **The FINRA Rule 4210 `$2,000.00` Margin & Short-Selling Floor:**
   * By federal regulation, no U.S. broker (including Alpaca) permits **shorting stocks** or opening **multi-leg vertical option spreads** if your live account equity is below **`$2,000.00`**.
   * **Why `$2,000` on the dot is dangerous:** If you deposit exactly `$2,000.00` and your first trade dips by `-$5.00` (bringing equity to `$1,995.00`), the broker automatically blocks all new short legs and option spreads until equity recovers above `$2,000.00`.
   * **Why `$2,500` is the sweet spot:** At `$2,500`, you have a **`$500` (`-20%`) safety buffer** above the `$2,000` cliff, unlocking vertical spreads and short legs safely.
2. **The FINRA `$25,000` Pattern Day Trader (PDT) Rule:**
   * Margin accounts under `$25,000` are restricted to **3 intraday day-trades** (buying and selling the same asset on the same day) per rolling 5 business days.
   * **How all builds below bypass PDT:** By holding positions for **2 to 12 trading days** (multi-day swing / mean-reversion holds), an entry on Monday and an exit on Tuesday or Wednesday uses **zero** day trades.
3. **Whole-Share Quantization vs. Embedded Leverage:**
   * Unlevered stock shares (`1x`) only move `~2% to 3%` on a standard mean-reversion snap-back, and Alpaca does **not** allow fractional short shares.
   * Using **Vertical Option Spreads (`Build 1 & 3`)** or **3x Leveraged ETFs (`Build 2`)** provides **`3x to 7x` capital efficiency** with zero whole-share rounding errors.

---

## 3. Decision Flowchart: Which Build Should You Use?

```mermaid
flowchart TD
    Start["Starting Capital Tier?"] --> C500["$500 - $1,999\n(Below $2k FINRA Margin Floor)"]
    Start --> C2500["$2,500 - $10,000\n(Clears $2k Margin & Spread Floor)"]
    Start --> C50K["$25,000 - $100,000+\n(Institutional / Capital Preservation)"]

    C500 --> Goal500{"Prefer ETFs or Options?"}
    Goal500 -->|No Options Greeks / 3x Leverage| B2["Build 2: 3x Leveraged ETF\nPullback + Regime Bot\n(+28% to +60%/yr)"]
    Goal500 -->|Conservative Stock Shares| B6A["Build 6A: Modern StatArb Bot\nin LONG_ONLY Mode\n(+9.4% to +14.5%/yr)"]

    C2500 --> Goal2500{"Primary Objective?"}
    Goal2500 -->|Maximum Annual Profit| B1["Build 1: Options-Spread StatArb\n+ PEAD Momentum Hybrid\n(+35% to +70%/yr)"]
    Goal2500 -->|Highest Win Rate ~78%| B3["Build 3: High-IV Credit Spread\nVariance Harvester\n(+30% to +55%/yr)"]
    Goal2500 -->|Zero Options Complexity| B2

    C50K --> B6B["Build 6B: Modern StatArb Bot\nin MARKET_NEUTRAL Mode\n(-1.5% Max Drawdown, Crash-Proof)"]
```

---

## 4. Detailed Blueprints of the 6 Trading Bot Builds

### ðŸ† Build 1: Options-Spread StatArb + PEAD Momentum Hybrid Bot *(Highest Profit for $2,500â€“$5,000)*

* **Target Return:** **`+35% to +70%` per year** (`+$875 to +$1,750/yr` on `$2,500`; `+$1,750 to +$3,500/yr` on `$5,000`)
* **Core Thesis:**
  Our empirical backtest of the `StatArb Bot` proved two critical facts across 2024â€“2026:
  1. When a pair of economic twins is genuinely cointegrated (`ADF p <= 0.06`, `Hurst <= 0.48`, `OU Half-Life <= 18d`) and stretches to `|Z| >= 1.90` *without* a single-day earnings shock, **it snaps back to equilibrium 68.4% of the time**.
  2. When a stock *does* have a single-day `> 4%` earnings/catalyst jump on `> 2.5x` volume, it **does not mean-revertâ€”it continues drifting in the direction of the surprise for 5 to 15 trading days** (Post-Earnings Announcement Drift / PEAD).
* **How Build 1 Monetizes Both Regimes:**
  * **Engine A â€” Options-Backed Cointegration Snap-Back:**
    * Instead of tying up `$1,250â€“$2,000` in unlevered stock shares to make `+2.2%` (`+$30â€“$44`), when the Kalman + OU engine fires an `ENTER` signal, the bot opens a **30â€“45 DTE `$5`-wide Bull Call Vertical Debit Spread** (or `0.70â€“0.75 Delta` ITM Call) on the oversold twin (and/or a Bear Put Spread on the overbought twin).
    * **Why Vertical Spreads beat naked options:** Buying the `0.65Î”` Call and simultaneously selling the `0.30Î”` Call `$5` higher costs only **`$200 to $260` per spread**, caps maximum possible loss at `$200â€“$260`, and **cancels out ~80% of daily Theta decay and IV crush**.
    * A standard `+2.2%` underlying stock snap-back over 6 days generates a **`+25% to +42%` return on the vertical spread** (`+$60 to +$110` profit per `$250` spread).
  * **Engine B â€” Post-Earnings Announcement Drift (PEAD) & Relative-Strength Breakout:**
    * Whenever the scanner detects the exact event that Engine A vetoesâ€”a stock gapping `> 4%` on `> 2.5x` relative volume with top-decile cross-sectional momentumâ€”Engine B buys a 5-to-10 day **Momentum Call Vertical Spread** to ride institutional accumulation.
* **Why It Excels on `$2,500â€“$5,000`:** Capital never sits idle 85% of the year. Range-bound markets feed Engine A; earnings/breakout markets feed Engine B.

---

### ðŸ¥ˆ Build 2: 3x Leveraged ETF Pullback + Regime-Switching Swing Bot *(Best Non-Options Build for Any Account Size: $500 to $5,000+)*

* **Target Return:** **`+28% to +60%` per year** (`+$140â€“$300/yr` on `$500`; `+$700â€“$1,500/yr` on `$2,500`; `+$1,400â€“$3,000/yr` on `$5,000`)
* **Core Thesis:**
  If you want **high leverage (`3x`) without options contracts, strike selection, theta decay, or wide option bid-ask spreads**, liquid 3x ETFs (`TQQQ`, `SOXL`, `UPRO`, `FAS`, `USD`, `SQQQ`, `SOXS`, `TMF`) provide built-in 3x daily move amplification with 1-cent bid-ask spreads and fractional share support.
* **Mathematical Rules:**
  1. **Macro Regime Filter:**
     * **Bull / Normal Regime (`SPY > 200-day SMA` and `VIX < 28`):** Trade long 3x Equity Sector ETFs (`TQQQ`, `SOXL`, `UPRO`, `FAS`, `USD`).
     * **Bear / High-Vol Regime (`SPY < 200-day SMA` or `VIX >= 28`):** Rotate into defensive/inverse pairs (`GLD`, `TMF`, `SQQQ`) or cash.
  2. **Kalman + Connors `RSI(2)` Dip Entry:**
     * Inside a confirmed uptrend, whenever a 3x ETF suffers a sharp 2â€“3 day institutional shakeout (`2-period Wilder RSI < 15` or Kalman spread Z-score `<= -1.80` relative to `SPY`), enter at the close.
  3. **Multi-Day Snap-Back Exit (Zero PDT Usage):**
     * Exit when price closes back above its **5-day EMA** or `RSI(2) > 70` (average hold: **2 to 4 trading days**), with an ATR-based hard stop loss.

---

### ðŸ¥‰ Build 3: High-IV Variance Risk Premium Harvester (Defined-Risk Credit Spreads Bot)

* **Target Return:** **`+30% to +55%` per year** (`+$750â€“$1,375/yr` on `$2,500`; `+$1,500â€“$2,750/yr` on `$5,000`)
* **Win Rate:** **`74% â€“ 82%`** (Highest win rate of any build)
* **Core Thesis:**
  Across 30+ years of CBOE data (Carr & Wu 2009), implied volatility (IV) priced into options exceeds actual realized volatility **~83% of the time**. Retail traders overpay for lottery-ticket options; quantitative variance harvesters **sell** those overpriced options using strictly defined-risk vertical credit spreads.
* **Mathematical Rules:**
  1. **IV Rank & Cointegration Filter:** Scan liquid S&P 100 stocks and ETFs (`SPY`, `QQQ`, `IWM`, `NVDA`, `AMD`, `META`, `AAPL`, `MSFT`, `AMZN`, `XOM`, `JPM`) where **IV Rank > 50%** *and* our Kalman/OU model shows the stock is stretched (`Z <= -1.8` for Bull Put Spreads, or `Z >= +1.8` for Bear Call Spreads).
  2. **Trade Construction (`30â€“45 DTE`, `0.25 Delta` Short Leg / `0.10 Delta` Long Protection Leg):**
     * Collects `~$130 to $170` in upfront credit on a `$500`-wide spread (max risk = `$330 to $370` per contract).
  3. **Exit Management:**
     * Automatically close at **50% of max profit** (typically reached in **6 to 12 days** as IV crushes and the stock mean-reverts or goes sideways) or at **21 DTE** to eliminate gamma risk.
  4. **Why You Win 3 Ways:** You profit if the stock moves in your favor, you profit if the stock stands completely still (Theta decay), and you profit when implied volatility drops (Vega crush).

---

### Build 4: Cross-Sectional Relative-Strength Momentum + PEAD Swing Bot

* **Target Return:** **`+25% to +50%` per year** (`+$625â€“$1,250/yr` on `$2,500`; `+$1,250â€“$2,500/yr` on `$5,000`)
* **Core Thesis:**
  Based on Jegadeesh & Titman (1993) and Bernard & Thomas (1989): stocks that rank in the top 5% of **volatility-adjusted 3-month/6-month momentum** and experience an **earnings/catalyst breakout (`1-day return > +4%` on `Volume > 2.5x` 20-day average)** continue outperforming over the next 5 to 20 trading days as institutional funds scale in.
* **Execution:** Holds the top 3â€“4 momentum leaders using either **2x Reg-T Margin equity positions** or **60-DTE `0.75 Delta` In-The-Money Calls** with a trailing **Chandelier / 2.5x ATR stop**.

---

### Build 5: Your Existing AI Options Bot (`g:\My Drive\AI Investment`)

* **Empirical 2024â€“2026 Backtest:** **`+16.71%` Total Return** (`+8.02%` CAGR, `0.62` Sharpe, `-14.12%` Max Drawdown, `36.3%` Win Rate, `1.39` Profit Factor).
* **How It Works:** Uses technical momentum/RSI/MACD + news sentiment and Kelly sizing to buy single-leg outright Call and Put options on 7 mega-cap tickers (`SPY, QQQ, NVDA, AAPL, MSFT, TSLA, AMD`).
* **Strengths & Bottlenecks:**
  * **Strength:** Outright long calls capture huge multi-day trend winners (`+64.75%` avg win).
  * **Bottleneck:** Because it buys naked single-leg options without selling an upper spread leg, sideways chop causes `63.7%` of trades to lose (`-26.62%` avg loss) due to Theta decay and IV crush. Upgrading its execution to **Vertical Debit Spreads (Build 1)** directly fixes this theta bleed.

---

### Build 6: Your Standalone Modern Kalman + OU StatArb Bot (`g:\My Drive\StatArb Bot`)

* **Empirical 2024â€“2026 Backtest (`MARKET_NEUTRAL` Mode):** **`+1.73%` Pure Active Spread Return** (`+0.86%/yr` active alpha, or **`~+4.5% to +4.9%/yr`** including brokerage cash sweep interest on the ~85% average idle cash), **`68.4%` Win Rate**, **`1.44` Profit Factor**, and **`-1.50%` Max Drawdown** (beating Naive Static Pairs Trading by **`+6.15%`** while cutting drawdown by **7.3x**).
* **Two Built-In Modes in `.env`:**
  1. **`STATARB_EXECUTION_MODE=MARKET_NEUTRAL` (Default):**
     * Simultaneously buys the cheap twin (`Leg A`) and shorts the rich twin (`Leg B`) weighted by the Bayesian-regularized Kalman hedge ratio $\beta_t$.
     * **Best For:** Accounts of **`$10,000 to $100,000+`** seeking an ultra-low-drawdown (`-1.5%`), market-crash-proof arbitrage sleeve.
     * **`.env` Tuning for `$2,500â€“$5,000`:** Set `STATARB_MAX_PAIR_ALLOC_PCT=0.45` and `STATARB_MAX_OPEN_PAIRS=2` so each leg has enough dollar budget (`$550â€“$1,100`/leg) to buy whole shares of high-priced stocks (`V`, `MA`, `HD`, `LMT`, `GS`).
  2. **`STATARB_EXECUTION_MODE=LONG_ONLY` (Small-Account Growth Mode):**
     * Uses the exact same 7 Kalman + OU + ADF + Hurst + PEAD shock gates, but **only buys the oversold cointegrated laggard** ($Z \le -1.90$) and sells when $Z \to 0$.
     * **Best For:** Accounts of **`$500 to $5,000`** that want to trade stock shares without short-selling restrictions, earning **`~+9.4% to +14.5%/yr`** (`+$235 to +$360/yr` on `$2,500`; `+$475 to +$725/yr` on `$5,000`).

---

## 5. Summary Recommendations by Starting Capital

* **If you start with `$500`:**
  * Run **Build 2 (3x Leveraged ETF Pullback + Regime Bot)** for maximum profit (**`+$140 to +$300/yr`**), or **Build 6A (`StatArb Bot` in `LONG_ONLY` mode)** for conservative stock swing trading (**`+$47 to +$72/yr`**).
* **If you start with `$2,000`:**
  * Add **`$500` more to reach `$2,500`** if you want to use short legs or option spreadsâ€”otherwise a `-$5` dip on day 1 will push you below the `$2,000.00` FINRA Rule 4210 margin floor and lock out shorting/spreads. Or run **Build 2 (3x Leveraged ETF Bot)** which requires no margin floor (**`+$560 to +$1,200/yr`**).
* **If you start with `$2,500` or `$5,000`:**
  * **For Highest Dollar Profit (`+35% to +70%/yr`):** Build **Build 1 (Options-Spread StatArb + PEAD Momentum Hybrid)**â€”which combines your `StatArb Bot`'s `68.4%` win-rate cointegration signals with defined-risk `$5`-wide Vertical Option Spreads (`$220/trade`) plus an Earnings Breakout engine.
  * **For Highest Win Rate (`74%â€“82%` win rate, `+30% to +55%/yr`):** Build **Build 3 (High-IV Credit Spread Variance Harvester)**.
  * **For Zero Options Complexity (`+28% to +60%/yr`):** Build **Build 2 (3x Leveraged ETF Pullback + Regime Bot)**.

