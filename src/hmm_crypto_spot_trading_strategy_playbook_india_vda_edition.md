# Multi-Timeframe Gaussian HMM Spot Trading Playbook (India VDA Edition)

This reference document consolidates the quantitative findings, Indian Virtual Digital Asset (VDA) tax mathematics, risk benchmarks, and architectural lessons learned while building and validating `SolHmmBellCurveStrategy` (`v18` through `v25.0`) on Bybit Spot via Freqtrade. Use this playbook as a repeatable blueprint when designing, calibrating, and deploying new spot bots for `BTC/USDT`, `ETH/USDT`, `XRP/USDT`, or other liquid crypto pairs.

---

## 1. Core Strategy Architecture

The production strategy (`v25.0`, built on the canonical `v22` entry baseline) separates market intelligence, regime confirmation, and trade execution across three distinct timeframes:

1. **Macro Gate (`1d` Timeframe - Gaussian HMM + Structural Slope):**
   - Prevents buying falling knives during multi-month bear collapses.
   - Requires the daily HMM not to be in the Bear state (`hmm_state_1d != 0`), low Bear probability (`prob_bear_1d < 0.25`), positive normalized trend (`trend_atr_1d >= 0.10`), bullish moving average alignment (`sma_20_1d > sma_50_1d`), and a non-collapsing 50-day support slope (`sma_50_rising_1d == 1`).
2. **Swing Regime Engine (`4h` Timeframe - Gaussian HMM Bell Curve):**
   - Confirms high-conviction Bull state (`hmm_state_4h == 2`, `prob_bull_4h >= 0.72`).
   - Uses Z-scores against the Bull state's Gaussian distribution (`z_trend_bull_4h` between $-1.00$ and $+0.40$; `z_impulse_bull_4h >= -0.60`) to enter healthy pullbacks/early waves rather than chasing overextended blow-off tops.
3. **Fast Execution Engine (`15m` Timeframe - Price Action & Support):**
   - Triggers entries on clean bounces off `ema_20` inside an aligned intraday uptrend (`ema_20 > ema_50 > ema_200`, `close > open`, `rsi_14` between $48$ and $64$).
   - **Why `15m` and never `1m` or `5m`:** On `1m`/`5m` charts, typical candle swings ($0.15\%$ to $0.45\%$) are smaller than Indian tax and fee friction, guaranteeing negative expectancy. Meanwhile, `15m` captures crisp entries while keeping trade duration in the 1-to-5-day swing window.
4. **Causal Forward Filtering & Strict OOS Separation:**
   - Never use `model.predict()` (Viterbi decoding) in backtesting because it peeks into future candles. Always run a forward-only $\alpha$-recursion filter on stationary, scale-invariant features (`trend_atr`, `impulse_atr`, `vol_expansion`, `vol_momentum`).
   - Store two models inside each `.joblib` bundle: `oos_model` (trained strictly *before* the blind out-of-sample test window) for backtesting (`USE_OOS_MODEL_FOR_BACKTEST = True`), and `model` (trained on full historical data) automatically activated during Dry-Run and Live trading.

---

## 2. Indian VDA Tax, Fee, GST, and TDS Mechanics (Bybit Spot)

Automated spot trading in India faces **two distinct legal friction layers** that invalidate most standard global crypto strategies.

### 2.1 Instant Per-Side Deductions on Bybit Spot (`USDT` / Crypto Pairs)

Because both `USDT` and coins like `SOL` or `BTC` are classified as VDAs, **both** the buy leg (`USDT` to coin) and the sell leg (coin to `USDT`) are taxable VDA transfers under Section 194S (carried forward as Section 393(1) of the Income Tax Act, 2025).

| Cost / Withholding Component | Per-Side Rate | Round-Trip (Approx.) | Accounting Nature |
| :--- | :---: | :---: | :--- |
| **Bybit Spot Trading Fee** | $0.100\%$ | $0.200\%$ | Permanent exchange expense |
| **GST (18% on Trading Fee)** | $0.018\%$ | $0.036\%$ | Permanent tax expense |
| **Subtotal: Permanent Fee Drag** | **$0.118\%$** | **$0.236\%$** | **Use `--fee 0.00118` in Freqtrade** |
| **TDS (1% on Gross Target Asset)** | $1.000\%$ | $2.000\%$ | Refundable/adjustable advance tax credit (cash-flow lockup until ITR) |
| **Total Instant Wallet Deduction** | **$1.118\%$** | **$2.236\%$** | Deducted immediately from received asset on every fill |

#### Critical Backtesting Warning Regarding `--fee`
- **Always set `"fee": 0.00118` in `config.json` and backtests.**
- **Do not pass `--fee 0.01118` as your primary config setting.** Freqtrade evaluates both `minimal_roi` and `stoploss` *net of fees*. Setting `fee = 0.01118` falsely treats refundable TDS as a permanent sunk fee and silently shifts your stoploss tighter by $\approx 2.0\%$ (causing premature stopouts on a $-5.3\%$ price drop when your stop is set to $-7.5\%$). Model TDS separately as a working-capital cash-flow lockup, and model Section 115BBH post-tax PnL using the Profit Factor formula below.

#### Live Execution Warning (CCXT Balance Drift from Instant TDS)
In live Bybit Spot trading, if Bybit deducts the $1\%$ TDS from the received base asset separately from the standard CCXT `fee` object, Freqtrade's SQLite database can record slightly more coins than your actual wallet holds, causing automated sell orders to fail with *insufficient balance*.
- **Mandatory Live Mitigation:** Before scaling live capital, execute one minimum-size live test trade ($35\text{--}40\text{ USDT}$ minimum so a $30\%$ partial exit exceeds Bybit's $\approx 5\text{ USDT}$ spot order floor) to verify whether Freqtrade reconciles the net post-TDS balance. If it does not, hold an idle buffer of $\approx 1.5\%$ of your stake size in the base coin (`SOL`, `BTC`, etc.) in your spot wallet.

---

## 3. Minimum Profit Factor & Post-Tax Mathematics

Under **Section 115BBH**, crypto gains in India are taxed at **$30\%$ + $4\%$ Health & Education Cess = $31.2\%$ flat** on **gross winning trades ($G$)** with **zero set-off allowed for losing trades ($L$)** and no deduction for trading fees.

### 3.1 Break-Even Profit Factor Derivation

Let $G$ be the sum of all winning trades (in USDT) and $L$ be the absolute sum of all losing trades (in USDT). Pre-tax net profit is $G - L$, and tax owed is $0.312 \cdot G$. Therefore, net post-tax profit is:

$$\text{Net}_{\text{post-tax}} = (G - L) - 0.312 \cdot G = 0.688 \cdot G - L$$

For a strategy to be strictly profitable after Indian tax:

$$0.688 \cdot G - L > 0 \implies \text{Profit Factor} = \frac{G}{L} > \frac{1}{0.688} \approx \mathbf{1.4535}$$

**Hard Mathematical Rule:** Any spot strategy operating in India with a **Profit Factor below $1.46$ is mathematically guaranteed to lose money after tax**, even if the Freqtrade backtest report shows a positive pre-tax return.

### 3.2 Relationship Between Win Rate ($W$) and Payoff Ratio ($R$)

Profit Factor is governed by win rate $W$ and average win-to-loss ratio $R = \frac{\text{Avg Win}}{\text{Avg Loss}}$:

$$\text{PF} = \frac{W \cdot R}{1 - W} > 1.46$$

| Win Rate ($W$) | Minimum $R$ to Break Even ($\text{PF} = 1.46$) | Recommended $R$ for Safe Margin ($\text{PF} = 1.80$) |
| :---: | :---: | :---: |
| $40\%$ | $2.19$ | $2.70$ |
| $50\%$ | $1.46$ | $1.80$ |
| $60\%$ | $0.97$ | $1.20$ |
| $65\%$ | $0.79$ | $0.97$ |

### 3.3 The Split-Tranche Tax Trap (Crucial for Partial Exits)
Under Section 115BBH, if you sell Tranche 1 ($40\%$) at $+7\%$ profit and the remaining $60\%$ later hits a $-7.5\%$ stoploss, you owe $31.2\%$ tax on Tranche 1 **and** absorb the full loss on Tranches 2 and 3 without offset.
- **Mandatory Guardrail:** Never peel off a partial profit unless `custom_stoploss()` simultaneously locks the remaining position floor to at least **$+1.5\%$ above entry** (breakeven + fees). Once Tranche 1 triggers, the remaining stake must be incapable of generating a non-offsettable loss.

---

## 4. Quantitative Benchmark: Strategy Evolution (`v18` to `v25.0`)

All tests below were run on `SOL/USDT` (`15m` execution, `4h`/`1d` HMM, $1,000\text{ USDT}$ starting balance, `max_open_trades = 1`) across three distinct market cycles:
- **2026 Blind OOS (`Jan 12 - Nov 25, 2026`):** $-50.04\%$ market crash (including an Oct-Nov $-42\%$ dump).
- **2023-2024 Bull Cycle (`Oct 1, 2023 - Apr 1, 2024`):** $+843.01\%$ parabolic bull market.
- **2022 Bear Collapse (`Jan 1 - Dec 31, 2022`):** $-94.23\%$ historic crash.

### 4.1 Multi-Version Performance Matrix (Pre-Tax & Post-31.2% Indian Tax)

| Version & Design Summary | 2026 OOS (`-50%` mkt) | 2023-24 Bull (`+843%` mkt) | 2022 Bear (`-94%` mkt) | 3-Era Pre-Tax | 3-Era PF | **3-Era Post-Tax Net** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v18`** (`-8%` stop, 1-2d ROI, no trail) | $-0.78\%$* (PF $0.95$) | $+38.06\%$ (PF $1.48$) | $-12.83\%$ (PF $0.56$) | $+244.55$ | $1.20$ | **$-219.20\text{ USDT}$** |
| **`v20`** (`-4.5%` stop, early $+3.5\%$ lock) | $-5.34\%$* (PF $0.67$) | $-9.95\%$ (PF $0.81$) | $+2.08\%$ (PF $1.10$) | $-132.07$ | $0.85$ | **$-366.85\text{ USDT}$** |
| **`v22` Baseline** (`-7.5%` stop, 1-2d ROI, $+4.8\%$ shelf) | $+3.88\%$ (PF $1.32$, $6.10\%$ DD) | $+22.90\%$ (PF $1.36$, $14.92\%$ DD) | $-3.73\%$ (PF $0.81$, $14.23\%$ DD) | $+230.56$ | $1.24$ | **$-141.38\text{ USDT}$** |
| **`v24.0`** (`minimal_roi: 100`, flat shelves, `0.118%` fee) | $+0.50\%$ (PF $1.07$, $6.41\%$ DD) | $+32.46\%$ (PF $1.85$, $17.27\%$ DD) | $-8.33\%$ (PF $0.55$, $15.29\%$ DD) | $+246.27$ | $1.39$ | **$-28.63\text{ USDT}$** |
| **`v24.1`** (Smooth $4\%$ trail + $1,100$ Vault, `0.118%` fee) | **$+7.06\%$ (PF $1.96$, $6.41\%$ DD)** | $+21.55\%$ (PF $1.37$, $13.50\%$ DD) | $-5.33\%$ (PF $0.72$, $12.92\%$ DD) | $+232.80$ | $1.28$ | **$-101.37\text{ USDT}$** |
| **`v25.0` Winner** (40/30/30 Split Exits + $1,100$ Vault) | **$+6.00\%$ (PF $1.83$, $6.41\%$ DD)** | **$+53.28\%$ (PF $2.64$, $11.20\%$ DD)** | $-5.69\%$ (PF $0.70$, $13.90\%$ DD) | **$+535.80$** | **$1.92$** | **$+185.94\text{ USDT}$** |

*\*Note: `v18` and `v20` were tested on the `Jan 12 - Oct 4, 2026` slice (`-13.95%` market); `v22` through `v25.0` were tested on the full `Jan 12 - Nov 25, 2026` slice (`-50.04%` market) where the macro filter took $0$ trades during the Oct-Nov $-42\%$ crash.*

### 4.2 Detailed Breakdown of Winner (`v25.0`)

| Metric | 2026 Blind OOS (`-50.04%`) | 2023-24 Bull (`+843.01%`) | 2022 Bear (`-94.23%`) | Combined 3-Era |
| :--- | :---: | :---: | :---: | :---: |
| **Total Trades** | $6$ ($3\text{W} / 3\text{L}$) | $22$ ($14\text{W} / 8\text{L}$) | $6$ ($3\text{W} / 3\text{L}$) | **$34$ ($20\text{W} / 14\text{L}$)** |
| **Win Rate** | $50.0\%$ | $63.6\%$ | $50.0\%$ | **$58.8\%$** |
| **Pre-Tax Net PnL** | $+59.97\text{ USDT}$ ($+6.00\%$) | $+532.75\text{ USDT}$ ($+53.28\%$) | $-56.92\text{ USDT}$ ($-5.69\%$) | **$+535.80\text{ USDT}$** |
| **Gross Wins ($G$)** | $132.62\text{ USDT}$ | $856.96\text{ USDT}$ | $131.78\text{ USDT}$ | **$1,121.35\text{ USDT}$** |
| **Gross Losses ($L$)** | $72.65\text{ USDT}$ | $324.21\text{ USDT}$ | $188.70\text{ USDT}$ | **$585.55\text{ USDT}$** |
| **Profit Factor** | **$1.83$** | **$2.64$** | $0.70$ | **$1.92$** |
| **Est. 31.2% Tax** | $-41.38\text{ USDT}$ | $-267.37\text{ USDT}$ | $-41.11\text{ USDT}$ | **$-349.86\text{ USDT}$** |
| **Post-Tax Net PnL** | **$+18.60\text{ USDT}$** | **$+265.38\text{ USDT}$** | $-98.04\text{ USDT}$ | **$+185.94\text{ USDT}$** |
| **Closed Max Drawdown** | $6.41\%$ ($72.65\text{ USDT}$) | $11.20\%$ ($173.99\text{ USDT}$) | $13.90\%$ ($152.30\text{ USDT}$) | **$< 14\%$ All Eras** |
| **Daily Wallet Sharpe** | $0.62$ | $2.56$ | $-0.40$ | Positive |
| **Daily Wallet Calmar** | $3.22$ | $38.64$ | $-1.93$ | Strong |

---

## 5. Key Engineering Lessons Learned (Do Not Repeat These Mistakes)

1. **Disable Time-Decay `minimal_roi` (`{"0": 100}`):** Forcing exits at $+2.5\%$ to $+4.0\%$ after 24-48 hours (`v18`, `v22`) traps Profit Factor around $1.32\text{--}1.36$, which cannot beat India's $31.2\%$ tax wall. Let HMM regime invalidation and tiered trailing stops control exits.
2. **Never Lock Breakeven Too Early:** Triggering a breakeven stop at $+3.5\%$ (`v20`) choked out 18 bull-market winners at $+2.03\%$ after just 5.5 hours, turning a $+38\%$ bull run into $-9.95\%$. Wait until the first impulse completes ($\ge +6.0\%$ for SOL) before ratcheting.
3. **Avoid Tight Fixed Percentage Stops on High-Beta Assets:** Lowering SOL's hard stop from $-7.5\%$ to $-4.5\%$ (`v20`), $-5.5\%$ (`v21`), or $-5.8\%$ (`v22.1`) caused bull-market pullbacks to wick out before bouncing. Pair a wide catastrophe stop with a **structural support exit** (`close < sma_20_4h * 0.985` AND `close < ema_200 * 0.990` AND `rsi_14 < 36`) so genuine failures cut around $-2.5\%$ to $-3.8\%$ while normal bull wicks survive.
4. **Why 3-Tier Split-Risk Partial Exits (`40% / 30% / 30%`) Beat Single-Exit Trails:**
   - A uniform tight trail (`v24.1`) wins in choppy markets (`2026 PF 1.96`) but closes bull trades early, freeing `max_open_trades = 1` to re-enter near wave tops and take extra $-7.5\%$ stopouts.
   - A uniform wide trail (`v24.0`) wins in bull markets (`2023-24 PF 1.85`) but gives back $+7\%$ to $+11\%$ rallies in chop years (`2026 PF 1.07`).
   - **Splitting exits solves both:** Level 1 ($40\%$) harvests chop peaks and locks the remaining $60\%$ at $+1.5\%$; Level 2 ($30\%$) harvests mid-wave swings; Level 3 ($30\%$) stays open on a wide $6.5\%\text{--}10\%+$ trail, riding macro trends **and** occupying the single trade slot to block late mid-wave re-entries.
5. **Never Hardcode Near-100% Fixed `stake_amount` in `config.json`:** Setting `"stake_amount": 990` on a $1,000\text{ USDT}$ wallet locked out the entire 2023-2024 bull run after Trade #1 lost ($955.55 < 990$). Instead, keep `"stake_amount": "unlimited"` with `"tradable_balance_ratio": 0.95` and enforce a **Profit Vault** inside `custom_stake_amount()` capped at `BASE_CAPITAL * 1.10`. This scales down gracefully during drawdowns (zero lockouts) while banking realized profits above $+10\%$ into safe cash so top-of-cycle losses cannot wipe out prior gains.
6. **File & Encoding Hygiene:** Always save `.py` strategies as **UTF-8 with pure ASCII characters** (avoid Windows CP1252 em dashes `0x97`, which crash Freqtrade's resolver). Archive old strategy versions with a `.bak` extension instead of `.py` so Freqtrade never resolves the wrong class.

---

## 6. Acceptance Criteria for Any New Trading Pair

Before deploying a bot on `BTC/USDT`, `ETH/USDT`, or any other pair for Indian spot trading, require it to clear these quantitative gates across **all three market regimes** at `--fee 0.00118` and `--cache none`:

| Evaluation Gate | Minimum Pass Standard | Target Ideal |
| :--- | :---: | :---: |
| **Combined 3-Era Profit Factor** | $> 1.55$ | $\ge 1.80$ |
| **Bull Cycle Profit Factor** | $> 1.75$ | $\ge 2.20$ |
| **Blind Out-of-Sample Profit Factor** | $> 1.46$ (post-tax positive) | $\ge 1.70$ |
| **Closed Max Drawdown (All Regimes)** | $< 18\%$ | $< 14\%$ |
| **Wallet Max Drawdown (All Regimes)** | $< 22\%$ | $< 16\%$ |
| **Bear Crash Capital Preservation** | Loss $< 10\%$ during a $> 70\%$ market crash | Loss $< 6\%$ |
| **Zero-Trade Crash Gate** | Stays in cash during steep 1D downtrends | $0$ falling-knife trades |
| **Annual Trade Frequency** | $6\text{--}40$ trades/year (low TDS cash lockup) | $10\text{--}25$ trades/year |
| **Min Stake for 40/30/30 Splits** | $0.30 \times \text{Stake} \ge \text{Exchange Min Order}$ | $\ge 50\text{ USDT}$ live test |

---

## 7. Blueprint: Adapting This System to `BTC/USDT` or Any New Pair

Do **not** copy `SOL/USDT`'s `.joblib` models or percentage stops directly onto `BTC/USDT`. Follow this 5-step onboarding workflow for every new pair:

### Step 1: Download Multi-Cycle Historical Data
Download `15m`, `4h`, and `1d` spot candles from Bybit spanning at least one bear collapse (`2022`), one bull cycle (`2023-2024`), and a blind out-of-sample window (`2026`):
```bash
docker compose run --rm --entrypoint freqtrade freqtrade_ui download-data \
  --exchange bybit --pairs BTC/USDT \
  --timeframes 15m 4h 1d --timerange 20211001- \
  --config /freqtrade/user_data/config_hmm_btc.json
```

### Step 2: Train Dedicated Pair-Specific HMM Bundles
Train separate `hmm_bundle_BTC_USDT_1d.joblib` and `hmm_bundle_BTC_USDT_4h.joblib` files using the same four stationary features (`trend_atr`, `impulse_atr`, `vol_expansion`, `vol_momentum`).
- Sort the 3 Gaussian states strictly by mean `trend_atr` so State `0` = Bear, State `1` = Chop, State `2` = Bull.
- Save both `oos_model` (fit strictly up to the day before your OOS test start date) and `model` (fit on all available history) along with `bell_curve_stats[2]` means and standard deviations.

### Step 3: Recalibrate Percentage Levels to Asset Volatility
Because `SOL/USDT` is roughly $1.7\times$ to $2.0\times$ more volatile than `BTC/USDT`, percentage triggers must scale down proportionally for lower-volatility assets (while HMM Z-scores and ATR-normalized features remain mostly scale-invariant):

| Parameter | `SOL/USDT` (`v25.0` Proven) | `ETH/USDT` (Starting Band) | `BTC/USDT` (Starting Band) |
| :--- | :---: | :---: | :---: |
| **Catastrophe `stoploss`** | $-7.5\%$ | $-5.5\%$ to $-6.5\%$ | $-4.5\%$ to $-5.5\%$ |
| **Level 1 ($40\%$) Direct / Trail** | $+7.0\%$ / $2.2\%$ off $\ge +6.0\%$ | $+5.5\%$ / $1.8\%$ off $\ge +4.8\%$ | $+4.5\%$ / $1.5\%$ off $\ge +3.8\%$ |
| **Post-Level-1 Floor** | $+1.5\%$ | $+1.2\%$ | $+1.0\%$ |
| **Level 2 ($30\%$) Direct / Trail** | $+14.0\%$ / $3.5\%$ off $\ge +9.0\%$ | $+11.0\%$ / $2.8\%$ off $\ge +7.5\%$ | $+9.0\%$ / $2.2\%$ off $\ge +6.0\%$ |
| **Post-Level-2 Floor** | $+2.5\%$ | $+2.0\%$ | $+1.8\%$ |
| **Level 3 ($30\%$) Wide Trail Start** | $+12.0\%$ ($6.5\%$ cushion) | $+10.0\%$ ($5.0\%$ cushion) | $+8.0\%$ ($4.0\%$ cushion) |
| **Structural Support Buffers** | `sma_20_4h * 0.985`, `ema_200 * 0.990` | `0.988`, `0.992` | `0.990`, `0.994` |

### Step 4: Run the 3-Regime Validation Protocol
Backtest the new pair across `2022`, `2023-2024`, and blind `2026` using `--fee 0.00118 --cache none`. Verify that all gates in Section 6 pass—especially checking that **Combined PF $> 1.55$** and **Blind OOS Post-Tax PnL $> 0$**. Avoid tuning more than 2-3 iterations to prevent overfitting.

### Step 5: Isolate Config, Port, and Database Per Bot
Each currency pair bot should run as its own dedicated service in `docker-compose.yml`:
- Dedicated config file (`config_hmm_btc.json`) with `"fee": 0.00118`, `"stake_amount": "unlimited"`, `"tradable_balance_ratio": 0.95`, `"dry_run": true`, empty `api_key`/`secret` during dry-run, and unique `bot_name`.
- Dedicated SQLite database (`--db-url sqlite:////freqtrade/user_data/trades_btc.sqlite`) and log file.
- Unique host port mapped to container port `8085` (e.g., `8089:8085` for SOL, `8090:8085` for BTC).
- Pin Docker base image (`freqtradeorg/freqtrade:2026.9`) and Python package versions (`hmmlearn`, `joblib`) in `Dockerfile.custom` so model unpickling never breaks on container rebuilds.
- Always run **2 to 4 weeks of Dry-Run** before committing live capital.

---

## 8. Next Phase Checklist (Cloud Deployment & Alerts)
- [ ] Confirm Oracle Cloud VM specs (OS, CPU architecture ARM64 vs. x86_64, RAM, Docker/Compose version).
- [ ] Transfer minimal required runtime files (`.joblib` bundles, `v25.0` strategy, `config_hmm_sol.json`, `Dockerfile.custom`, `docker-compose.yml`).
- [ ] Configure Telegram bot (`token` + `chat_id`) for real-time entry, partial exit (`40/30/30`), stoploss, and status alerts.
- [ ] Verify live candle warmup (`startup_candle_count = 220` across `15m`, `4h`, `1d`) and periodic model retraining cadence.