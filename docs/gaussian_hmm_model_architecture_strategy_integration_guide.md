# Multi-Timeframe Gaussian HMM Model Architecture & Strategy Guide

**Context & Purpose:** This specification documents the exact statistical model, stationary feature pipeline, training parameters, causal inference algorithm, and empirical accuracy metrics used in **`SolHmmBellCurveStrategy` (`v25.0`)**. Provide this document to any LLM or developer when building, retraining, or adapting regime-aware trading strategies on Freqtrade.

---

## 1. Model Overview & Software Stack

* **Model Family:** 3-State Unsupervised **Gaussian Hidden Markov Model (`GaussianHMM`)** with full covariance matrices (`covariance_type="full"`).
* **Core Python Libraries:**
  * `hmmlearn.hmm.GaussianHMM` (Expectation-Maximization / Baum-Welch parameter estimation)
  * `scipy.stats.multivariate_normal` (causal forward-only $\alpha$-recursion emission probabilities)
  * `joblib` (model bundle serialization)
  * `numpy` & `pandas` (rolling stationary feature engineering)
* **Architecture Philosophy (Hierarchical Regime Separation):**
  * Rather than feeding raw OHLCV prices or non-stationary moving averages into an ML classifier, we fit **two independent HMM bundles** per asset:
    1. **Macro Gate (`1d` timeframe — `hmm_bundle_<PAIR>_1d.joblib`):** Filters out structural multi-month bear collapses.
    2. **Swing Engine (`4h` timeframe — `hmm_bundle_<PAIR>_4h.joblib`):** Identifies institutional bull waves and measures statistical extension via Gaussian Z-scores ("Bell Curve" positioning).
  * Trade execution (`15m` timeframe) is kept purely rule-based (EMA alignment + RSI pullback bounce) so the HMM never overfits to high-frequency microstructure noise.

---

## 2. Stationary Feature Engineering Pipeline

All four input features are **strictly stationary and price-scale invariant** (normalized by ATR or rolling baselines). This ensures a model trained when `SOL` traded at `$20` remains mathematically valid when `SOL` trades at `$250`.

### 2.1 Feature Formulas (`_compute_hmm_features_and_states`)

Given OHLCV series $(O_t, H_t, L_t, C_t, V_t)$:

1. **True Range ($\text{TR}_t$) & Average True Range ($\text{ATR}_t$):**
   $$\text{TR}_t = \max\left(H_t - L_t,\; |H_t - C_{t-1}|,\; |L_t - C_{t-1}|\right), \qquad \text{ATR}_t = \frac{1}{L_{\text{atr}}} \sum_{i=0}^{L_{\text{atr}}-1} \text{TR}_{t-i}$$

2. **Normalized Trend (`trend_atr`):** Measures price distance from the simple moving average ($\text{SMA}_{L_{\text{sma}}}$) in units of volatility:
   $$\text{trend\_atr}_t = \frac{C_t - \text{SMA}_{L_{\text{sma}}}(C_t)}{\text{ATR}_t + 10^{-8}}$$

3. **Normalized Impulse (`impulse_atr`):** Measures directional momentum over $L_{\text{imp}}$ bars in units of volatility:
   $$\text{impulse\_atr}_t = \frac{C_t - C_{t - L_{\text{imp}}}}{\text{ATR}_t + 10^{-8}}$$

4. **Log Volatility Expansion (`vol_expansion`):** Measures regime volatility expansion or contraction relative to a lagged baseline (shifted by 1 bar to avoid lookahead):
   $$\text{NATR}_t = \frac{\text{ATR}_t}{C_t + 10^{-8}}, \qquad \text{vol\_expansion}_t = \ln\left(\frac{\text{NATR}_t + 10^{-8}}{\frac{1}{L_{\text{vol}}} \sum_{i=1}^{L_{\text{vol}}} \text{NATR}_{t-i} + 10^{-8}}\right)$$

5. **Log Volume Momentum (`vol_momentum`):** Measures participation surges comparing fast EMA volume against a lagged slow SMA volume baseline:
   $$\text{vol\_momentum}_t = \ln\left(\frac{\text{EMA}_{L_{\text{vfast}}}(V_t) + 10^{-8}}{\frac{1}{L_{\text{vslow}}} \sum_{i=1}^{L_{\text{vslow}}} V_{t-i} + 10^{-8}}\right)$$

### 2.2 Feature Window Parameters (`bundle["config"]`)

| Parameter Key | Role in Formula | Typical `4h` Swing Value | Typical `1d` Macro Value |
| :--- | :--- | :---: | :---: |
| `atr_len` ($L_{\text{atr}}$) | Volatility denominator window | `14` | `14` |
| `sma_len` ($L_{\text{sma}}$) | Trend equilibrium baseline | `20` | `20` |
| `impulse_len` ($L_{\text{imp}}$) | Momentum lookback bars | `6` (24 hours) | `5` (5 days) |
| `vol_base_len` ($L_{\text{vol}}$) | Lagged NATR baseline window | `30` (5 days) | `20` (20 days) |
| `v_fast_len` ($L_{\text{vfast}}$) | Fast volume EMA span | `5` | `5` |
| `v_slow_len` ($L_{\text{vslow}}$) | Lagged slow volume SMA window | `20` | `20` |

---

## 3. HMM Training Configuration & `.joblib` Bundle Schema

### 3.1 Training Hyperparameters & State Sorting

* **`n_components = 3`:** Three hidden market states.
* **`covariance_type = "full"`:** Captures cross-feature correlations (e.g., positive `trend_atr` paired with positive `vol_momentum` during genuine breakouts vs. low-volume drift).
* **`n_iter = 200` to `500`, `tol = 1e-4`, fixed `random_state = 42`:** Deterministic EM convergence.
* **Canonical State Ordering (Critical):** Because unsupervised HMMs assign arbitrary state indices (`0, 1, 2`), post-training states **must** be sorted in ascending order of each state's mean `trend_atr` ($\mu_{\text{trend\_atr}}$) and transition matrices (`transmat_`), start probabilities (`startprob_`), means (`means_`), and covariances (`covars_`) re-indexed accordingly:
  * **State `0` (`Bear`):** Lowest $\mu_{\text{trend\_atr}}$ (negative trend, high volatility expansion).
  * **State `1` (`Chop / Transition`):** Near-zero $\mu_{\text{trend\_atr}}$ (range-bound / low impulse).
  * **State `2` (`Bull`):** Highest $\mu_{\text{trend\_atr}}$ (sustained positive trend and impulse).

### 3.2 Dual-Model Anti-Lookahead Bundle Structure

Each serialized `.joblib` dictionary contains:

```python
{
    "config": {
        "atr_len": 14,
        "sma_len": 20,
        "impulse_len": 6,
        "vol_base_len": 30,
        "v_fast_len": 5,
        "v_slow_len": 20,
    },
    "feature_cols": ["trend_atr", "impulse_atr", "vol_expansion", "vol_momentum"],
    "model": trained_full_history_hmm,       # Used in Dry-Run and Live trading
    "oos_model": trained_pre_oos_hmm,        # Used in Backtesting (USE_OOS_MODEL_FOR_BACKTEST = True)
    "bell_curve_stats": {
        0: {"mean": {...}, "std": {...}},
        1: {"mean": {...}, "std": {...}},
        2: {                                 # Bull state Gaussian distribution stats
            "mean": {"trend_atr": ..., "impulse_atr": ...},
            "std":  {"trend_atr": ..., "impulse_atr": ...},
        },
    },
}
```

* **Why `oos_model` vs. `model`:** When `USE_OOS_MODEL_FOR_BACKTEST = True`, Freqtrade automatically selects `oos_model` (fit strictly on historical data *prior* to the out-of-sample test start date) during backtesting so there is zero data leakage, while live/dry-run bots automatically load `model` (fit on the full training dataset).

---

## 4. Causal Forward Inference & "Bell Curve" Z-Scores

### 4.1 Why Standard `model.predict()` Is Forbidden

Calling `hmmlearn`'s built-in `model.predict(X)` or `model.predict_proba(X)` runs the **Viterbi / Forward-Backward smoother**, which uses future observations $X_{t+1 \dots T}$ to infer the state at time $t$. That introduces severe lookahead bias in backtests.

### 4.2 Causal Forward-Only $\alpha$-Recursion

Instead, at every bar $t$, we compute state probabilities using **only past and current observations** $X_{0 \dots t}$:

1. **Multivariate Gaussian Emission Density:**
   $$b_k(X_t) = \mathcal{N}\!\left(X_t \;\middle|\; \mu_k, \Sigma_k\right) + 10^{-300}, \qquad k \in \{0, 1, 2\}$$

2. **Recursive Forward Filter Update:**
   $$\alpha_0 = \frac{\pi \odot b(X_0)}{\sum_k \pi_k b_k(X_0)}, \qquad \alpha_t = \frac{(\alpha_{t-1} A) \odot b(X_t)}{\sum_k [(\alpha_{t-1} A) \odot b(X_t)]_k}$$
   where $\pi$ is `startprob_` and $A$ is `transmat_`.

3. **Posterior Outputs & Bull Bell Curve Z-Scores:**
   * `prob_bear` $= \alpha_{t,0}$, `prob_chop` $= \alpha_{t,1}$, `prob_bull` $= \alpha_{t,2}$, `hmm_state` $= \arg\max_k \alpha_{t,k}$.
   * **Gaussian Bell Curve Positioning (`z_trend_bull`, `z_impulse_bull`):** Measures how far current price extension sits relative to the historical Bull regime mean ($\mu_{\text{Bull}}$) and standard deviation ($\sigma_{\text{Bull}}$):
     $$z_{\text{trend}, t} = \frac{\text{trend\_atr}_t - \mu_{\text{Bull, trend}}}{\sigma_{\text{Bull, trend}} + 10^{-8}}, \qquad z_{\text{impulse}, t} = \frac{\text{impulse\_atr}_t - \mu_{\text{Bull, impulse}}}{\sigma_{\text{Bull, impulse}} + 10^{-8}}$$

---

## 5. Model Accuracy & Empirical Regime-Classification Performance

Because financial market regimes have no ground-truth labels, model accuracy is measured by **out-of-sample regime separation**, **crash avoidance**, **directional win rate**, and **post-tax expectancy** (accounting for Bybit Spot's $0.118\%$ fee + GST per side and India's $31.2\%$ Section 115BBH flat tax on gross wins with zero loss offset, which requires $\text{Profit Factor} > 1.46$ to break even).

### 5.1 Out-of-Sample & Multi-Era Validation (`SolHmmBellCurveStrategy v25.0`)

| Market Regime & Window | Underlying `SOL` Move | Trades Taken | Regime Win Rate | Profit Factor | Pre-Tax Net PnL | Post-31.2% Tax Net PnL | Max Closed Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2026 Blind OOS** (`Jan 12 – Nov 25, 2026`) | **$-50.04\%$** (Crash + Chop) | `6` (`3W / 3L`) | `50.0%` | **`1.83`** | `+59.97 USDT` (`+6.00%`) | **`+18.60 USDT`** | **`6.41%`** |
| **2023–2024 Bull Cycle** (`Oct 1, 2023 – Apr 1, 2024`) | **$+843.01\%$** (Parabolic Bull) | `22` (`14W / 8L`) | **`63.6%`** | **`2.64`** | `+532.75 USDT` (`+53.28%`) | **`+265.38 USDT`** | **`11.20%`** |
| **2022 Bear Collapse** (`Jan 1 – Dec 31, 2022`) | **$-94.23\%$** (Historic Crash) | `6` (`3W / 3L`) | `50.0%` | `0.70` | `-56.92 USDT` (`-5.69%`) | `-98.04 USDT` | **`13.90%`** |
| **3-Era Combined Total** | Full Cycle Stress Test | **`34`** (`20W / 14L`) | **`58.8%`** | **`1.92`** | **`+535.80 USDT`** | **`+185.94 USDT`** | **`< 14%` All Eras** |

### 5.2 Key Behavioral Strengths Proven in Testing

1. **Zero-Trade Crash Protection:** During the October–November 2026 $-42\%$ market drop and the steepest legs of the 2022 $-94.23\%$ bear market, the `1d` macro gate (`hmm_state_1d != 0`, `prob_bear_1d < 0.25`, `sma_50_rising_1d == 1`) kept the bot **100% in USDT cash**, taking zero falling-knife trades.
2. **High-Sharpe Bull Capture:** In the 2023–2024 uptrend, the `4h` Bull filter + Bell Curve Z-score band achieved a **Daily Wallet Sharpe of `2.56`**, **Sortino of `3.21`**, and **Calmar of `38.64`**.
3. **Low Trade Turnover:** Averaging `6–22` trades per period (`~1.5–3.5` days average hold duration), avoiding fee erosion and minimizing Indian 1% VDA TDS working-capital lockup.

---

## 6. How to Use This Model When Building New Strategies

When prompting an LLM to write a new strategy or adapt this model to another pair (`BTC/USDT`, `ETH/USDT`, etc.), enforce these **6 integration rules**:

### Rule 1: Warmup Candles (`startup_candle_count`)
* Always set `startup_candle_count >= 220` in the strategy.
* On `1d` charts, 220 bars ensures `sma_50` and the recursive HMM $\alpha$-filter fully stabilize before generating live signals.

### Rule 2: Entry Gating Pattern ("Buy the Dip Inside a Confirmed Bull Wave")
Use the HMM outputs as a **three-layer funnel**:
1. **Macro Gate (`1d`):** `hmm_state_1d != 0`, `prob_bear_1d < 0.25`, `trend_atr_1d >= 0.10`, `sma_20_1d > sma_50_1d`, `sma_50_rising_1d == 1`.
2. **Swing Gate (`4h`):** `hmm_state_4h == 2`, `prob_bull_4h >= 0.72`.
3. **Bell Curve Sweet Spot (`4h` Z-scores):** Enter when `-1.00 <= z_trend_bull_4h <= 0.40` and `z_impulse_bull_4h >= -0.60`. *Never enter when `z_trend_bull_4h > 1.5`—that signals an exhausted blow-off top.*
4. **Execution Trigger (`15m`):** Require `ema_20 > ema_50 > ema_200`, a pullback touching `ema_20`, a bullish confirmation candle (`close > open`), and neutral-bullish momentum (`48 <= rsi_14 <= 64`).

### Rule 3: Exit & Profit-Harvesting Pattern
* **Disable time-decay ROI (`minimal_roi = {"0": 100}`):** Let regime deterioration and tiered trailing stops govern exits.
* **Climax Profit Harvest:** When `z_trend_bull_4h > 2.20` (statistically overextended $> 2.2\sigma$ above Bull mean) and `15m` momentum rolls over (`rsi_14 < 45` and `close < ema_50`), exit immediately to lock peak cycle gains.
* **HMM Regime Breakdown Exit:** Exit remaining stake if `4h` Bull probability collapses (`hmm_state_4h != 2` and `prob_bull_4h < 0.35` and `close < ema_200`) or `4h` flips decisively Bear (`hmm_state_4h == 0` and `prob_bear_4h > 0.55`).
* **3-Tier Split-Risk Exits (`40% / 30% / 30%`):** Peel `40%` at Level 1 and simultaneously ratchet `custom_stoploss()` to `+1.5%` above entry so remaining tranches cannot create a non-offsettable loss under Indian Section 115BBH tax rules.

### Rule 4: Scale Percentage Thresholds to Asset Volatility
While `trend_atr`, `impulse_atr`, and `z_trend_bull` are volatility-normalized and transfer well across coins, **fixed percentage stop/target thresholds must scale with asset beta**:
* **High-Beta (`SOL/USDT`):** `-7.5%` stoploss; Level 1 at `+7.0%`; Level 2 at `+14.0%`.
* **Medium-Beta (`ETH/USDT`):** `-6.0%` stoploss; Level 1 at `+5.5%`; Level 2 at `+11.0%`.
* **Lower-Beta (`BTC/USDT`):** `-5.0%` stoploss; Level 1 at `+4.5%`; Level 2 at `+9.0%`.

### Rule 5: Retraining Cadence
* In live/dry-run operation, **do not retrain daily or weekly**—the stationary ATR/volume normalization keeps the `.joblib` parameters stable across changing price levels.
* Retrain `.joblib` bundles offline every **3 to 6 months** (or after a major structural market-cycle shift) and validate on blind OOS data before deploying.

### Rule 6: Copy-Paste Prompt Context for Other LLMs
When starting a session with another LLM to build a new pair or strategy variant, paste this summary block:

> *"I am building a Freqtrade spot strategy (v3 interface, 15m execution timeframe) for Bybit Spot in India (`--fee 0.00118` for 0.1% fee + 18% GST; Section 115BBH 31.2% flat tax on gross wins with zero loss offset, requiring Profit Factor > 1.46). I use pre-trained 3-state `GaussianHMM` bundles (`hmmlearn`, `covariance_type='full'`) for `1d` and `4h` informative timeframes with 4 stationary features (`trend_atr`, `impulse_atr`, `vol_expansion`, `vol_momentum`), sorted by `trend_atr` so State 0=Bear, 1=Chop, 2=Bull. Inference MUST use causal forward-only alpha recursion via `scipy.stats.multivariate_normal` (never `model.predict()`), computing `prob_bear`, `prob_chop`, `prob_bull`, and Bull Gaussian Z-scores (`z_trend_bull`, `z_impulse_bull`). Use `minimal_roi = {'0': 100}`, `position_adjustment_enable = True` with `max_entry_position_adjustment = 0` for 40/30/30 split-risk partial exits, and lock `custom_stoploss` to +1.5% once Level 1 triggers."*