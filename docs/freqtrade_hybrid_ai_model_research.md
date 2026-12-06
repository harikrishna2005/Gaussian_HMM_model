# Freqtrade Crypto Trading --- AI/ML Model Research and Hybrid Architecture

## 1. Project context

This document captures the AI/ML model research and proposed
architecture discussed for a crypto-trading system implemented with
**Freqtrade**.

The goal is to explore models beyond **Markov models, Gaussian models,
and Hidden Markov Models (HMM)**, and to design a modular hybrid AI
system for crypto trading.

The strategy context includes an **OHLCV-based impulse-base-breakout
approach** inspired by Ravindra Rokde. The initial entry research is
intended to use price and volume data only. Additional market data can
be considered as a separate future experiment, not as a prerequisite.

The system should not rely on one model to do everything. Different
models can have separate responsibilities:

1.  Market regime detection.
2.  Entry probability estimation.
3.  Volatility forecasting.
4.  Exit and risk-management support.
5.  Trade execution through Freqtrade.

Model predictions are research inputs, not guarantees of profitable
trades.

------------------------------------------------------------------------

## 2. Model families beyond Markov, Gaussian and HMM

### A. Statistical and probabilistic models

  -----------------------------------------------------------------------
  Model                   Primary purpose         Potential crypto
                                                  application
  ----------------------- ----------------------- -----------------------
  Gaussian Mixture Model  Identify clusters in    Market-regime
  (GMM)                   data                    classification

  Bayesian Networks       Model conditional       Combine market
                          probabilities           conditions and evidence

  Bayesian Regression     Probabilistic           Estimate expected
                          prediction              returns with
                                                  uncertainty

  Kalman Filter           Estimate an underlying  Filter market noise and
                          state or trend          estimate trend

  Gaussian Process        Nonlinear probabilistic Estimate price/return
  Regression              prediction              movement and
                                                  uncertainty

  Change Point Detection  Detect structural       Identify possible
                          changes in a time       regime shifts or trend
                          series                  changes

  Autoregressive models   Time-series forecasting Short-term price or
  (AR/ARIMA)                                      return forecasting

  GARCH / EGARCH          Model and forecast      Support dynamic risk
                          volatility              limits and position
                                                  sizing
  -----------------------------------------------------------------------

### B. Traditional machine-learning models

  ---------------------------------------------------------------------------
  Model                   Primary purpose             Potential crypto
                                                      application
  ----------------------- --------------------------- -----------------------
  XGBoost                 Gradient-boosted decision   Entry/sell
                          trees                       classification and
                                                      trade filtering

  LightGBM                Fast gradient-boosted       Entry classification
                          decision trees              using OHLCV-derived
                                                      features

  CatBoost                Gradient boosting           Model nonlinear market
                                                      conditions

  Random Forest           Ensemble                    Trade filtering and
                          classification/regression   signal confirmation

  Support Vector Machine  Classification/regression   Bullish/bearish or
  (SVM)                                               trade-quality
                                                      classification

  Extra Trees             Tree-based ensemble         Signal confirmation and
                          learning                    classification

  Isolation Forest        Anomaly detection           Identify unusual market
                                                      behaviour

  K-Nearest Neighbours    Similarity-based prediction Compare current
  (KNN)                                               conditions with
                                                      historical patterns
  ---------------------------------------------------------------------------

### C. Deep-learning models

  -----------------------------------------------------------------------
  Model                   Primary purpose         Potential crypto
                                                  application
  ----------------------- ----------------------- -----------------------
  LSTM                    Sequential learning     Return or trend
                                                  forecasting

  GRU                     Sequential learning     Short-term sequence
                                                  prediction

  CNN-1D                  Extract patterns from   Candle/volume pattern
                          sequences               extraction

  TCN (Temporal           Temporal sequence       Momentum and
  Convolutional Network)  modelling               breakout-pattern
                                                  modelling

  Transformer             Learn relationships     Multi-step or
                          across sequences        multi-timeframe
                                                  forecasting

  Temporal Fusion         Multivariate            Combine price, volume
  Transformer (TFT)       time-series forecasting and volatility features

  N-BEATS                 Time-series forecasting Return forecasting

  N-HiTS                  Multi-horizon           Forecast across
                          time-series forecasting multiple horizons
  -----------------------------------------------------------------------

### D. Reinforcement-learning models

  -----------------------------------------------------------------------
  Model                   Primary purpose         Potential crypto
                                                  application
  ----------------------- ----------------------- -----------------------
  PPO (Proximal Policy    Policy optimisation     Learn buy/sell/hold
  Optimization)                                   decisions

  A2C (Advantage          Actor-critic            Trading action
  Actor-Critic)           reinforcement learning  selection

  SAC (Soft Actor-Critic) Continuous-action       Position sizing or
                          optimisation            continuous allocation

  DQN (Deep Q-Network)    Value-based             Discrete buy/sell/hold
                          reinforcement learning  decisions
  -----------------------------------------------------------------------

Reinforcement-learning systems learn a policy from rewards and
penalties. They do not simply estimate the probability that the next
candle will rise or fall. Their results are particularly sensitive to
reward design, training environment realism, transaction costs and
out-of-sample validation.

------------------------------------------------------------------------

## 3. Models to prioritise for Freqtrade

The following are practical candidates to investigate first.

### 3.1 LightGBM --- recommended starting point

-   Fast training and inference relative to many deep-learning
    approaches.
-   Suitable for features derived from OHLCV candles.
-   Can classify whether a historical setup led to a trade outcome
    meeting a defined target.
-   Useful as an entry-quality filter.
-   Can be compared against a simple baseline without changing the
    underlying strategy rules.

### 3.2 XGBoost --- strong comparison model

-   Captures nonlinear relationships in engineered features.
-   Useful for breakout, momentum and trade-quality classification.
-   Provides an independent comparison against LightGBM.
-   Should be evaluated using the same features, labels, data periods
    and validation methodology.

### 3.3 TCN --- sequence-model candidate

-   Learns patterns across sequences of candles.
-   May be useful for modelling the development of momentum and breakout
    structures.
-   More computationally demanding than a basic tree-based model.
-   Should be tested only after a sound baseline and feature/label
    pipeline exist.

### 3.4 Transformer --- advanced sequence-model candidate

-   Can learn relationships across longer sequences.
-   Can combine multiple timeframes or feature groups.
-   Usually requires more data, careful regularisation and more compute.
-   Complexity does not guarantee better trading performance.

### 3.5 PPO / SAC --- reinforcement-learning candidates

-   Can learn trading actions rather than only predicting prices.
-   May be explored for entry, exit or position-sizing policies.
-   Require a realistic trading simulator, reward design and strict
    validation.
-   Should not be the first implementation before a reliable
    supervised-learning baseline exists.

### 3.6 GARCH / EGARCH --- volatility modelling

-   Forecasts volatility rather than market direction.
-   Can inform volatility-aware risk limits, stop-loss distances or
    position sizing.
-   Should be evaluated against simpler realised-volatility baselines.
-   A volatility forecast is not itself a buy or sell signal.

------------------------------------------------------------------------

## 4. Suggested model comparison

This table describes plausible roles, not measured performance rankings.

  --------------------------------------------------------------------------------
  Model          Regime detection  Entry          Exit/risk support Complexity
                                   modelling                        
  -------------- ----------------- -------------- ----------------- --------------
  HMM            Strong candidate  Limited direct Limited direct    Medium
                                   role           role              

  GMM            Useful candidate  Limited direct Limited direct    Low
                                   role           role              

  LightGBM       Possible          Strong         Possible          Low--medium
                                   candidate                        

  XGBoost        Possible          Strong         Possible          Medium
                                   candidate                        

  TCN            Possible          Strong         Possible          High
                                   candidate                        

  Transformer    Possible          Strong         Possible          Very high
                                   candidate                        

  GARCH          Not its main role Not its main   Volatility/risk   Medium
                                   role           support           

  PPO            Can learn         Learns actions Learns actions    Very high
                 states/policies                                    
  --------------------------------------------------------------------------------

The best model depends on the data, target label, timeframe, market,
training period and validation design. No model should be selected
solely because it is more complex.

------------------------------------------------------------------------

## 5. Proposed hybrid AI architecture

The recommended research direction is a **hybrid multi-model
architecture**, where each model has a distinct responsibility.

### 5.1 High-level flow

``` text
                 OHLCV MARKET DATA
            Open / High / Low / Close / Volume
                          |
                          v
                DATA QUALITY + FEATURES
          Returns, candle structure, volume, volatility,
             breakout/base/impulse-derived features
                          |
                          v
             MODEL 1: MARKET REGIME DETECTION
                  HMM / GMM / Change Point
                          |
                 Market-state classification
                          |
                          v
               MODEL 2: ENTRY PREDICTION
                    LightGBM / XGBoost
                          |
               Entry-quality probability/score
                          |
                          v
              MODEL 3: VOLATILITY FORECAST
                     GARCH / EGARCH
                          |
                Volatility / risk estimate
                          |
                          v
              STRATEGY DECISION & RISK LAYER
          Strategy setup + regime filter + entry score
               + volatility-aware risk constraints
                          |
                          v
                 FREQTRADE EXECUTION
             Entry / Exit / Stop-loss / Position size
                          |
                          v
              TRADE LOGGING & EVALUATION
        Outcomes, costs, drawdown, expectancy, diagnostics
                          |
                          v
               WALK-FORWARD RETRAINING
```

### 5.2 Responsibilities of each component

**Input: OHLCV market data**

-   Open, high, low, close and volume.
-   Use consistent candle timestamps and exchange data.
-   Validate missing candles, duplicate rows, abnormal values and data
    gaps.
-   Avoid using information that would not have been available at the
    time of a decision.

**Feature engineering**

Possible features include:

-   Candle body and wick proportions.
-   Candle range and rolling range.
-   Returns over multiple lookback periods.
-   Rolling volatility and volume changes.
-   Relative volume.
-   Impulse strength and base structure features.
-   Breakout distance and price position relative to a base.
-   Trend and momentum measures, if allowed by the strategy's feature
    policy.

For the initial strategy research, keep the entry inputs restricted to
price and volume/OHLCV-derived information. If indicators are later
added, document them as derived features rather than new external data
sources.

**Model 1: market regime detection**

Candidate models:

-   HMM.
-   GMM.
-   Change Point Detection.

Potential output:

-   Bullish/trending state.
-   Bearish/trending state.
-   Sideways or range-bound state.
-   High-volatility state.
-   Low-volatility state.

Regime labels are model estimates, not certain descriptions of the
market. Regime transitions and uncertainty should be handled explicitly.

**Model 2: entry prediction**

Candidate models:

-   LightGBM.
-   XGBoost.

Potential output:

-   Probability or score that a defined setup will meet a specified
    outcome.
-   A trade-quality score used as a filter on the underlying
    impulse-base-breakout setup.

The model target must be defined precisely. For example, the label could
represent whether a trade reaches a specified net return before a stop
or time limit. Labels must account for fees and avoid future-data
leakage.

**Model 3: volatility prediction**

Candidate models:

-   GARCH.
-   EGARCH.

Potential output:

-   Forecast volatility or a volatility-risk category.
-   Input to risk constraints, stop-distance research or position
    sizing.

Volatility should not be confused with direction. High forecast
volatility can occur in either rising or falling markets.

**Decision and risk layer**

This layer combines:

1.  The strategy's valid impulse-base-breakout setup.
2.  The market-regime output.
3.  The entry model's score/probability.
4.  Volatility and risk constraints.
5.  Freqtrade's portfolio, stake, stop-loss and execution rules.

A model should not bypass hard risk controls. If data is missing, a
model is unavailable, or prediction confidence is inadequate, define a
safe fallback behaviour.

**Freqtrade execution**

Freqtrade remains responsible for order execution and strategy
lifecycle. The model layer should provide controlled signals or scores;
it should not create an untracked second execution system.

**Logging and evaluation**

Record at minimum:

-   Timestamp and pair.
-   Feature/model version.
-   Regime prediction and confidence, where available.
-   Entry score/probability.
-   Volatility estimate.
-   Entry and exit prices.
-   Gross and net P&L.
-   Fees, slippage and funding costs where applicable.
-   Stop/exit reason.
-   Maximum favourable and adverse excursion where available.

------------------------------------------------------------------------

## 6. Recommended implementation sequence

Do not combine every model immediately. Build and test in stages.

### Phase 1 --- establish a baseline

-   Implement the OHLCV impulse-base-breakout strategy without ML
    filtering.
-   Define entries, exits, stop-loss, position sizing and protections.
-   Backtest with realistic fees and slippage assumptions.
-   Record trade count, net return, drawdown, profit factor, expectancy
    and exposure.
-   Keep a fixed out-of-sample period for final evaluation.

### Phase 2 --- add market-regime detection

-   Test HMM, GMM and/or change-point detection.
-   Define regime features using only information available at decision
    time.
-   Compare strategy performance by regime.
-   Test whether a regime filter improves risk-adjusted results without
    eliminating too many good trades.

### Phase 3 --- add LightGBM entry classification

-   Define the prediction target and label horizon.
-   Build OHLCV-derived features.
-   Use chronological training and validation.
-   Train LightGBM to estimate setup quality.
-   Test different decision thresholds on validation data only.
-   Compare against the unfiltered baseline.

### Phase 4 --- compare XGBoost

-   Use the same dataset, features, labels and validation splits.
-   Compare predictive metrics and, more importantly, trading outcomes
    after costs.
-   Check whether the model adds value on unseen periods.

### Phase 5 --- add volatility modelling

-   Test GARCH/EGARCH against simple rolling-volatility baselines.
-   Evaluate volatility forecast quality.
-   Test volatility-aware risk controls separately.
-   Do not allow risk-model changes to obscure whether the entry model
    itself adds value.

### Phase 6 --- investigate TCN

-   Build sequence datasets only after the baseline data pipeline is
    stable.
-   Ensure each input sequence ends at the decision timestamp.
-   Compare TCN against LightGBM/XGBoost using identical chronological
    test periods.
-   Include computational cost and retraining complexity in the
    evaluation.

### Phase 7 --- consider reinforcement learning

-   Only after the supervised models and baseline strategy are properly
    validated.
-   Build a simulator that accounts for fees, slippage, funding, order
    constraints and position limits.
-   Define a reward that penalises excessive drawdown, turnover and
    risk---not just raw profit.
-   Evaluate the learned policy on unseen periods and under stressed
    assumptions.

------------------------------------------------------------------------

## 7. FreqAI and integration considerations

Freqtrade's FreqAI provides a framework for machine-learning workflows,
including model training and prediction integration. LightGBM and
XGBoost are practical model families to investigate in that ecosystem.
Other architectures such as TCN, Transformer or custom probabilistic
models may require custom model classes, additional dependencies or an
external inference component.

Before implementation:

-   Check the current Freqtrade/FreqAI documentation for the installed
    release.
-   Confirm the exact model interface and supported configuration for
    that release.
-   Pin package versions and record the software environment.
-   Keep model training separate from live order execution where
    practical.
-   Version models, features, labels and configuration together.
-   Define behaviour for stale predictions, missing features and failed
    model loads.

Official documentation: - Freqtrade: https://www.freqtrade.io/ - FreqAI
documentation: https://www.freqtrade.io/en/stable/freqai/

Documentation and supported model interfaces can change between
releases; verify against the version actually installed.

------------------------------------------------------------------------

## 8. Validation requirements

A model can look accurate while producing poor trading results. Evaluate
both the prediction task and the resulting strategy.

### Time-series validation

-   Use chronological train/validation/test splits.
-   Use walk-forward testing where appropriate.
-   Do not randomly shuffle time-series rows into train and test sets.
-   Keep a final untouched test period.
-   Consider purging or embargoing overlapping label horizons to reduce
    leakage.
-   Fit scalers, feature selectors and preprocessing steps only on
    training data.
-   Ensure features use no future candles or future-derived values.

### Trading evaluation

Track:

-   Net profit after costs.
-   Maximum drawdown.
-   Profit factor.
-   Expectancy per trade.
-   Win rate, interpreted alongside average win/loss.
-   Number of trades and market exposure.
-   Average holding period.
-   Fees, slippage and funding costs.
-   Performance by pair, regime and time period.
-   Stability across different market conditions.

### Robustness checks

-   Increase assumed slippage and fees.
-   Test different market periods.
-   Test more than one pair where appropriate.
-   Check sensitivity to thresholds and parameters.
-   Compare with the original non-ML strategy.
-   Avoid selecting a model based on one unusually favourable backtest.

------------------------------------------------------------------------

## 9. Key design principles

1.  **Start simple.** LightGBM is a practical first supervised model.
2.  **Give each model one job.** Regime detection, entry scoring and
    volatility estimation are different tasks.
3.  **Keep the strategy logic visible.** ML should initially filter or
    score valid setups, not replace all trading rules.
4.  **Prevent look-ahead bias.** Every feature and prediction must be
    available at the actual decision time.
5.  **Include trading costs.** Fees, slippage and funding can turn a
    promising gross result into a losing net result.
6.  **Use out-of-sample evidence.** Training accuracy is not proof of
    trading value.
7.  **Preserve hard risk controls.** No model should override portfolio
    limits or protective exits.
8.  **Measure incremental benefit.** Add a model only if it improves
    robust out-of-sample results enough to justify its complexity.
9.  **Version everything.** Keep code, data definitions, features,
    labels, model artefacts and configuration traceable.
10. **Treat predictions as uncertain.** Probabilities and regime
    classifications are estimates, not guarantees.

------------------------------------------------------------------------

## 10. Initial recommendation

For the first research implementation, use this sequence:

1.  OHLCV impulse-base-breakout baseline.
2.  HMM or GMM market-regime filter.
3.  LightGBM entry-quality classifier.
4.  XGBoost comparison.
5.  GARCH/EGARCH volatility-risk experiment.
6.  TCN sequence-model experiment.
7.  PPO/SAC reinforcement-learning research only after the earlier
    stages are validated.

The preferred direction is a **hybrid multi-model AI system**, but it
should be introduced incrementally. The first objective is to prove that
each added component improves out-of-sample net trading performance,
drawdown or risk-adjusted returns after realistic costs.

------------------------------------------------------------------------

## 11. Context to reuse in a future conversation

When continuing this project, use the following context:

> I am developing a crypto-trading strategy using Freqtrade. The
> strategy research includes an OHLCV-based impulse-base-breakout
> approach inspired by Ravindra Rokde. I want to investigate models
> beyond Markov, Gaussian and HMM models. Candidate models include GMM,
> Bayesian models, Kalman filters, Gaussian Process Regression, Change
> Point Detection, ARIMA, GARCH/EGARCH, LightGBM, XGBoost, CatBoost,
> Random Forest, SVM, Isolation Forest, LSTM, GRU, CNN-1D, TCN,
> Transformer, TFT, N-BEATS, N-HiTS, PPO, A2C, SAC and DQN.
>
> My preferred research direction is a hybrid multi-model
> architecture: - HMM/GMM/Change Point Detection for market-regime
> detection. - LightGBM/XGBoost for entry-quality prediction. -
> GARCH/EGARCH for volatility estimation and risk support. - Freqtrade
> for execution, exits and portfolio/risk controls. - TCN/Transformer
> and reinforcement learning are later-stage experiments, not the
> starting point.
>
> I want to begin with price and volume/OHLCV-derived entry information,
> keep the model responsibilities separate, and validate every component
> using chronological walk-forward testing, unseen data, realistic fees,
> slippage and funding costs. Compare each model against the original
> non-ML strategy and retain it only if it demonstrates robust
> incremental benefit. Please use this document as the project context
> and help me design and implement the next stage.
