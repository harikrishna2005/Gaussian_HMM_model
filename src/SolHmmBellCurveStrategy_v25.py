# -*- coding: utf-8 -*-
# =====================================================================
# STRATEGY: SolHmmBellCurveStrategy
# VERSION : v25.0 (3-Tier Split-Risk Partial Exits + Profit Vault)
# CHANGES FROM v24.1:
#   1. Enabled position_adjustment_enable = True (partial exits only;
#      max_entry_position_adjustment = 0 blocks any DCA buys).
#   2. Level 1 (40% stake): peels off at +7.0% or 2.2% pullback from
#      >= +6.0% peak; remaining 60% locks at +1.5% (breakeven + fees).
#   3. Level 2 (30% stake = 50% of remaining): peels off at +14.0% or
#      3.5% pullback from >= +9.0% peak; final 30% locks at +2.5%.
#   4. Level 3 (final 30%): rides macro bull wave with wide 6.5%-10%+
#      smooth one-way trail, climax harvest, or 4H HMM breakdown.
#   5. Retains v22 entry engine, minimal_roi={"0": 100}, and 1,100 USDT
#      Wallet Profit Vault.
# =====================================================================
from datetime import datetime
import logging
from pathlib import Path
from typing import Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from pandas import DataFrame
from scipy.stats import multivariate_normal
from freqtrade.strategy import IStrategy, informative, stoploss_from_open
from freqtrade.persistence import Trade
from freqtrade.exceptions import OperationalException

logger = logging.getLogger(__name__)


class SolHmmBellCurveStrategy(IStrategy):
    """
    Version: v25.0 (3-Tier Split-Risk Partial Exits + Profit Vault)
    - Entry Engine: Canonical v22 (1D macro gate + 4H Bull HMM + 15m bounce)
    - Exit Engine: 40% quick lock + 30% mid trail + 30% wide macro runner
    - Risk Engine: Caps active stake at 110% of base capital (1,100 USDT)
    """
    STRATEGY_VERSION = "v25.0"
    INTERFACE_VERSION = 3
    timeframe = "15m"
    can_short = False

    USE_OOS_MODEL_FOR_BACKTEST = True

    # Profit Vault settings (adjust BASE_CAPITAL to match your live/dry-run wallet)
    BASE_CAPITAL = 1000.0
    MAX_PROFIT_REINVEST_RATIO = 0.10  # Max active stake = 1,100 USDT; excess stays in cash

    # Enable partial exits only (0 additional entries)
    position_adjustment_enable = True
    max_entry_position_adjustment = 0

    # Disabled time-decay ROI: hold strictly by tiered exits, ratchet, and HMM regime
    minimal_roi = {
        "0": 100
    }

    # Open-anchored catastrophe stop (-7.5%, identical to v22/v24.x)
    stoploss = -0.075
    trailing_stop = False
    use_custom_stoploss = True

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    startup_candle_count: int = 220

    bundle_1d: dict = None
    bundle_4h: dict = None

    def _load_hmm_bundle(self, filename: str) -> dict:
        user_data_dir = Path(self.config.get("user_data_dir", "/freqtrade/user_data"))
        models_dir = user_data_dir / "models"
        candidate = models_dir / filename

        if not candidate.is_file():
            candidate = Path("/freqtrade/user_data/models") / filename

        if not candidate.is_file():
            raise OperationalException(
                f"HMM model file not found at '{candidate}'. "
                f"Ensure {filename} is in /home/divyahari/ft_userdata/user_data/models/"
            )

        try:
            return joblib.load(candidate)
        except Exception as e:
            raise OperationalException(
                f"Failed to load '{candidate}': {type(e).__name__}: {e}"
            ) from e

    def bot_start(self, **kwargs) -> None:
        self.bundle_1d = self._load_hmm_bundle("hmm_bundle_SOL_USDT_1d.joblib")
        self.bundle_4h = self._load_hmm_bundle("hmm_bundle_SOL_USDT_4h.joblib")
        stake_cap = self.BASE_CAPITAL * (1.0 + self.MAX_PROFIT_REINVEST_RATIO)
        logger.info(
            "Loaded SolHmmBellCurveStrategy %s | 3-Tier Partial Exits (40/30/30) | Profit Vault cap: %.2f USDT",
            self.STRATEGY_VERSION,
            stake_cap,
        )

    # -----------------------------------------------------------------
    # Wallet-Level Profit Vault (Never Locks Out on Early Drawdowns)
    # -----------------------------------------------------------------
    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        stake_cap = self.BASE_CAPITAL * (1.0 + self.MAX_PROFIT_REINVEST_RATIO)
        capped_stake = min(proposed_stake, stake_cap, max_stake)
        if min_stake is not None and capped_stake < min_stake:
            return proposed_stake
        return capped_stake

    # -----------------------------------------------------------------
    # 3-Tier Split-Risk Partial Exits (Levels 1 & 2)
    # -----------------------------------------------------------------
    def adjust_trade_position(
        self,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        min_stake: Optional[float],
        max_stake: float,
        current_entry_rate: float,
        current_exit_rate: float,
        current_entry_profit: float,
        current_exit_profit: float,
        **kwargs,
    ) -> Optional[Union[float, Tuple[Optional[float], Optional[str]]]]:
        # Avoid duplicate partial exits while an order is already open
        if trade.has_open_orders:
            return None

        max_rate = trade.max_rate if trade.max_rate else current_rate
        peak_profit = max(current_profit, trade.calc_profit_ratio(max_rate))
        min_allowed = min_stake if min_stake is not None else 10.0
        n_exits = trade.nr_of_successful_exits

        # Level 1 (40% of initial position): Quick profit harvest + triggers +1.5% breakeven floor
        if n_exits == 0:
            hit_direct_tp1 = current_profit >= 0.070
            hit_trail_tp1 = (
                peak_profit >= 0.060
                and current_profit <= (peak_profit - 0.022)
                and current_profit >= 0.030
            )
            if hit_direct_tp1 or hit_trail_tp1:
                exit_stake = trade.stake_amount * 0.40
                if exit_stake >= min_allowed and (trade.stake_amount - exit_stake) >= min_allowed:
                    return -exit_stake, "partial_tp_1_be_lock"

        # Level 2 (30% of initial = 50% of remaining 60%): Mid-swing risk tier
        if n_exits == 1:
            hit_direct_tp2 = current_profit >= 0.140
            hit_trail_tp2 = (
                peak_profit >= 0.090
                and current_profit <= (peak_profit - 0.035)
                and current_profit >= 0.045
            )
            if hit_direct_tp2 or hit_trail_tp2:
                exit_stake = trade.stake_amount * 0.50
                if exit_stake >= min_allowed and (trade.stake_amount - exit_stake) >= min_allowed:
                    return -exit_stake, "partial_tp_2_mid_trail"

        # Level 3 (final 30%): Handled by custom_stoploss() wide trail and HMM regime exits
        return None

    # -----------------------------------------------------------------
    # Helper: Pure Stationary Features + Causal Forward HMM Filtering
    # -----------------------------------------------------------------
    def _compute_hmm_features_and_states(self, df: DataFrame, bundle: dict) -> DataFrame:
        df = df.copy()
        cfg = bundle["config"]
        feature_cols = bundle["feature_cols"]

        is_backtest = hasattr(self, "dp") and self.dp and self.dp.runmode.value in ("backtest", "hyperopt")
        model = bundle.get("oos_model", bundle["model"]) if (is_backtest and self.USE_OOS_MODEL_FOR_BACKTEST) else bundle["model"]

        prev_close = df["close"].shift(1)
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs()
        ], axis=1).max(axis=1)

        atr = tr.rolling(cfg["atr_len"]).mean()
        sma = df["close"].rolling(cfg["sma_len"]).mean()
        df["sma_20"] = sma
        df["sma_50"] = df["close"].rolling(50).mean()
        df["sma_50_rising"] = (df["sma_50"] >= df["sma_50"].shift(3) * 0.995).astype(int)

        df["trend_atr"] = (df["close"] - sma) / (atr + 1e-8)
        df["impulse_atr"] = (df["close"] - df["close"].shift(cfg["impulse_len"])) / (atr + 1e-8)

        natr = atr / (df["close"] + 1e-8)
        natr_baseline = natr.shift(1).rolling(cfg["vol_base_len"]).mean()
        df["vol_expansion"] = np.log((natr + 1e-8) / (natr_baseline + 1e-8))

        vol_fast = df["volume"].ewm(span=cfg["v_fast_len"], adjust=False).mean()
        vol_slow = df["volume"].shift(1).rolling(cfg["v_slow_len"]).mean()
        df["vol_momentum"] = np.log((vol_fast + 1e-8) / (vol_slow + 1e-8))

        df["hmm_state"] = 0
        df["prob_bear"] = 1.0
        df["prob_chop"] = 0.0
        df["prob_bull"] = 0.0
        df["z_trend_bull"] = 0.0
        df["z_impulse_bull"] = 0.0

        valid_mask = df[feature_cols].notna().all(axis=1)
        if not valid_mask.any():
            return df

        X = df.loc[valid_mask, feature_cols].values
        n_samples = X.shape[0]
        n_states = model.n_components

        emission_probs = np.zeros((n_samples, n_states))
        for k in range(n_states):
            rv = multivariate_normal(mean=model.means_[k], cov=model.covars_[k], allow_singular=True)
            emission_probs[:, k] = rv.pdf(X) + 1e-300

        filtered_probs = np.zeros((n_samples, n_states))
        alpha = model.startprob_ * emission_probs[0]
        alpha /= np.sum(alpha)
        filtered_probs[0] = alpha

        trans = model.transmat_
        for t in range(1, n_samples):
            alpha = (alpha @ trans) * emission_probs[t]
            norm = np.sum(alpha)
            alpha = alpha / norm if norm > 0 else np.ones(n_states) / n_states
            filtered_probs[t] = alpha

        states = np.argmax(filtered_probs, axis=1)

        df.loc[valid_mask, "hmm_state"] = states
        df.loc[valid_mask, "prob_bear"] = filtered_probs[:, 0]
        df.loc[valid_mask, "prob_chop"] = filtered_probs[:, 1]
        df.loc[valid_mask, "prob_bull"] = filtered_probs[:, 2]

        bull_stats = bundle["bell_curve_stats"][2]
        mu_trend = bull_stats["mean"]["trend_atr"]
        std_trend = bull_stats["std"]["trend_atr"]
        mu_imp = bull_stats["mean"]["impulse_atr"]
        std_imp = bull_stats["std"]["impulse_atr"]

        df.loc[valid_mask, "z_trend_bull"] = (df.loc[valid_mask, "trend_atr"] - mu_trend) / (std_trend + 1e-8)
        df.loc[valid_mask, "z_impulse_bull"] = (df.loc[valid_mask, "impulse_atr"] - mu_imp) / (std_imp + 1e-8)

        return df

    # -----------------------------------------------------------------
    # Informative Timeframes (1D Macro & 4H Swing Engine)
    # -----------------------------------------------------------------
    @informative("1d")
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.bundle_1d is None:
            self.bot_start()
        return self._compute_hmm_features_and_states(dataframe, self.bundle_1d)

    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.bundle_4h is None:
            self.bot_start()
        return self._compute_hmm_features_and_states(dataframe, self.bundle_4h)

    # -----------------------------------------------------------------
    # Base Timeframe (15m Fast Execution & Support Indicators)
    # -----------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema_20"] = dataframe["close"].ewm(span=20, adjust=False).mean()
        dataframe["ema_50"] = dataframe["close"].ewm(span=50, adjust=False).mean()
        dataframe["ema_200"] = dataframe["close"].ewm(span=200, adjust=False).mean()

        delta = dataframe["close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / (loss + 1e-8)
        dataframe["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
        return dataframe

    # -----------------------------------------------------------------
    # 15m Entry Logic (Identical to Canonical v22 Baseline)
    # -----------------------------------------------------------------
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.bundle_4h is None:
            self.bot_start()

        long_conditions = (
            (dataframe["hmm_state_1d"] != 0) &
            (dataframe["prob_bear_1d"] < 0.25) &
            (dataframe["trend_atr_1d"] >= 0.10) &
            (dataframe["sma_20_1d"] > dataframe["sma_50_1d"]) &
            (dataframe["sma_50_rising_1d"] == 1) &

            (dataframe["hmm_state_4h"] == 2) &
            (dataframe["prob_bull_4h"] >= 0.72) &
            (dataframe["z_trend_bull_4h"] >= -1.00) &
            (dataframe["z_trend_bull_4h"] <= 0.40) &
            (dataframe["z_impulse_bull_4h"] >= -0.60) &

            (dataframe["close"] > dataframe["ema_20"]) &
            (dataframe["ema_20"] > dataframe["ema_50"]) &
            (dataframe["ema_50"] > dataframe["ema_200"]) &
            (dataframe["low"].rolling(4).min() <= dataframe["ema_20"] * 1.003) &
            (dataframe["close"] > dataframe["open"]) &
            (dataframe["rsi_14"] >= 48) &
            (dataframe["rsi_14"] <= 64) &
            (dataframe["volume"] > 0)
        )

        dataframe.loc[long_conditions, ["enter_long", "enter_tag"]] = (1, "15m_hmm_regime_rider")
        return dataframe

    # -----------------------------------------------------------------
    # Custom Stoploss: Tier-Aware One-Way Macro Runner Ratchet (v25.0)
    # -----------------------------------------------------------------
    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs,
    ) -> Optional[float]:
        """
        One-way stoploss ratchet coordinated with Levels 1, 2, and 3:
        - Once >= +22.0%: locks +13.5% + 85% of gains above +22% (8.5%+ cushion)
        - +12.0% to +22.0%: locks +5.5% + 80% of gains above +12% (6.5%-8.5% cushion)
        - After Level 2 exit (nr_of_successful_exits >= 2): minimum floor +2.5%
        - After Level 1 exit or >= +6.0% profit: minimum floor +1.5% (zero loss on remainder)
        - Before +6.0% (all 100% open): fixed -7.5% open-anchored floor
        """
        n_exits = trade.nr_of_successful_exits
        locked_profit: Optional[float] = None

        if current_profit >= 0.220:
            locked_profit = 0.135 + 0.85 * (current_profit - 0.220)
        elif current_profit >= 0.120:
            locked_profit = 0.055 + 0.80 * (current_profit - 0.120)
        elif n_exits >= 2:
            locked_profit = 0.025
        elif n_exits >= 1 or current_profit >= 0.060:
            locked_profit = 0.015

        if locked_profit is not None:
            if current_profit <= locked_profit:
                return None
            return stoploss_from_open(
                locked_profit,
                current_profit,
                is_short=trade.is_short,
                leverage=trade.leverage,
            )

        return stoploss_from_open(
            self.stoploss,
            current_profit,
            is_short=trade.is_short,
            leverage=trade.leverage,
        )

    # -----------------------------------------------------------------
    # 15m Exit Logic: Pure HMM Regime & Structural Support Breakdown (v25.0)
    # -----------------------------------------------------------------
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        regime_breakdown = (
            (dataframe["hmm_state_4h"] != 2) &
            (dataframe["prob_bull_4h"] < 0.35) &
            (dataframe["close"] < dataframe["ema_200"])
        )

        support_level_broken = (
            (dataframe["close"] < dataframe["sma_20_4h"] * 0.985) &
            (dataframe["close"] < dataframe["ema_200"] * 0.990) &
            (dataframe["rsi_14"] < 36)
        )

        bear_flip = (
            (dataframe["hmm_state_4h"] == 0) &
            (dataframe["prob_bear_4h"] > 0.55)
        )

        climax_harvest = (
            (dataframe["z_trend_bull_4h"] > 2.20) &
            (dataframe["rsi_14"] < 45) &
            (dataframe["close"] < dataframe["ema_50"])
        )

        dataframe.loc[regime_breakdown | support_level_broken | bear_flip, ["exit_long", "exit_tag"]] = (1, "structural_support_broken")
        dataframe.loc[climax_harvest, ["exit_long", "exit_tag"]] = (1, "climax_profit_harvest")
        return dataframe