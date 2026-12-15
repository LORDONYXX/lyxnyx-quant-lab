"""Strictly causal Gaussian Hidden Markov Model (HMM) Market Regime Detector.

Classifies market states into three semantically consistent regimes:
- 0: Low-Vol Trend
- 1: High-Vol Breakout
- 2: Mean-Reversion Chop

CRITICAL ANTI-LEAKAGE GUARANTEE:
Standard `hmmlearn.predict()` runs full-sequence Viterbi decoding, which leaks future
observations into earlier state assignments. This module implements exact causal
Forward Filtering (alpha recursion), so state probabilities at bar t depend ONLY
on observations [0..t].
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

REGIME_NAMES: dict[int, str] = {
    0: "Low-Vol Trend",
    1: "High-Vol Breakout",
    2: "Mean-Reversion Chop",
}

HMM_FEATURE_COLS: tuple[str, ...] = (
    "ret_1d",
    "gk_vol_20",
    "vol_ratio_10_60",
    "efficiency_ratio_20",
)


class CausalHMMRegimeDetector:
    """Gaussian HMM with deterministic semantic state mapping and causal forward filtering."""

    def __init__(self, n_regimes: int = 3, max_iter: int = 200, seed: int = 42) -> None:
        self.n_regimes = n_regimes
        self.max_iter = max_iter
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = GaussianHMM(
            n_components=n_regimes,
            covariance_type="full",
            n_iter=max_iter,
            random_state=seed,
            min_covar=1e-4,
        )
        self.raw_to_semantic_: dict[int, int] = {}
        self.is_fitted_: bool = False

    @staticmethod
    def _extract_obs(features: pd.DataFrame) -> np.ndarray:
        return features.loc[:, list(HMM_FEATURE_COLS)].to_numpy(dtype=np.float64)

    def fit(self, train_features: pd.DataFrame) -> CausalHMMRegimeDetector:
        """Fit scaler + GaussianHMM strictly on training data and map states semantically."""
        X_raw = self._extract_obs(train_features)
        X_scaled = self.scaler.fit_transform(X_raw)
        self.model.fit(X_scaled)

        # Decode training states to assign semantic labels strictly from training statistics
        raw_states = self.model.predict(X_scaled)
        gk_vol = train_features["gk_vol_20"].to_numpy(dtype=np.float64)
        eff_ratio = train_features["efficiency_ratio_20"].to_numpy(dtype=np.float64)

        state_stats: list[tuple[int, float, float]] = []
        for s in range(self.n_regimes):
            mask = raw_states == s
            if mask.sum() == 0:
                mean_vol = float(np.median(gk_vol))
                mean_er = float(np.median(eff_ratio))
            else:
                mean_vol = float(np.mean(gk_vol[mask]))
                mean_er = float(np.mean(eff_ratio[mask]))
            state_stats.append((s, mean_vol, mean_er))

        # Highest volatility state -> 1 (High-Vol Breakout)
        high_vol_state = max(state_stats, key=lambda x: x[1])[0]
        remaining = [st for st in state_stats if st[0] != high_vol_state]

        # Among remaining two, higher trend efficiency -> 0 (Low-Vol Trend), lower -> 2 (Mean-Reversion Chop)
        low_vol_trend_state = max(remaining, key=lambda x: x[2])[0]
        chop_state = next(st[0] for st in remaining if st[0] != low_vol_trend_state)

        self.raw_to_semantic_ = {
            low_vol_trend_state: 0,
            high_vol_state: 1,
            chop_state: 2,
        }
        self.is_fitted_ = True
        return self

    def predict_proba_causal(self, features: pd.DataFrame) -> np.ndarray:
        """Causal forward-only filtering P(s_t | o_1:t) with ZERO future lookahead."""
        if not self.is_fitted_:
            raise RuntimeError("CausalHMMRegimeDetector must be fitted before prediction.")

        X_scaled = self.scaler.transform(self._extract_obs(features))
        n_samples = X_scaled.shape[0]
        k = self.n_regimes

        log_start = np.log(np.clip(self.model.startprob_, 1e-12, 1.0))
        log_trans = np.log(np.clip(self.model.transmat_, 1e-12, 1.0))
        log_emit = self.model._compute_log_likelihood(X_scaled)

        raw_probs = np.zeros((n_samples, k), dtype=np.float64)
        log_alpha = log_start + log_emit[0]
        log_alpha -= logsumexp(log_alpha)
        raw_probs[0] = np.exp(log_alpha)

        for t in range(1, n_samples):
            # log P(s_t = j | o_1:t) proportional to log_emit[t, j] + logsumexp_i(log_alpha[i] + log_trans[i, j])
            log_pred = logsumexp(log_alpha[:, None] + log_trans, axis=0)
            log_alpha = log_emit[t] + log_pred
            log_alpha -= logsumexp(log_alpha)
            raw_probs[t] = np.exp(log_alpha)

        # Reorder columns into semantic regime indices [0, 1, 2]
        semantic_probs = np.zeros_like(raw_probs)
        for raw_s, sem_s in self.raw_to_semantic_.items():
            semantic_probs[:, sem_s] = raw_probs[:, raw_s]
        return semantic_probs

    def predict_causal(self, features: pd.DataFrame) -> pd.Series:
        """Return strictly causal semantic regime labels (0, 1, 2) indexed like `features`."""
        probs = self.predict_proba_causal(features)
        states = np.argmax(probs, axis=1).astype(np.int64)
        return pd.Series(states, index=features.index, name="hmm_regime")
