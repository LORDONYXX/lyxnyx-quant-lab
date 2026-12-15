"""Renaissance Quant ML v6 Suite: Numba Backtester, Canonical MESA v6, and Causal HMM."""

from lyxnyx_lab.renaissance.causal_hmm import REGIME_NAMES, CausalHMMRegimeDetector
from lyxnyx_lab.renaissance.mesa_v6 import (
    ehlers_mesa_numba,
    frac_diff_ffd,
    variance_ratio_hurst,
)
from lyxnyx_lab.renaissance.numba_backtester import (
    BacktestConfig,
    BacktestReport,
    VectorizedBacktester,
)
from lyxnyx_lab.renaissance.quant_math import (
    bayes_regime_update,
    compound_growth_vol_drag,
    fractional_kelly_continuous,
    fractional_kelly_discrete,
    garch11_vol_numba,
    multiple_testing_false_win_prob,
    ou_half_life,
    sharpe_t_stat,
    shrink_covariance,
    spread_bps,
    square_root_market_impact,
    var_and_expected_shortfall,
)

__all__ = [
    "REGIME_NAMES",
    "BacktestConfig",
    "BacktestReport",
    "CausalHMMRegimeDetector",
    "VectorizedBacktester",
    "bayes_regime_update",
    "compound_growth_vol_drag",
    "ehlers_mesa_numba",
    "frac_diff_ffd",
    "fractional_kelly_continuous",
    "fractional_kelly_discrete",
    "garch11_vol_numba",
    "multiple_testing_false_win_prob",
    "ou_half_life",
    "sharpe_t_stat",
    "shrink_covariance",
    "spread_bps",
    "square_root_market_impact",
    "var_and_expected_shortfall",
    "variance_ratio_hurst",
]
