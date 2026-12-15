"""High-Performance Numba-Accelerated Vectorized Backtest Engine.

Strict Institutional Guarantees:
- Zero pure-Python time-series loops (all path-dependent execution & 1,000-run Monte Carlo compiled with Numba @njit)
- Strict .shift(1) next-bar Open execution (eliminates same-bar close look-ahead bias by construction)
- ATR-based position sizing (fixed risk % per stop-loss distance + leverage cap)
- Dynamic friction model: commission + base spread + ATR-scaled slippage
- Conservative intrabar SL-before-TP resolution
- Core metrics: Sharpe, Sortino, Calmar, MaxDD, Profit Factor, Expectancy (R-multiple), Tail Ratio, CVaR 95/99
- 1,000-iteration Monte Carlo trade-return permutation + 1.5x/2.0x slippage stress test
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 100_000.0
    risk_per_trade_pct: float = 0.01  # 1.0% equity risked per 1x SL distance
    max_leverage: float = 1.0
    sl_atr_mult: float = 1.8
    tp_atr_mult: float = 4.5  # 2.5:1 R:R default
    max_hold_bars: int = 30
    commission_bps: float = 4.0  # per side
    spread_bps: float = 3.0  # half-spread per side
    atr_slippage_factor: float = 0.05  # dynamic slippage = factor * (ATR / price) per side
    slippage_stress_mult: float = 1.0  # 1.0 baseline, 1.5x / 2.0x for stress tests
    mc_iterations: int = 1000
    ruin_dd_threshold: float = 0.20  # 20% drawdown defines Risk-of-Ruin breach
    seed: int = 42


@dataclass
class BacktestReport:
    metrics: dict[str, float | int]
    monte_carlo: dict[str, float | int]
    slippage_stress: dict[str, dict[str, float]]
    equity_curve: pd.Series
    drawdown_curve: pd.Series
    trade_r_multiples: np.ndarray
    trade_returns: np.ndarray


@njit(cache=True)
def _compute_atr_numba(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """Wilder's ATR compiled in Numba (zero Python loop overhead)."""
    n = len(close)
    atr = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return atr

    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, max(hc, lc))

    acc = 0.0
    for i in range(period):
        acc += tr[i]
    atr[period - 1] = acc / period
    alpha = 1.0 / period
    for i in range(period, n):
        atr[i] = alpha * tr[i] + (1.0 - alpha) * atr[i - 1]
    return atr


@njit(cache=True)
def _run_sim_numba(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atrs: np.ndarray,
    exec_signals: np.ndarray,  # ALREADY shifted by +1 bar (signal from bar t-1 close -> bar t open)
    initial_capital: float,
    risk_per_trade_pct: float,
    max_leverage: float,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold_bars: int,
    base_cost_rate: float,
    atr_slip_factor: float,
    slip_stress_mult: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Path-dependent event-driven execution kernel compiled with Numba @njit."""
    n = len(opens)
    equity_curve = np.empty(n, dtype=np.float64)
    dd_curve = np.empty(n, dtype=np.float64)

    # Pre-allocate trade buffers (upper bound n trades)
    trade_r = np.empty(n, dtype=np.float64)
    trade_ret = np.empty(n, dtype=np.float64)
    n_trades = 0

    equity = initial_capital
    peak_eq = initial_capital

    in_pos = False
    pos_dir = 0
    pos_notional = 0.0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_risk_dollars = 0.0
    bars_held = 0

    for t in range(n):
        # 1. Open new position at bar t Open using STRICTLY prior-bar signal & prior-bar ATR
        if not in_pos and t > 0:
            sig = exec_signals[t]
            prev_atr = atrs[t - 1]
            if sig != 0 and not np.isnan(prev_atr) and prev_atr > 0.0 and opens[t] > 0.0:
                entry_px = opens[t]
                sl_dist = sl_atr_mult * prev_atr
                tp_dist = tp_atr_mult * prev_atr
                sl_pct = sl_dist / entry_px
                if sl_pct > 1e-6:
                    # ATR-based position sizing: risk_dollars = equity * risk_per_trade_pct
                    risk_dollars = equity * risk_per_trade_pct
                    raw_notional = risk_dollars / sl_pct
                    max_notional = equity * max_leverage
                    notional = min(raw_notional, max_notional)

                    # Dynamic ATR slippage + base commission/spread per side
                    dyn_slip = atr_slip_factor * (prev_atr / entry_px) * slip_stress_mult
                    side_cost = base_cost_rate + dyn_slip
                    entry_cost = notional * side_cost
                    equity -= entry_cost

                    in_pos = True
                    pos_dir = sig
                    pos_notional = notional
                    pos_entry = entry_px
                    pos_risk_dollars = max(notional * sl_pct, 1e-9)
                    bars_held = 0
                    if sig == 1:
                        pos_sl = entry_px - sl_dist
                        pos_tp = entry_px + tp_dist
                    else:
                        pos_sl = entry_px + sl_dist
                        pos_tp = entry_px - tp_dist

        # 2. Intrabar SL/TP management (conservative: SL evaluated BEFORE TP!)
        if in_pos:
            bars_held += 1
            exited = False
            exit_px = 0.0

            if pos_dir == 1:
                if lows[t] <= pos_sl:
                    exit_px = opens[t] if opens[t] <= pos_sl else pos_sl
                    exited = True
                elif highs[t] >= pos_tp:
                    exit_px = opens[t] if opens[t] >= pos_tp else pos_tp
                    exited = True
            else:
                if highs[t] >= pos_sl:
                    exit_px = opens[t] if opens[t] >= pos_sl else pos_sl
                    exited = True
                elif lows[t] <= pos_tp:
                    exit_px = opens[t] if opens[t] <= pos_tp else pos_tp
                    exited = True

            if not exited and bars_held >= max_hold_bars:
                exit_px = closes[t]
                exited = True

            if exited:
                cur_atr = atrs[t] if (not np.isnan(atrs[t]) and atrs[t] > 0.0) else atrs[t - 1]
                dyn_slip = atr_slip_factor * (cur_atr / max(exit_px, 1e-9)) * slip_stress_mult
                side_cost = base_cost_rate + dyn_slip

                gross_ret = pos_dir * ((exit_px - pos_entry) / pos_entry)
                gross_pnl = pos_notional * gross_ret
                exit_cost = pos_notional * max(0.0, 1.0 + gross_ret) * side_cost
                # Include entry cost proxy in trade R-multiple accounting
                entry_cost_est = pos_notional * (base_cost_rate + dyn_slip)
                net_trade_pnl = gross_pnl - exit_cost - entry_cost_est

                equity += gross_pnl - exit_cost
                trade_r[n_trades] = net_trade_pnl / pos_risk_dollars
                trade_ret[n_trades] = net_trade_pnl / max(equity, 1.0)
                n_trades += 1

                in_pos = False
                pos_dir = 0
                pos_notional = 0.0

        # 3. Mark-to-market equity & drawdown
        if in_pos:
            unr = pos_notional * pos_dir * ((closes[t] - pos_entry) / pos_entry)
            mtm = equity + unr
        else:
            mtm = equity

        if mtm < 1.0:
            mtm = 1.0
        equity_curve[t] = mtm
        if mtm > peak_eq:
            peak_eq = mtm
        dd_curve[t] = (peak_eq - mtm) / max(peak_eq, 1e-9)

    return equity_curve, dd_curve, trade_r[:n_trades], trade_ret[:n_trades]


@njit(cache=True)
def _monte_carlo_numba(
    trade_returns: np.ndarray,
    n_iter: int,
    ruin_dd_threshold: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """1,000+ iteration Monte Carlo trade-return permutation compiled with Numba @njit."""
    np.random.seed(seed)  # noqa: NPY002
    m = len(trade_returns)
    max_dds = np.zeros(n_iter, dtype=np.float64)
    final_rets = np.zeros(n_iter, dtype=np.float64)
    ruin_count = 0

    if m == 0:
        return max_dds, final_rets, 0.0

    perm = np.empty(m, dtype=np.float64)
    for k in range(n_iter):
        # Bootstrap with replacement across realized trade returns
        eq = 1.0
        peak = 1.0
        mdd = 0.0
        for i in range(m):
            r = trade_returns[np.random.randint(0, m)]  # noqa: NPY002
            perm[i] = r
            eq *= max(0.01, 1.0 + r)
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak
            if dd > mdd:
                mdd = dd
        max_dds[k] = mdd
        final_rets[k] = eq - 1.0
        if mdd >= ruin_dd_threshold:
            ruin_count += 1

    return max_dds, final_rets, ruin_count / n_iter


class VectorizedBacktester:
    """Institutional Numba-accelerated backtest engine with Monte Carlo & slippage stress."""

    def __init__(self, cfg: BacktestConfig | None = None) -> None:
        self.cfg = cfg or BacktestConfig()

    def run(
        self,
        ohlcv: pd.DataFrame,
        raw_signals: pd.Series | np.ndarray,
        atr_period: int = 14,
        run_stress_tests: bool = True,
    ) -> BacktestReport:
        """Run strict next-bar-open backtest with ATR sizing, dynamic friction, and Monte Carlo."""
        df = ohlcv.sort_index()
        opens = df["Open"].to_numpy(dtype=np.float64)
        highs = df["High"].to_numpy(dtype=np.float64)
        lows = df["Low"].to_numpy(dtype=np.float64)
        closes = df["Close"].to_numpy(dtype=np.float64)

        atrs = _compute_atr_numba(highs, lows, closes, atr_period)

        # MANDATORY ZERO-LOOKAHEAD SHIFT: bar t close signal -> executes at bar t+1 Open!
        sig_arr = np.asarray(raw_signals, dtype=np.int64)
        exec_signals = np.zeros_like(sig_arr)
        exec_signals[1:] = sig_arr[:-1]

        base_cost = (self.cfg.commission_bps + self.cfg.spread_bps) / 10_000.0
        eq, dd, tr_r, tr_ret = _run_sim_numba(
            opens,
            highs,
            lows,
            closes,
            atrs,
            exec_signals,
            self.cfg.initial_capital,
            self.cfg.risk_per_trade_pct,
            self.cfg.max_leverage,
            self.cfg.sl_atr_mult,
            self.cfg.tp_atr_mult,
            self.cfg.max_hold_bars,
            base_cost,
            self.cfg.atr_slippage_factor,
            self.cfg.slippage_stress_mult,
        )

        metrics = self._compute_metrics(eq, dd, tr_r, tr_ret)

        mc_dds, mc_rets, ruin_prob = _monte_carlo_numba(
            tr_ret, self.cfg.mc_iterations, self.cfg.ruin_dd_threshold, self.cfg.seed
        )
        monte_carlo = {
            "iterations": int(self.cfg.mc_iterations),
            "median_max_dd_pct": round(float(np.median(mc_dds) * 100.0), 2),
            "p95_max_dd_pct": round(float(np.percentile(mc_dds, 95) * 100.0), 2),
            "p99_max_dd_pct": round(float(np.percentile(mc_dds, 99) * 100.0), 2),
            "risk_of_ruin_pct": round(float(ruin_prob * 100.0), 2),
            "p05_total_return_pct": round(float(np.percentile(mc_rets, 5) * 100.0), 2),
            "median_total_return_pct": round(float(np.median(mc_rets) * 100.0), 2),
            "p95_total_return_pct": round(float(np.percentile(mc_rets, 95) * 100.0), 2),
        }

        slippage_stress: dict[str, dict[str, float]] = {}
        if run_stress_tests:
            for mult_label, mult_val in (("slippage_1.5x", 1.5), ("slippage_2.0x", 2.0)):
                s_eq, s_dd, s_r, s_ret = _run_sim_numba(
                    opens,
                    highs,
                    lows,
                    closes,
                    atrs,
                    exec_signals,
                    self.cfg.initial_capital,
                    self.cfg.risk_per_trade_pct,
                    self.cfg.max_leverage,
                    self.cfg.sl_atr_mult,
                    self.cfg.tp_atr_mult,
                    self.cfg.max_hold_bars,
                    base_cost * mult_val,
                    self.cfg.atr_slippage_factor,
                    mult_val,
                )
                sm = self._compute_metrics(s_eq, s_dd, s_r, s_ret)
                slippage_stress[mult_label] = {
                    "total_return_pct": float(sm["total_return_pct"]),
                    "sharpe_ratio": float(sm["sharpe_ratio"]),
                    "profit_factor": float(sm["profit_factor"]),
                    "max_drawdown_pct": float(sm["max_drawdown_pct"]),
                }

        return BacktestReport(
            metrics=metrics,
            monte_carlo=monte_carlo,
            slippage_stress=slippage_stress,
            equity_curve=pd.Series(eq, index=df.index, name="equity"),
            drawdown_curve=pd.Series(dd, index=df.index, name="drawdown"),
            trade_r_multiples=tr_r,
            trade_returns=tr_ret,
        )

    def _compute_metrics(
        self,
        eq: np.ndarray,
        dd: np.ndarray,
        tr_r: np.ndarray,
        tr_ret: np.ndarray,
    ) -> dict[str, float | int]:
        rets = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
        n_years = max(len(rets) / 252.0, 1e-6)
        total_ret = float(eq[-1] / self.cfg.initial_capital - 1.0)
        cagr = float((eq[-1] / self.cfg.initial_capital) ** (1.0 / n_years) - 1.0)
        sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
        sharpe = float((np.mean(rets) / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0

        down = rets[rets < 0.0]
        down_sd = float(np.std(down, ddof=1) * np.sqrt(252.0)) if len(down) > 1 else 1e-12
        sortino = float((np.mean(rets) * 252.0) / max(down_sd, 1e-12))

        max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0
        calmar = float(cagr / max(max_dd, 1e-9)) if max_dd > 1e-9 else 0.0

        # Tail Ratio: 95th percentile gain / |5th percentile loss|
        p95 = float(np.percentile(rets, 95)) if len(rets) > 10 else 0.0
        p05 = float(abs(np.percentile(rets, 5))) if len(rets) > 10 else 1e-9
        tail_ratio = float(p95 / max(p05, 1e-9))

        q05 = np.percentile(rets, 5)
        q01 = np.percentile(rets, 1)
        cvar_95 = float(np.mean(rets[rets <= q05])) if np.any(rets <= q05) else 0.0
        cvar_99 = float(np.mean(rets[rets <= q01])) if np.any(rets <= q01) else 0.0

        n_trades = len(tr_r)
        if n_trades > 0:
            wins = tr_r[tr_r > 0.0]
            losses = tr_r[tr_r <= 0.0]
            win_rate = float(len(wins) / n_trades)
            gross_win = float(np.sum(wins))
            gross_loss = float(abs(np.sum(losses)))
            pf = float(gross_win / gross_loss) if gross_loss > 1e-9 else 99.99
            expectancy_r = float(np.mean(tr_r))
        else:
            win_rate = 0.0
            pf = 0.0
            expectancy_r = 0.0

        return {
            "total_return_pct": round(total_ret * 100.0, 2),
            "cagr_pct": round(cagr * 100.0, 2),
            "sharpe_ratio": round(sharpe, 4),
            "sortino_ratio": round(sortino, 4),
            "calmar_ratio": round(calmar, 4),
            "max_drawdown_pct": round(max_dd * 100.0, 2),
            "profit_factor": round(pf, 4),
            "win_rate_pct": round(win_rate * 100.0, 2),
            "expectancy_r": round(expectancy_r, 4),
            "tail_ratio": round(tail_ratio, 4),
            "cvar_95_daily_pct": round(cvar_95 * 100.0, 3),
            "cvar_99_daily_pct": round(cvar_99 * 100.0, 3),
            "total_trades": int(n_trades),
        }
