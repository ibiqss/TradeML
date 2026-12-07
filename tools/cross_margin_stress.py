"""Binance USD-M Cross-Margin, Tail-Correlation & Intraday Liquidation Stress Simulator.

Implements Pillar 1C & Pillar 4 of the TradeBOTU Quant Audit (2026-12-06):
  1. Tail-correlation, co-crash probabilities, worst single days, and simultaneous
     drawdown episode analysis across (CROWD-H, XSM, NL_DAILY_VT20 / NL_TP50_BASE)
     over 2022-03-01 .. 2026-10-14.
  2. Binance USD-M cross-margin equity path & intraday wick liquidation stress model
     accounting for two-sided gross notional exposures and conservative altcoin
     maintenance margin (mmr = 0.02).
  3. Tail-Risk-Parity (Inverse-CVaR_95 weighted) 1.0x portfolios vs equal-weight
     and 50/25/25 across both (H, XSM_ALL7, NL_VT20) and (H, XSM_SUN, NL_VT20).

Usage:
    .venv\\Scripts\\python.exe tools/cross_margin_stress.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

F1_DAILY_CSV = ROOT / "analysis/reports/f1_quant_harvest_20261206/raw/f1_quant_harvest_daily.csv"
XSM_DAILY_CSV = ROOT / "analysis/reports/xsm_quant_harvest_20261206/raw/xsm_quant_harvest_daily.csv"
NL_DAILY_CSV = ROOT / "analysis/reports/nl_dd_control_20261206/raw/nl_dd_control_daily.csv"
DEFAULT_OUT_DIR = ROOT / "analysis/reports/quant_audit_20261206"

START_DATE = pd.Timestamp("2022-03-01", tz="UTC")
END_DATE = pd.Timestamp("2026-10-14", tz="UTC")

# Two-sided gross notional multipliers per 1.0x portfolio allocation weight.
ENGINE_GROSS_PROFILES: dict[str, dict[str, float]] = {
    "H": {"avg": 1.2, "peak": 2.0},          # CROWD-H: ~1.2x avg / 2.0x peak gross per 1.0x weight
    "XSM_ALL7": {"avg": 1.0, "peak": 1.0},   # LONG 0.5 + SHORT 0.5 = 1.0x gross per 1.0x weight
    "XSM_SUN": {"avg": 1.0, "peak": 1.0},    # LONG 0.5 + SHORT 0.5 = 1.0x gross per 1.0x weight
    "NL_VT20": {"avg": 0.8, "peak": 2.0},    # Short coin + long BTC hedge: 2.0x active (~0.8x avg / 2.0x peak)
    "NL_BASE": {"avg": 1.0, "peak": 2.0},    # Uncapped NL_TP50_BASE: ~1.0x avg / 2.0x peak
}

DEFAULT_MMR = 0.02
DEFAULT_MC_MULT = 1.5
DEFAULT_WICK_MULTS = (1.5, 2.0)
MAX_SAFE_DD_LIMIT = -0.25
ANN_DAYS = 365


def load_engine_returns(
    f1_csv: Path = F1_DAILY_CSV,
    xsm_csv: Path = XSM_DAILY_CSV,
    nl_csv: Path = NL_DAILY_CSV,
    start: pd.Timestamp = START_DATE,
    end: pd.Timestamp = END_DATE,
) -> pd.DataFrame:
    """Load and align daily return series for H, XSM (ALL7 & SUN), and NL (VT20 & BASE)."""
    def _read(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        return df.sort_index()

    f1 = _read(f1_csv)
    xsm = _read(xsm_csv)
    nl = _read(nl_csv)

    combined = pd.DataFrame(
        {
            "H": pd.to_numeric(f1["H_SPIKE30_VOLCAP10"], errors="coerce"),
            "XSM_ALL7": pd.to_numeric(xsm["ALL7_BOTH_SPIKE_30S"], errors="coerce"),
            "XSM_SUN": pd.to_numeric(xsm["SUN_BOTH_SPIKE_30S"], errors="coerce"),
            "NL_VT20": pd.to_numeric(nl["NL_DAILY_VT20"], errors="coerce"),
            "NL_BASE": pd.to_numeric(nl["NL_TP50_BASE"], errors="coerce"),
        }
    )
    mask = (combined.index >= start) & (combined.index < end)
    combined = combined.loc[mask].copy()
    if combined.isna().any().any():
        missing = combined.isna().sum().to_dict()
        raise ValueError(f"Aligned engine returns contain NaNs: {missing}")
    if len(combined) == 0:
        raise ValueError("Aligned engine returns DataFrame is empty.")
    return combined


def compute_cvar(returns: pd.Series | np.ndarray, confidence: float = 0.95) -> float:
    """Compute signed lower-tail Conditional Value-at-Risk (Expected Shortfall).

    Returns the mean of the worst ``max(1, floor(N * (1 - confidence)))`` returns.
    Losses are negative (e.g. -0.035 means -3.5% average tail day return).
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Cannot compute CVaR on an empty series.")
    tail_prob = round(1.0 - float(confidence), 10)
    k = max(1, int(math.floor(arr.size * tail_prob + 1e-12)))
    sorted_vals = np.sort(arr)
    return float(sorted_vals[:k].mean())


def compute_inverse_cvar_weights(
    returns_df: pd.DataFrame,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Compute normalized inverse-|CVaR| tail-risk-parity weights summing to 1.0."""
    if returns_df.shape[1] == 0:
        raise ValueError("returns_df must have at least one column.")
    inv_scores: dict[str, float] = {}
    for col in returns_df.columns:
        cvar_val = compute_cvar(returns_df[col].to_numpy(dtype=float), confidence=confidence)
        tail_mag = -cvar_val
        if tail_mag <= 0.0:
            raise ValueError(f"Leg {col!r} has non-negative CVaR ({cvar_val:.6f}); cannot invert.")
        inv_scores[str(col)] = 1.0 / tail_mag
    total = sum(inv_scores.values())
    return {col: float(val / total) for col, val in inv_scores.items()}


def evaluate_margin_state(
    port_loss: float,
    gross_mult: float,
    mmr: float = DEFAULT_MMR,
    mc_mult: float = DEFAULT_MC_MULT,
) -> dict[str, float | bool]:
    """Evaluate intraday Binance cross-margin buffer, margin-call, and liquidation state.

    All values are normalized by start-of-day wallet equity (``eq_start = 1.0``):
      - ``eq_intraday_ratio = 1.0 - port_loss``
      - ``mm_ratio = gross_mult * mmr``
      - ``buffer = eq_intraday_ratio - mm_ratio``
      - ``margin_call = eq_intraday_ratio < mc_mult * mm_ratio``
      - ``liquidated = eq_intraday_ratio <= mm_ratio``
    """
    loss = max(0.0, float(port_loss))
    gross = max(0.0, float(gross_mult))
    eq_ratio = 1.0 - loss
    mm_ratio = gross * float(mmr)
    buffer = eq_ratio - mm_ratio
    return {
        "eq_intraday_ratio": float(eq_ratio),
        "mm_ratio": float(mm_ratio),
        "buffer": float(buffer),
        "margin_call": bool(eq_ratio < float(mc_mult) * mm_ratio),
        "liquidated": bool(eq_ratio <= mm_ratio + 1e-12),
    }


def check_unit_liquidation(
    gross: float,
    wick_loss: float,
    mmr: float = DEFAULT_MMR,
    mc_mult: float = DEFAULT_MC_MULT,
) -> dict[str, float | bool]:
    """Check margin call / liquidation for a unit-notional leg scaled to ``gross``.

    Liquidation triggers iff ``gross * wick_loss >= 1 - gross * mmr``.
    """
    port_loss = float(gross) * max(0.0, float(wick_loss))
    return evaluate_margin_state(port_loss=port_loss, gross_mult=float(gross), mmr=mmr, mc_mult=mc_mult)


def portfolio_gross_multipliers(weights: dict[str, float]) -> dict[str, float]:
    """Compute portfolio-level avg/peak two-sided gross notional and total strategy weight."""
    total_weight = sum(abs(float(w)) for w in weights.values())
    avg_gross = sum(abs(float(w)) * ENGINE_GROSS_PROFILES[leg]["avg"] for leg, w in weights.items())
    peak_gross = sum(abs(float(w)) * ENGINE_GROSS_PROFILES[leg]["peak"] for leg, w in weights.items())
    return {
        "total_weight": float(total_weight),
        "avg_gross": float(avg_gross),
        "peak_gross": float(peak_gross),
    }


def portfolio_return_series(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Compute daily-rebalanced weighted return series ``sum_i w_i * r_i(t)``."""
    ser = pd.Series(0.0, index=df.index, dtype=float)
    for leg, w in weights.items():
        if w != 0.0:
            ser = ser + float(w) * df[leg]
    return ser


def compute_max_dd_from_returns(returns: np.ndarray) -> float:
    """Compute maximum drawdown (negative fraction, e.g. -0.144) from simple daily returns."""
    clipped = np.clip(np.asarray(returns, dtype=float), -1.0, None)
    eq = np.cumprod(1.0 + clipped)
    path = np.r_[1.0, eq]
    peak = np.maximum.accumulate(path)
    return float((path / peak - 1.0).min())


def simulate_portfolio_stress(
    daily_returns: pd.Series,
    avg_gross_mult: float,
    peak_gross_mult: float,
    mmr: float = DEFAULT_MMR,
    wick_mults: tuple[float, ...] = DEFAULT_WICK_MULTS,
    mc_mult: float = DEFAULT_MC_MULT,
    ann: int = ANN_DAYS,
) -> dict:
    """Simulate close-to-close wallet equity path and intraday wick cross-margin stress."""
    s = pd.Series(daily_returns, dtype=float).dropna()
    arr = s.to_numpy(dtype=float)
    dates = s.index
    n = len(arr)

    # Wallet equity path with bankruptcy floor at 0.0
    eq_vals = np.empty(n, dtype=float)
    cur_eq = 1.0
    bankrupt = False
    for i, r_t in enumerate(arr):
        if bankrupt:
            cur_eq = 0.0
        else:
            nxt = cur_eq * (1.0 + r_t)
            if nxt <= 0.0:
                cur_eq = 0.0
                bankrupt = True
            else:
                cur_eq = nxt
        eq_vals[i] = cur_eq

    path = np.r_[1.0, eq_vals]
    peak = np.maximum.accumulate(path)
    dd_arr = path / peak - 1.0
    max_dd = float(dd_arr.min())
    ulcer = float(np.sqrt(np.mean(np.square(dd_arr[1:] * 100.0)))) if n > 0 else 0.0

    end_eq = float(eq_vals[-1]) if n > 0 else 1.0
    yrs = n / float(ann)
    cagr = (end_eq ** (1.0 / yrs) - 1.0) if (end_eq > 0.0 and yrs > 0.0) else -1.0
    std_d = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sharpe = float(np.mean(arr) / std_d * math.sqrt(ann)) if std_d > 0.0 else 0.0
    ann_vol = std_d * math.sqrt(ann)

    cvar95 = compute_cvar(arr, 0.95)
    cvar99 = compute_cvar(arr, 0.99)
    worst_idx = int(np.argmin(arr))
    worst_day = float(arr[worst_idx])
    worst_day_date = str(dates[worst_idx].date()) if hasattr(dates[worst_idx], "date") else str(dates[worst_idx])

    losses = np.maximum(0.0, -arr)
    wick_reports: dict[str, dict] = {}
    for wm in wick_mults:
        key = f"wick_{wm:.1f}x"
        worst_buf = math.inf
        worst_buf_date = worst_day_date
        mc_days = 0
        liq_days = 0
        first_mc_date = None
        first_liq_date = None

        for i, loss in enumerate(losses):
            st = evaluate_margin_state(
                port_loss=float(wm) * float(loss),
                gross_mult=float(peak_gross_mult),
                mmr=mmr,
                mc_mult=mc_mult,
            )
            dt_str = str(dates[i].date()) if hasattr(dates[i], "date") else str(dates[i])
            if st["buffer"] < worst_buf:
                worst_buf = float(st["buffer"])
                worst_buf_date = dt_str
            if st["margin_call"]:
                mc_days += 1
                if first_mc_date is None:
                    first_mc_date = dt_str
            if st["liquidated"]:
                liq_days += 1
                if first_liq_date is None:
                    first_liq_date = dt_str

        wick_reports[key] = {
            "wick_mult": float(wm),
            "stressed_worst_loss_pct": round(-float(wm) * float(losses.max()) * 100.0, 2),
            "worst_intraday_buffer_pct": round(worst_buf * 100.0, 2),
            "worst_intraday_buffer_date": worst_buf_date,
            "margin_call_occurred": bool(mc_days > 0),
            "margin_call_days": int(mc_days),
            "first_margin_call_date": first_mc_date,
            "liquidation_occurred": bool(liq_days > 0),
            "liquidation_days": int(liq_days),
            "first_liquidation_date": first_liq_date,
        }

    return {
        "days": int(n),
        "cagr_pct": round(cagr * 100.0, 2),
        "total_pct": round((end_eq - 1.0) * 100.0, 1),
        "sharpe": round(sharpe, 3),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "ulcer": round(ulcer, 2),
        "cvar_95_pct": round(cvar95 * 100.0, 3),
        "cvar_99_pct": round(cvar99 * 100.0, 3),
        "worst_day_pct": round(worst_day * 100.0, 2),
        "worst_day_date": worst_day_date,
        "avg_gross_notional": round(float(avg_gross_mult), 3),
        "peak_gross_notional": round(float(peak_gross_mult), 3),
        "maint_margin_peak_pct": round(float(peak_gross_mult) * float(mmr) * 100.0, 2),
        "margin_call_thresh_peak_pct": round(float(peak_gross_mult) * float(mmr) * float(mc_mult) * 100.0, 2),
        "wick_stress": wick_reports,
    }


def compute_max_safe_scale(
    daily_returns: pd.Series | np.ndarray,
    base_avg_gross: float,
    base_peak_gross: float,
    base_total_weight: float,
    max_dd_limit: float = MAX_SAFE_DD_LIMIT,
    mmr: float = DEFAULT_MMR,
    wick_mult: float = 2.0,
    mc_mult: float = DEFAULT_MC_MULT,
) -> dict[str, float | str]:
    """Find max uniform scale ``s`` before hitting ``max_dd_limit`` (-25%) or margin call."""
    arr = np.asarray(daily_returns, dtype=float)
    max_loss = float(max(0.0, -arr.min()))

    # 1) Binary search max scale keeping MaxDD >= max_dd_limit
    lo, hi = 0.0, 1.0
    while hi < 100.0 and compute_max_dd_from_returns(hi * arr) >= max_dd_limit:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if compute_max_dd_from_returns(mid * arr) >= max_dd_limit:
            lo = mid
        else:
            hi = mid
    s_dd = float(lo)

    # 2) Analytical scale threshold for margin call & liquidation under wick_mult
    denom_mc_15 = 1.5 * max_loss + float(mc_mult) * float(base_peak_gross) * float(mmr)
    denom_mc_20 = float(wick_mult) * max_loss + float(mc_mult) * float(base_peak_gross) * float(mmr)
    denom_liq_20 = float(wick_mult) * max_loss + float(base_peak_gross) * float(mmr)

    s_mc_15 = (1.0 / denom_mc_15) if denom_mc_15 > 0.0 else math.inf
    s_mc_20 = (1.0 / denom_mc_20) if denom_mc_20 > 0.0 else math.inf
    s_liq_20 = (1.0 / denom_liq_20) if denom_liq_20 > 0.0 else math.inf

    s_safe = min(s_dd, s_mc_20)
    binding = "max_dd_25" if s_dd <= s_mc_20 else f"margin_call_wick_{wick_mult:.1f}x"

    return {
        "max_safe_scale_mult": round(s_safe, 3),
        "max_safe_total_weight": round(s_safe * float(base_total_weight), 3),
        "max_safe_avg_gross": round(s_safe * float(base_avg_gross), 3),
        "max_safe_peak_gross": round(s_safe * float(base_peak_gross), 3),
        "binding_constraint": binding,
        "scale_for_dd25": round(s_dd, 3),
        "scale_for_mc_wick_1.5x": round(s_mc_15, 3),
        "scale_for_mc_wick_2.0x": round(s_mc_20, 3),
        "scale_for_liq_wick_2.0x": round(s_liq_20, 3),
    }


def effective_bets(corr_matrix: pd.DataFrame | np.ndarray) -> float:
    """Inverse Herfindahl index of correlation matrix eigenvalues (1=1 bet, N=N independent bets)."""
    vals = np.clip(np.linalg.eigvalsh(np.asarray(corr_matrix, dtype=float)), 0.0, None)
    s = float(vals.sum())
    if s <= 0.0:
        return 0.0
    p = vals / s
    return float(1.0 / np.sum(p ** 2))


def tail_correlation_analysis(
    df: pd.DataFrame,
    engine_cols: list[str],
    ref_portfolios: dict[str, dict[str, float]],
    tail_q: float = 0.05,
) -> dict:
    """Compute full-sample vs Tail-5% correlations, co-red probabilities, and tail co-exceedance."""
    sub = df[engine_cols]
    corr_full = sub.corr()

    red_counts_full = (sub < 0.0).sum(axis=1)
    n_total = len(sub)
    baseline_cocrash = {
        "days": int(n_total),
        "p_ge2_red": round(float((red_counts_full >= 2).mean()), 4),
        "p_3of3_red": round(float((red_counts_full == len(engine_cols)).mean()), 4),
        "count_ge2_red": int((red_counts_full >= 2).sum()),
        "count_3of3_red": int((red_counts_full == len(engine_cols)).sum()),
    }

    port_tail_results: dict[str, dict] = {}
    for name, weights in ref_portfolios.items():
        port_ret = portfolio_return_series(df, weights)
        q_thr = float(port_ret.quantile(tail_q))
        tail_mask = port_ret <= q_thr
        tail_sub = sub.loc[tail_mask]
        tail_reds = (tail_sub < 0.0).sum(axis=1)
        tail_sev = (tail_sub < -0.01).sum(axis=1)
        n_tail = int(tail_mask.sum())
        port_tail_results[name] = {
            "weights": {k: round(float(v), 4) for k, v in weights.items()},
            "tail_days": n_tail,
            "tail_threshold_pct": round(q_thr * 100.0, 3),
            "tail_corr": tail_sub.corr().round(4).to_dict(),
            "p_ge2_red": round(float((tail_reds >= 2).mean()), 4),
            "count_ge2_red": int((tail_reds >= 2).sum()),
            "p_3of3_red": round(float((tail_reds == len(engine_cols)).mean()), 4),
            "count_3of3_red": int((tail_reds == len(engine_cols)).sum()),
            "p_ge2_lt_neg1pct": round(float((tail_sev >= 2).mean()), 4),
            "p_3of3_lt_neg1pct": round(float((tail_sev == len(engine_cols)).mean()), 4),
        }

    # Single-engine tail conditioning (avoids linear-sum truncation artifact)
    worst_masks = {col: sub[col] <= sub[col].quantile(tail_q) for col in engine_cols}
    single_tail_co_exceedance = {
        a: {b: round(float((worst_masks[a] & worst_masks[b]).sum() / worst_masks[a].sum()), 4) for b in engine_cols}
        for a in engine_cols
    }
    single_tail_cond_corr = {
        col: sub.loc[worst_masks[col]].corr().round(4).to_dict() for col in engine_cols
    }

    return {
        "engines": engine_cols,
        "full_corr": corr_full.round(4).to_dict(),
        "effective_bets_full": round(effective_bets(corr_full), 3),
        "baseline_unconditional": baseline_cocrash,
        "portfolio_tail_5pct": port_tail_results,
        "single_engine_tail_5pct_co_exceedance": single_tail_co_exceedance,
        "single_engine_tail_5pct_corr": single_tail_cond_corr,
    }


def worst_single_days(
    df: pd.DataFrame,
    port_ret: pd.Series,
    engine_cols: list[str],
    n: int = 10,
) -> list[dict]:
    """Return top-N worst single days for ``port_ret`` with exact dates and per-engine returns."""
    worst_idx = port_ret.nsmallest(n).index
    rows: list[dict] = []
    for dt in worst_idx:
        dt_str = str(dt.date()) if hasattr(dt, "date") else str(dt)
        eng = {col: round(float(df.at[dt, col]) * 100.0, 2) for col in engine_cols}
        n_red = sum(float(df.at[dt, col]) < 0.0 for col in engine_cols)
        rows.append(
            {
                "date": dt_str,
                "portfolio_ret_pct": round(float(port_ret.at[dt]) * 100.0, 2),
                "engines_red": int(n_red),
                "engine_returns_pct": eng,
            }
        )
    return rows


def portfolio_drawdown_episodes(
    df: pd.DataFrame,
    port_ret: pd.Series,
    engine_cols: list[str],
    n: int = 5,
) -> list[dict]:
    """Return top-N deepest portfolio drawdown episodes with concurrent engine drawdowns."""
    eq = (1.0 + port_ret.fillna(0.0)).cumprod()
    dd = eq / eq.cummax() - 1.0
    eng_dds = pd.DataFrame(
        {col: (1.0 + df[col]).cumprod() / (1.0 + df[col]).cumprod().cummax() - 1.0 for col in engine_cols},
        index=df.index,
    )

    in_dd = dd < 0.0
    episodes: list[tuple[float, pd.Timestamp, pd.Timestamp, pd.Timestamp | None, int]] = []
    idx = dd.index
    i = 0
    while i < len(dd):
        if bool(in_dd.iloc[i]):
            peak_dt = idx[i - 1] if i > 0 else idx[i]
            j = i
            while j < len(dd) and bool(in_dd.iloc[j]):
                j += 1
            sub = dd.iloc[i:j]
            trough_dt = sub.idxmin()
            trough_val = float(sub.min())
            rec_dt = idx[j] if j < len(dd) else None
            episodes.append((trough_val, peak_dt, trough_dt, rec_dt, j - i))
            i = j
        else:
            i += 1

    episodes.sort(key=lambda item: item[0])
    out: list[dict] = []
    for dd_val, peak_dt, trough_dt, rec_dt, dur in episodes[:n]:
        # Cumulative return of each engine over (peak_dt, trough_dt]
        window = df.loc[(df.index > peak_dt) & (df.index <= trough_dt), engine_cols]
        if window.empty:
            window = df.loc[[trough_dt], engine_cols]
        cum_ret = (1.0 + window).prod() - 1.0
        out.append(
            {
                "peak_date": str(peak_dt.date()),
                "trough_date": str(trough_dt.date()),
                "recovery_date": str(rec_dt.date()) if rec_dt is not None else "UNRECOVERED",
                "duration_days": int(dur),
                "max_dd_pct": round(dd_val * 100.0, 2),
                "engine_dd_at_trough_pct": {col: round(float(eng_dds.at[trough_dt, col]) * 100.0, 2) for col in engine_cols},
                "engine_cum_ret_peak_to_trough_pct": {col: round(float(cum_ret[col]) * 100.0, 2) for col in engine_cols},
            }
        )
    return out


def simultaneous_drawdown_episodes(
    df: pd.DataFrame,
    engine_cols: list[str],
    n: int = 5,
    dd_thresh: float = 0.0,
) -> list[dict]:
    """Identify top-N contiguous windows where ALL engines are simultaneously underwater.

    Ranked by ``min(|dd_i|)`` across engines on the worst joint underwater day.
    """
    eng_dds = pd.DataFrame(
        {col: (1.0 + df[col]).cumprod() / (1.0 + df[col]).cumprod().cummax() - 1.0 for col in engine_cols},
        index=df.index,
    )
    all_under = (eng_dds < dd_thresh).all(axis=1)
    idx = eng_dds.index
    episodes: list[tuple[float, pd.Timestamp, pd.Timestamp, pd.Timestamp, int]] = []
    i = 0
    while i < len(all_under):
        if bool(all_under.iloc[i]):
            j = i
            while j < len(all_under) and bool(all_under.iloc[j]):
                j += 1
            sub = eng_dds.iloc[i:j]
            # Most severe joint day: least-negative engine DD is deepest
            worst_joint_dt = sub.max(axis=1).idxmin()
            joint_floor_dd = float(sub.loc[worst_joint_dt].max())  # negative value
            episodes.append((joint_floor_dd, idx[i], worst_joint_dt, idx[j - 1], j - i))
            i = j
        else:
            i += 1

    episodes.sort(key=lambda item: item[0])
    out: list[dict] = []
    for joint_floor_dd, start_dt, worst_dt, end_dt, dur in episodes[:n]:
        dd_row = eng_dds.loc[worst_dt]
        out.append(
            {
                "start_date": str(start_dt.date()),
                "worst_joint_date": str(worst_dt.date()),
                "end_date": str(end_dt.date()),
                "duration_days": int(dur),
                "min_engine_dd_pct": round(joint_floor_dd * 100.0, 2),
                "mean_engine_dd_pct": round(float(dd_row.mean()) * 100.0, 2),
                "engine_dd_at_worst_joint_pct": {col: round(float(dd_row[col]) * 100.0, 2) for col in engine_cols},
            }
        )
    return out


def build_portfolio_definitions(df: pd.DataFrame) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Define canonical portfolio configurations + Inverse-CVaR_95 tail-risk-parity weights."""
    trp_all7_w = compute_inverse_cvar_weights(df[["H", "XSM_ALL7", "NL_VT20"]], confidence=0.95)
    trp_sun_w = compute_inverse_cvar_weights(df[["H", "XSM_SUN", "NL_VT20"]], confidence=0.95)

    configs: dict[str, dict[str, float]] = {
        # Core 3-Engine ALL7 configurations
        "1x_SPLIT_50_25_25": {"H": 0.50, "XSM_ALL7": 0.25, "NL_VT20": 0.25},
        "1x_EQUAL_33": {"H": 1.0 / 3.0, "XSM_ALL7": 1.0 / 3.0, "NL_VT20": 1.0 / 3.0},
        "1x_TAIL_RISK_PARITY_ALL7": trp_all7_w,
        "1.5x_STACK": {"H": 0.50, "XSM_ALL7": 0.50, "NL_VT20": 0.50},
        "2.0x_STACK (1H+0.5X+0.5N)": {"H": 1.00, "XSM_ALL7": 0.50, "NL_VT20": 0.50},
        "2.5x_STACK (1H+0.5X+1N)": {"H": 1.00, "XSM_ALL7": 0.50, "NL_VT20": 1.00},
        "2.0x_TAIL_RISK_PARITY_ALL7": {k: 2.0 * v for k, v in trp_all7_w.items()},
        # Small-capital & Sunday XSM configurations
        "1x_H_XSM_SUN_50_50": {"H": 0.50, "XSM_SUN": 0.50},
        "1x_H_XSM_SUN_67_33": {"H": 2.0 / 3.0, "XSM_SUN": 1.0 / 3.0},
        "1.5x_H+0.5XSM_SUN": {"H": 1.00, "XSM_SUN": 0.50},
        "2.0x_H+1XSM_SUN": {"H": 1.00, "XSM_SUN": 1.00},
        "1x_SPLIT_50_25_25_SUN": {"H": 0.50, "XSM_SUN": 0.25, "NL_VT20": 0.25},
        "1x_EQUAL_33_SUN": {"H": 1.0 / 3.0, "XSM_SUN": 1.0 / 3.0, "NL_VT20": 1.0 / 3.0},
        "1x_TAIL_RISK_PARITY_SUN": trp_sun_w,
        "2.0x_STACK_SUN (1H+0.5X+0.5N)": {"H": 1.00, "XSM_SUN": 0.50, "NL_VT20": 0.50},
        "2.5x_STACK_SUN (1H+0.5X+1N)": {"H": 1.00, "XSM_SUN": 0.50, "NL_VT20": 1.00},
        # Diagnostic contrast: Uncapped NL_TP50_BASE vs VT20
        "2.5x_STACK_NL_BASE (1H+0.5X+1N_BASE)": {"H": 1.00, "XSM_ALL7": 0.50, "NL_BASE": 1.00},
    }
    trp_meta = {
        "ALL7_triplet": trp_all7_w,
        "SUN_triplet": trp_sun_w,
    }
    return configs, trp_meta


def run_audit(
    out_dir: Path = DEFAULT_OUT_DIR,
    mmr: float = DEFAULT_MMR,
    wick_mults: tuple[float, ...] = DEFAULT_WICK_MULTS,
) -> dict:
    """Run full Pillar 1C & Pillar 4 simulation and save JSON + Markdown reports."""
    df = load_engine_returns()
    configs, trp_meta = build_portfolio_definitions(df)

    # 1) Standalone engines
    standalone: dict[str, dict] = {}
    for leg in df.columns:
        gp = ENGINE_GROSS_PROFILES[leg]
        st = simulate_portfolio_stress(
            df[leg],
            avg_gross_mult=gp["avg"],
            peak_gross_mult=gp["peak"],
            mmr=mmr,
            wick_mults=wick_mults,
        )
        safe = compute_max_safe_scale(
            df[leg],
            base_avg_gross=gp["avg"],
            base_peak_gross=gp["peak"],
            base_total_weight=1.0,
            mmr=mmr,
        )
        standalone[leg] = {**st, "gross_profile": gp, "max_safe": safe}

    # 2) Tail correlation & co-crash analysis
    ref_all7 = {
        "1x_EQUAL_33 (and 1.5x_STACK)": {"H": 1.0 / 3.0, "XSM_ALL7": 1.0 / 3.0, "NL_VT20": 1.0 / 3.0},
        "2.0x_STACK (and 1x_SPLIT_50_25_25)": {"H": 1.00, "XSM_ALL7": 0.50, "NL_VT20": 0.50},
        "2.5x_STACK (1H+0.5X+1N)": {"H": 1.00, "XSM_ALL7": 0.50, "NL_VT20": 1.00},
    }
    ref_sun = {
        "1x_EQUAL_33_SUN": {"H": 1.0 / 3.0, "XSM_SUN": 1.0 / 3.0, "NL_VT20": 1.0 / 3.0},
        "2.0x_STACK_SUN (1H+0.5X+0.5N)": {"H": 1.00, "XSM_SUN": 0.50, "NL_VT20": 0.50},
    }

    tail_all7 = tail_correlation_analysis(df, ["H", "XSM_ALL7", "NL_VT20"], ref_all7)
    tail_sun = tail_correlation_analysis(df, ["H", "XSM_SUN", "NL_VT20"], ref_sun)
    full_corr_all5 = df.corr().round(4).to_dict()

    ew33_ret = portfolio_return_series(df, configs["1x_EQUAL_33"])
    stack2_ret = portfolio_return_series(df, configs["2.0x_STACK (1H+0.5X+0.5N)"])
    stack25_ret = portfolio_return_series(df, configs["2.5x_STACK (1H+0.5X+1N)"])

    worst_days = {
        "1x_EQUAL_33": worst_single_days(df, ew33_ret, ["H", "XSM_ALL7", "NL_VT20", "XSM_SUN", "NL_BASE"], n=10),
        "2.0x_STACK (1H+0.5X+0.5N)": worst_single_days(df, stack2_ret, ["H", "XSM_ALL7", "NL_VT20", "XSM_SUN", "NL_BASE"], n=10),
        "2.5x_STACK (1H+0.5X+1N)": worst_single_days(df, stack25_ret, ["H", "XSM_ALL7", "NL_VT20"], n=10),
    }

    dd_episodes = {
        "portfolio_1x_EQUAL_33": portfolio_drawdown_episodes(df, ew33_ret, ["H", "XSM_ALL7", "NL_VT20"], n=5),
        "portfolio_2.0x_STACK": portfolio_drawdown_episodes(df, stack2_ret, ["H", "XSM_ALL7", "NL_VT20"], n=5),
        "simultaneous_3of3_underwater_all7": simultaneous_drawdown_episodes(df, ["H", "XSM_ALL7", "NL_VT20"], n=5),
        "simultaneous_3of3_underwater_sun": simultaneous_drawdown_episodes(df, ["H", "XSM_SUN", "NL_VT20"], n=5),
    }

    # 3) Portfolio stress simulations
    portfolios_out: dict[str, dict] = {}
    for name, weights in configs.items():
        ret = portfolio_return_series(df, weights)
        gm = portfolio_gross_multipliers(weights)
        st = simulate_portfolio_stress(
            ret,
            avg_gross_mult=gm["avg_gross"],
            peak_gross_mult=gm["peak_gross"],
            mmr=mmr,
            wick_mults=wick_mults,
        )
        safe = compute_max_safe_scale(
            ret,
            base_avg_gross=gm["avg_gross"],
            base_peak_gross=gm["peak_gross"],
            base_total_weight=gm["total_weight"],
            mmr=mmr,
        )
        portfolios_out[name] = {
            "weights": {k: round(float(v), 4) for k, v in weights.items()},
            "total_weight": round(gm["total_weight"], 3),
            **st,
            "max_safe": safe,
        }

    # 4) Tail-Risk-Parity comparison block
    tail_risk_parity = {
        "ALL7_triplet": {
            "weights": {k: round(v, 4) for k, v in trp_meta["ALL7_triplet"].items()},
            "leg_cvar_95_pct": {k: standalone[k]["cvar_95_pct"] for k in ("H", "XSM_ALL7", "NL_VT20")},
            "comparison": {
                k: {
                    "cagr_pct": portfolios_out[k]["cagr_pct"],
                    "sharpe": portfolios_out[k]["sharpe"],
                    "max_dd_pct": portfolios_out[k]["max_dd_pct"],
                    "ulcer": portfolios_out[k]["ulcer"],
                    "cvar_95_pct": portfolios_out[k]["cvar_95_pct"],
                    "cvar_99_pct": portfolios_out[k]["cvar_99_pct"],
                    "worst_day_pct": portfolios_out[k]["worst_day_pct"],
                    "peak_gross_notional": portfolios_out[k]["peak_gross_notional"],
                    "worst_buf_wick2_pct": portfolios_out[k]["wick_stress"]["wick_2.0x"]["worst_intraday_buffer_pct"],
                    "max_safe_total_weight": portfolios_out[k]["max_safe"]["max_safe_total_weight"],
                }
                for k in ("1x_SPLIT_50_25_25", "1x_EQUAL_33", "1x_TAIL_RISK_PARITY_ALL7")
            },
        },
        "SUN_triplet": {
            "weights": {k: round(v, 4) for k, v in trp_meta["SUN_triplet"].items()},
            "leg_cvar_95_pct": {k: standalone[k]["cvar_95_pct"] for k in ("H", "XSM_SUN", "NL_VT20")},
            "comparison": {
                k: {
                    "cagr_pct": portfolios_out[k]["cagr_pct"],
                    "sharpe": portfolios_out[k]["sharpe"],
                    "max_dd_pct": portfolios_out[k]["max_dd_pct"],
                    "ulcer": portfolios_out[k]["ulcer"],
                    "cvar_95_pct": portfolios_out[k]["cvar_95_pct"],
                    "cvar_99_pct": portfolios_out[k]["cvar_99_pct"],
                    "worst_day_pct": portfolios_out[k]["worst_day_pct"],
                    "peak_gross_notional": portfolios_out[k]["peak_gross_notional"],
                    "worst_buf_wick2_pct": portfolios_out[k]["wick_stress"]["wick_2.0x"]["worst_intraday_buffer_pct"],
                    "max_safe_total_weight": portfolios_out[k]["max_safe"]["max_safe_total_weight"],
                }
                for k in ("1x_SPLIT_50_25_25_SUN", "1x_EQUAL_33_SUN", "1x_TAIL_RISK_PARITY_SUN")
            },
        },
    }

    report = {
        "schema_version": "cross_margin_stress_v1",
        "period": {
            "start": str(df.index[0].date()),
            "end": str(df.index[-1].date()),
            "days": int(len(df)),
        },
        "assumptions": {
            "mmr": mmr,
            "margin_call_mult": DEFAULT_MC_MULT,
            "wick_mults": list(wick_mults),
            "max_safe_dd_limit_pct": MAX_SAFE_DD_LIMIT * 100.0,
            "engine_gross_profiles": ENGINE_GROSS_PROFILES,
            "sources": {
                "H": str(F1_DAILY_CSV.relative_to(ROOT)).replace("\\", "/"),
                "XSM": str(XSM_DAILY_CSV.relative_to(ROOT)).replace("\\", "/"),
                "NL": str(NL_DAILY_CSV.relative_to(ROOT)).replace("\\", "/"),
            },
        },
        "standalone_engines": standalone,
        "tail_correlation_and_cocrash": {
            "full_corr_all5": full_corr_all5,
            "all7_triplet": tail_all7,
            "sun_triplet": tail_sun,
            "worst_10_single_days": worst_days,
            "top_5_drawdown_episodes": dd_episodes,
        },
        "portfolios": portfolios_out,
        "tail_risk_parity": tail_risk_parity,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "cross_margin_stress.json"
    md_path = out_dir / "cross_margin_stress.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return report


def _fmt_corr_table(corr_dict: dict[str, dict[str, float]], cols: list[str]) -> list[str]:
    header = "| Engine | " + " | ".join(f"`{c}`" for c in cols) + " |"
    sep = "|---|" + "|".join(["---:"] * len(cols)) + "|"
    lines = [header, sep]
    for r in cols:
        vals = " | ".join(f"{corr_dict[r][c]:+.3f}" for c in cols)
        lines.append(f"| `{r}` | {vals} |")
    return lines


def render_markdown(report: dict) -> str:
    """Format full cross-margin, tail-correlation & tail-risk-parity report in Markdown."""
    p = report["period"]
    tc = report["tail_correlation_and_cocrash"]
    all7 = tc["all7_triplet"]
    sun = tc["sun_triplet"]

    lines: list[str] = [
        "# Binance USD-M Cross-Margin, Tail-Correlation & Liquidation Stress Audit",
        "",
        f"- **Sample:** `{p['start']} .. {p['end']}` (`{p['days']}` daily bars)",
        f"- **Binance Cross-Margin Model:** `mmr = {report['assumptions']['mmr']:.2f}` (conservative altcoin tier), Margin Call `< 1.5 * MM`, Liquidation `<= 1.0 * MM`, intraday wick multipliers `1.5x` & `2.0x` of daily loss.",
        "- **Two-Sided Gross Notional per `1.0x` Weight:** `H` (`1.2x` avg / `2.0x` peak), `XSM` (`1.0x` avg & peak), `NL_VT20` (`0.8x` avg / `2.0x` peak), `NL_BASE` (`1.0x` avg / `2.0x` peak).",
        "",
        "---",
        "",
        "## 1. Standalone Engine Risk Cards",
        "",
        "| Engine | CAGR | Sharpe | MaxDD | Ulcer | `CVaR_95` | `CVaR_99` | Worst Day | Avg/Peak Gross | Worst Buf (`2.0x` Wick) | MC / Liq (`2.0x`) | Max Safe Scale |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|",
    ]
    for leg, st in report["standalone_engines"].items():
        w2 = st["wick_stress"]["wick_2.0x"]
        mc_liq = f"{'YES' if w2['margin_call_occurred'] else 'NO'} / {'YES' if w2['liquidation_occurred'] else 'NO'}"
        lines.append(
            f"| `{leg}` | `{st['cagr_pct']:+.1f}%` | `{st['sharpe']:.2f}` | `{st['max_dd_pct']:.2f}%` | `{st['ulcer']:.2f}` | "
            f"`{st['cvar_95_pct']:.2f}%` | `{st['cvar_99_pct']:.2f}%` | `{st['worst_day_pct']:.2f}%` | "
            f"`{st['avg_gross_notional']:.1f}x / {st['peak_gross_notional']:.1f}x` | `{w2['worst_intraday_buffer_pct']:.1f}%` | "
            f"{mc_liq} | `{st['max_safe']['max_safe_scale_mult']:.2f}x` (`{st['max_safe']['binding_constraint']}`) |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Tail-Correlation & Co-Crash Analysis (`2022-03-01 .. 2026-10-14`)",
        "",
        f"### 2A. Full-Sample Correlation (`Effective Bets = {all7['effective_bets_full']:.2f} / 3.00` for ALL7, `{sun['effective_bets_full']:.2f} / 3.00` for SUN)",
        "",
    ]
    lines += _fmt_corr_table(tc["full_corr_all5"], ["H", "XSM_ALL7", "XSM_SUN", "NL_VT20", "NL_BASE"])

    lines += [
        "",
        "### 2B. Tail-5% Conditioning (`85 / 1,688` Worst Portfolio Days) & Co-Red Probabilities",
        "",
        "> *Statistical note:* Conditioning directly on a linear sum `w^T r <= q_5%` induces negative truncation correlation among components (e.g. when one leg drops sharply, the others need smaller drops to fall inside the joint 5% tail). To distinguish conditioning bias from genuine contagion, we report **both** portfolio Tail-5% correlations / co-red counts AND **single-engine Tail-5% co-exceedance** (`P(col <= q5 | row <= q5)` vs `0.05` independent baseline).",
        "",
        "| Regime / Portfolio | Days | `P(>=2 engines red)` | `P(3/3 engines red)` | `P(>=2 < -1%)` | `P(3/3 < -1%)` | Pairwise Corr `(H,X) / (H,N) / (X,N)` |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    base_u = all7["baseline_unconditional"]
    fc = all7["full_corr"]
    lines.append(
        f"| **Unconditional Full Sample (`ALL7`)** | `{base_u['days']}` | `{base_u['p_ge2_red']*100:.1f}%` (`{base_u['count_ge2_red']}`) | "
        f"`{base_u['p_3of3_red']*100:.1f}%` (`{base_u['count_3of3_red']}`) | — | — | "
        f"`{fc['H']['XSM_ALL7']:+.3f} / {fc['H']['NL_VT20']:+.3f} / {fc['XSM_ALL7']['NL_VT20']:+.3f}` |"
    )
    for p_name, pt in all7["portfolio_tail_5pct"].items():
        c = pt["tail_corr"]
        lines.append(
            f"| `{p_name}` Tail-5% (`<= {pt['tail_threshold_pct']:.2f}%`) | `{pt['tail_days']}` | "
            f"**`{pt['p_ge2_red']*100:.1f}%`** (`{pt['count_ge2_red']}`) | **`{pt['p_3of3_red']*100:.1f}%`** (`{pt['count_3of3_red']}`) | "
            f"`{pt['p_ge2_lt_neg1pct']*100:.1f}%` | `{pt['p_3of3_lt_neg1pct']*100:.1f}%` | "
            f"`{c['H']['XSM_ALL7']:+.3f} / {c['H']['NL_VT20']:+.3f} / {c['XSM_ALL7']['NL_VT20']:+.3f}` |"
        )
    for p_name, pt in sun["portfolio_tail_5pct"].items():
        c = pt["tail_corr"]
        lines.append(
            f"| `{p_name}` Tail-5% (`<= {pt['tail_threshold_pct']:.2f}%`) | `{pt['tail_days']}` | "
            f"**`{pt['p_ge2_red']*100:.1f}%`** (`{pt['count_ge2_red']}`) | **`{pt['p_3of3_red']*100:.1f}%`** (`{pt['count_3of3_red']}`) | "
            f"`{pt['p_ge2_lt_neg1pct']*100:.1f}%` | `{pt['p_3of3_lt_neg1pct']*100:.1f}%` | "
            f"`{c['H']['XSM_SUN']:+.3f} / {c['H']['NL_VT20']:+.3f} / {c['XSM_SUN']['NL_VT20']:+.3f}` |"
        )

    lines += [
        "",
        "### 2C. Single-Engine Tail-5% Co-Exceedance (`P(col <= q5 | row <= q5)`, random = `0.050`)",
        "",
    ]
    lines += _fmt_corr_table(all7["single_engine_tail_5pct_co_exceedance"], ["H", "XSM_ALL7", "NL_VT20"])

    lines += [
        "",
        "### 2D. Top 10 Worst Single Days (`2.0x_STACK` & `1x_EQUAL_33`)",
        "",
        "| Rank | `2.0x_STACK` Date | Port Ret | `H` | `XSM_ALL7` | `NL_VT20` | `1x_EQUAL_33` Date | Port Ret | `H` | `XSM_ALL7` | `NL_VT20` |",
        "|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    w_stk = tc["worst_10_single_days"]["2.0x_STACK (1H+0.5X+0.5N)"]
    w_eq = tc["worst_10_single_days"]["1x_EQUAL_33"]
    for i in range(10):
        a, b = w_stk[i], w_eq[i]
        ae, be = a["engine_returns_pct"], b["engine_returns_pct"]
        lines.append(
            f"| `{i+1}` | `{a['date']}` | **{a['portfolio_ret_pct']:+.2f}%** | `{ae['H']:+.2f}%` | `{ae['XSM_ALL7']:+.2f}%` | `{ae['NL_VT20']:+.2f}%` | "
            f"`{b['date']}` | **{b['portfolio_ret_pct']:+.2f}%** | `{be['H']:+.2f}%` | `{be['XSM_ALL7']:+.2f}%` | `{be['NL_VT20']:+.2f}%` |"
        )

    lines += [
        "",
        "### 2E. Top 5 Simultaneous Drawdown Episodes",
        "",
        "**All 3 Engines Simultaneously Underwater (`dd_i < 0` on every leg, ranked by `min |dd_i|` on worst joint day):**",
        "",
        "| Rank | Window | Worst Joint Date | Dur | Min Engine DD | Mean Engine DD | `H` DD | `XSM_ALL7` DD | `NL_VT20` DD |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, ep in enumerate(tc["top_5_drawdown_episodes"]["simultaneous_3of3_underwater_all7"], 1):
        d = ep["engine_dd_at_worst_joint_pct"]
        lines.append(
            f"| `{i}` | `{ep['start_date']} .. {ep['end_date']}` | `{ep['worst_joint_date']}` | `{ep['duration_days']}d` | "
            f"**`{ep['min_engine_dd_pct']:.2f}%`** | `{ep['mean_engine_dd_pct']:.2f}%` | `{d['H']:.2f}%` | `{d['XSM_ALL7']:.2f}%` | `{d['NL_VT20']:.2f}%` |"
        )

    lines += [
        "",
        "**Top 5 Deepest `2.0x_STACK (1H+0.5X+0.5N)` Portfolio Drawdowns:**",
        "",
        "| Rank | Peak -> Trough -> Recovery | Dur | `2.0x_STACK` MaxDD | `H` DD @ Trough | `XSM_ALL7` DD @ Trough | `NL_VT20` DD @ Trough |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for i, ep in enumerate(tc["top_5_drawdown_episodes"]["portfolio_2.0x_STACK"], 1):
        d = ep["engine_dd_at_trough_pct"]
        lines.append(
            f"| `{i}` | `{ep['peak_date']} -> {ep['trough_date']} -> {ep['recovery_date']}` | `{ep['duration_days']}d` | "
            f"**`{ep['max_dd_pct']:.2f}%`** | `{d['H']:.2f}%` | `{d['XSM_ALL7']:.2f}%` | `{d['NL_VT20']:.2f}%` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Binance Cross-Margin & Intraday Liquidation Stress Scorecard",
        "",
        "| Configuration | TotW | CAGR | Sharpe | MaxDD | Ulcer | `CVaR_95` | `CVaR_99` | Worst Day | Peak Gross | Buf (`1.5x` Wick) | Buf (`2.0x` Wick) | MC / Liq (`2.0x`) | Max Safe Scale (TotW / PeakG / Bind) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for name, pf in report["portfolios"].items():
        w15 = pf["wick_stress"]["wick_1.5x"]
        w20 = pf["wick_stress"]["wick_2.0x"]
        ms = pf["max_safe"]
        mc_liq = f"{'YES' if w20['margin_call_occurred'] else 'NO'} / {'YES' if w20['liquidation_occurred'] else 'NO'}"
        lines.append(
            f"| `{name}` | `{pf['total_weight']:.2f}x` | `{pf['cagr_pct']:+.1f}%` | **{pf['sharpe']:.2f}** | `{pf['max_dd_pct']:.2f}%` | `{pf['ulcer']:.2f}` | "
            f"`{pf['cvar_95_pct']:.2f}%` | `{pf['cvar_99_pct']:.2f}%` | `{pf['worst_day_pct']:.2f}%` | `{pf['peak_gross_notional']:.2f}x` | "
            f"`{w15['worst_intraday_buffer_pct']:.1f}%` | `{w20['worst_intraday_buffer_pct']:.1f}%` | {mc_liq} | "
            f"`{ms['max_safe_scale_mult']:.2f}x` (`{ms['max_safe_total_weight']:.2f}x` / `{ms['max_safe_peak_gross']:.2f}x` / `{ms['binding_constraint']}`) |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Tail-Risk-Parity (Inverse-`CVaR_95` Weighted) vs Equal-Weight & `50/25/25`",
        "",
    ]
    for label, block in (("ALL7 Triplet (`H`, `XSM_ALL7`, `NL_VT20`)", report["tail_risk_parity"]["ALL7_triplet"]),
                         ("SUN Triplet (`H`, `XSM_SUN`, `NL_VT20`)", report["tail_risk_parity"]["SUN_triplet"])):
        w_str = ", ".join(f"`{k}`: **{v*100:.1f}%**" for k, v in block["weights"].items())
        c_str = ", ".join(f"`{k}`: `{v:.2f}%`" for k, v in block["leg_cvar_95_pct"].items())
        lines += [
            f"### {label}",
            f"- **Leg `CVaR_95`:** {c_str}",
            f"- **Inverse-`CVaR_95` Weights (`sum = 1.00x`):** {w_str}",
            "",
            "| 1.0x Allocation | CAGR | Sharpe | MaxDD | Ulcer | `CVaR_95` | `CVaR_99` | Worst Day | Peak Gross | Buf (`2.0x` Wick) | Max Safe TotW |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cname, cm in block["comparison"].items():
            lines.append(
                f"| `{cname}` | `{cm['cagr_pct']:+.1f}%` | **{cm['sharpe']:.3f}** | `{cm['max_dd_pct']:.2f}%` | `{cm['ulcer']:.2f}` | "
                f"`{cm['cvar_95_pct']:.2f}%` | `{cm['cvar_99_pct']:.2f}%` | `{cm['worst_day_pct']:.2f}%` | `{cm['peak_gross_notional']:.2f}x` | "
                f"`{cm['worst_buf_wick2_pct']:.1f}%` | `{cm['max_safe_total_weight']:.2f}x` |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Binance USD-M Cross-Margin & Tail-Correlation Stress Simulator")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--mmr", type=float, default=DEFAULT_MMR)
    args = ap.parse_args()

    report = run_audit(out_dir=Path(args.out_dir), mmr=args.mmr)
    summary = {
        "period": report["period"],
        "trp_all7_weights": report["tail_risk_parity"]["ALL7_triplet"]["weights"],
        "trp_sun_weights": report["tail_risk_parity"]["SUN_triplet"]["weights"],
        "portfolios": {
            k: {
                "cagr_pct": v["cagr_pct"],
                "sharpe": v["sharpe"],
                "max_dd_pct": v["max_dd_pct"],
                "cvar_95_pct": v["cvar_95_pct"],
                "cvar_99_pct": v["cvar_99_pct"],
                "peak_gross": v["peak_gross_notional"],
                "buf_2x": v["wick_stress"]["wick_2.0x"]["worst_intraday_buffer_pct"],
                "mc_2x": v["wick_stress"]["wick_2.0x"]["margin_call_occurred"],
                "liq_2x": v["wick_stress"]["wick_2.0x"]["liquidation_occurred"],
                "max_safe_scale": v["max_safe"]["max_safe_scale_mult"],
                "max_safe_totW": v["max_safe"]["max_safe_total_weight"],
            }
            for k, v in report["portfolios"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
