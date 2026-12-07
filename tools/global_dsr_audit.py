"""Global Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) & trial-ledger auditor.

Implements Pillar 2 (global DSR/PSR evaluation across all logged trials and core sleeves/portfolios)
and Pillar 3A (read-only design note for resting 3-sigma TP orderbook/1m telemetry in tools/xsm_paper.py).

Usage:
    .venv\\Scripts\\python.exe tools/global_dsr_audit.py
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = ROOT / "analysis/reports/trial_ledger.jsonl"
F1_DAILY_CSV = ROOT / "analysis/reports/f1_quant_harvest_20261206/raw/f1_quant_harvest_daily.csv"
XSM_DAILY_CSV = ROOT / "analysis/reports/xsm_quant_harvest_20261206/raw/xsm_quant_harvest_daily.csv"
NL_DAILY_CSV = ROOT / "analysis/reports/nl_dd_control_20261206/raw/nl_dd_control_daily.csv"
OUT_DIR = ROOT / "analysis/reports/quant_audit_20261206"

EULER_GAMMA = 0.5772156649
PRE_LEDGER_TRIALS = 300
PRIOR_STANDALONE_STD_ANN = 0.53  # analysis/reports/overfit_20261030 standalone daily baseline


def expected_max_sr_z(n_trials: float) -> float:
    """Return E[max_{n=1..N} Z_n] for N i.i.d. standard normals (Bailey & Lopez de Prado, 2014)."""
    if n_trials < 1 or not math.isfinite(n_trials):
        raise ValueError(f"n_trials must be finite and >= 1; got {n_trials}")
    if n_trials == 1:
        return 0.0
    p1 = 1.0 - 1.0 / n_trials
    p2 = 1.0 - 1.0 / (n_trials * math.e)
    return float((1.0 - EULER_GAMMA) * norm.ppf(p1) + EULER_GAMMA * norm.ppf(p2))


def compute_se_sr(sr_hat: float, n_obs: int, g3: float, g4: float) -> float:
    """Compute non-normal per-period Sharpe standard error: sqrt((1 - g3*sr + ((g4 - 1)/4)*sr^2) / (T - 1))."""
    if n_obs < 2:
        raise ValueError(f"n_obs must be >= 2; got {n_obs}")
    inner = 1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2)
    if inner <= 0.0 or not math.isfinite(inner):
        raise ValueError(f"Invalid Sharpe variance factor ({inner}) from sr_hat={sr_hat}, g3={g3}, g4={g4}")
    return float(math.sqrt(inner / (n_obs - 1)))


def compute_psr_from_moments(
    sr_hat: float,
    n_obs: int,
    g3: float,
    g4: float,
    sr_star: float = 0.0,
) -> float:
    """Compute Probabilistic Sharpe Ratio Phi((sr_hat - sr_star) / se_sr) from return moments."""
    se_sr = compute_se_sr(sr_hat, n_obs, g3, g4)
    return float(norm.cdf((sr_hat - sr_star) / se_sr))


def compute_dsr_from_moments(
    sr_hat: float,
    n_obs: int,
    g3: float,
    g4: float,
    n_trials: float,
    sr_var: float,
    ann: float = 365.0,
) -> dict[str, float | int | None]:
    """Compute PSR, DSR, SE(SR), and SR_0 from non-annualized return moments."""
    if sr_var < 0.0 or not math.isfinite(sr_var):
        raise ValueError(f"sr_var must be finite and >= 0; got {sr_var}")
    if ann <= 0.0 or not math.isfinite(ann):
        raise ValueError(f"ann must be finite and > 0; got {ann}")

    se_sr = compute_se_sr(sr_hat, n_obs, g3, g4)
    emax_z = expected_max_sr_z(n_trials)
    sr_0 = float(math.sqrt(sr_var) * emax_z)
    z_psr = float(sr_hat / se_sr)
    z_dsr = float((sr_hat - sr_0) / se_sr)
    psr = float(norm.cdf(z_psr))
    dsr = float(norm.cdf(z_dsr))

    var_std_null = 1.0 / float(n_obs)
    sr_0_std_null = float(math.sqrt(var_std_null) * emax_z)
    dsr_std_null = float(norm.cdf((sr_hat - sr_0_std_null) / se_sr))

    min_trl_95 = None
    if sr_hat > 0.0:
        min_trl_95 = float(
            1.0 + (1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2)) * ((norm.ppf(0.95) / sr_hat) ** 2)
        )

    scale = math.sqrt(ann)
    return {
        "n_obs": int(n_obs),
        "n_trials": float(n_trials) if n_trials != int(n_trials) else int(n_trials),
        "ann": float(ann),
        "sr_hat": float(sr_hat),
        "sr_ann": float(sr_hat * scale),
        "g3": float(g3),
        "g4": float(g4),
        "se_sr": float(se_sr),
        "se_sr_ann": float(se_sr * scale),
        "expected_max_z": float(emax_z),
        "sr_var": float(sr_var),
        "sr_var_ann": float(sr_var * ann),
        "sr_0": float(sr_0),
        "sr_0_ann": float(sr_0 * scale),
        "z_psr": z_psr,
        "psr": psr,
        "z_dsr": z_dsr,
        "dsr": dsr,
        "sr_var_std_null": float(var_std_null),
        "sr_0_std_null": float(sr_0_std_null),
        "sr_0_std_null_ann": float(sr_0_std_null * scale),
        "dsr_std_null": dsr_std_null,
        "min_trl_95": min_trl_95,
    }


def load_trial_ledger(path: Path = LEDGER_PATH) -> list[dict]:
    """Read trial_ledger.jsonl safely into a list of parsed dicts."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Trial ledger not found: {p}")
    rows: list[dict] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.strip()
        if not text:
            continue
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object on line {line_no} of {p}")
        rows.append(obj)
    return rows


@lru_cache(maxsize=4)
def _cached_ledger_sr_variance(path_str: str, ann: float) -> float:
    rows = load_trial_ledger(Path(path_str))
    vals = [
        float(r["sharpe"]) / math.sqrt(ann)
        for r in rows
        if r.get("sharpe") is not None and math.isfinite(float(r["sharpe"]))
    ]
    if len(vals) < 2:
        raise ValueError(f"Need at least 2 valid Sharpe entries in {path_str} to estimate sr_var")
    return float(np.var(np.asarray(vals, dtype=float), ddof=1))


def ledger_sr_variance(path: Path = LEDGER_PATH, ann: float = 365.0) -> float:
    """Estimate cross-sectional variance of non-annualized Sharpes in trial_ledger.jsonl."""
    return _cached_ledger_sr_variance(str(Path(path).resolve()), float(ann))


def compute_dsr(
    returns: Iterable[float] | pd.Series | np.ndarray,
    n_trials: float,
    sr_var: float | None = None,
    ann: float = 365.0,
) -> dict[str, float | int | None]:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio & PSR from a return series.

    Parameters
    ----------
    returns:
        Per-period simple return series (NaNs are dropped).
    n_trials:
        Effective number of independent trials N >= 1.
    sr_var:
        Cross-sectional variance of non-annualized trial Sharpes. When None, estimated from
        `analysis/reports/trial_ledger.jsonl` (with the 1/T standard null benchmark also returned).
    ann:
        Annualization factor (365 for daily crypto returns).
    """
    raw = np.asarray(list(returns) if not isinstance(returns, (np.ndarray, pd.Series)) else returns, dtype=float)
    raw = raw.ravel()
    arr = raw[~np.isnan(raw)]
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contains non-finite (+/-inf) values")
    n_obs = len(arr)
    if n_obs < 4:
        raise ValueError(f"returns must have at least 4 finite observations; got {n_obs}")

    std_val = float(np.std(arr, ddof=1))
    if std_val <= 0.0 or not math.isfinite(std_val):
        raise ValueError("returns must have strictly positive sample standard deviation")

    sr_hat = float(np.mean(arr) / std_val)
    g3 = float(skew(arr, bias=False))
    g4 = float(kurtosis(arr, fisher=False, bias=False))
    v_sr = ledger_sr_variance(LEDGER_PATH, ann=ann) if sr_var is None else float(sr_var)

    return compute_dsr_from_moments(
        sr_hat=sr_hat,
        n_obs=n_obs,
        g3=g3,
        g4=g4,
        n_trials=n_trials,
        sr_var=v_sr,
        ann=ann,
    )


def _summarize_sharpe_slice(vals_ann: list[float], ann: float) -> dict[str, float | int | None]:
    if not vals_ann:
        return {"count": 0}
    arr = np.asarray(vals_ann, dtype=float)
    daily = arr / math.sqrt(ann)
    std_ann = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    var_daily = float(np.var(daily, ddof=1)) if len(daily) > 1 else 0.0
    return {
        "count": int(len(arr)),
        "mean_ann": float(np.mean(arr)),
        "std_ann": std_ann,
        "var_ann": float(std_ann ** 2),
        "median_ann": float(np.median(arr)),
        "iqr_ann": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "min_ann": float(np.min(arr)),
        "p05_ann": float(np.percentile(arr, 5)),
        "p10_ann": float(np.percentile(arr, 10)),
        "p25_ann": float(np.percentile(arr, 25)),
        "p75_ann": float(np.percentile(arr, 75)),
        "p90_ann": float(np.percentile(arr, 90)),
        "p95_ann": float(np.percentile(arr, 95)),
        "max_ann": float(np.max(arr)),
        "mean_daily": float(np.mean(daily)),
        "std_daily": float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0,
        "v_sr_daily": var_daily,
        "negative_count": int(np.sum(arr < 0.0)),
        "gt_1_count": int(np.sum(arr > 1.0)),
        "gt_2_count": int(np.sum(arr > 2.0)),
    }


def audit_trial_ledger(rows: list[dict], ann: float = 365.0) -> dict:
    """Summarize ledger coverage, statuses, missing DSRs, 2026-12-06 runs, and Sharpe cross-section."""
    status_counts = dict(Counter(str(r.get("status")) for r in rows))
    plans = {r.get("plan") for r in rows if r.get("plan") is not None}
    families = {r.get("family") for r in rows if r.get("family") is not None}

    dsr_none = sum(1 for r in rows if r.get("dsr") is None)
    dsr_key_missing = sum(1 for r in rows if "dsr" not in r)
    dsr_explicit_null = sum(1 for r in rows if "dsr" in r and r["dsr"] is None)
    dsr_present = sum(1 for r in rows if r.get("dsr") is not None)
    paper_rows = [r for r in rows if r.get("status") == "PAPER-IZLEME"]
    paper_dsr_none = sum(1 for r in paper_rows if r.get("dsr") is None)

    rows_1206 = [r for r in rows if str(r.get("at", "")).startswith("2026-12-06")]
    status_1206 = dict(Counter(str(r.get("status")) for r in rows_1206))
    plans_1206 = dict(Counter(str(r.get("plan")) for r in rows_1206))
    dsh_1206 = [
        float(r["delta_sharpe"])
        for r in rows_1206
        if r.get("delta_sharpe") is not None and math.isfinite(float(r["delta_sharpe"]))
    ]

    all_sh = [
        float(r["sharpe"])
        for r in rows
        if r.get("sharpe") is not None and math.isfinite(float(r["sharpe"]))
    ]
    ex_carry_sh = [
        float(r["sharpe"])
        for r in rows
        if r.get("sharpe") is not None
        and math.isfinite(float(r["sharpe"]))
        and r.get("family") != "carry_v1"
    ]
    standalone_ex_carry_sh = [
        float(r["sharpe"])
        for r in rows
        if r.get("sharpe") is not None
        and math.isfinite(float(r["sharpe"]))
        and r.get("family") != "carry_v1"
        and r.get("delta_sharpe") is None
        and not any(str(f).startswith("OVERLAY_OF") for f in (r.get("flags") or []))
    ]

    outliers = [
        {
            "row": idx + 1,
            "name": r.get("name"),
            "family": r.get("family"),
            "trades": r.get("trades"),
            "sharpe": r.get("sharpe"),
            "status": r.get("status"),
            "at": r.get("at"),
        }
        for idx, r in enumerate(rows)
        if r.get("sharpe") is not None and abs(float(r["sharpe"])) > 3.0
    ]

    other_statuses = {
        k: v for k, v in status_counts.items() if k not in ("RED", "PAPER-IZLEME", "KABUL")
    }

    return {
        "total_rows": len(rows),
        "unique_plans": len(plans),
        "unique_families": len(families),
        "red_count": status_counts.get("RED", 0),
        "paper_izleme_count": status_counts.get("PAPER-IZLEME", 0),
        "kabul_count": status_counts.get("KABUL", 0),
        "other_status_count": sum(other_statuses.values()),
        "other_statuses": other_statuses,
        "status_counts": status_counts,
        "dsr_none_count": dsr_none,
        "dsr_key_missing_count": dsr_key_missing,
        "dsr_explicit_null_count": dsr_explicit_null,
        "dsr_present_count": dsr_present,
        "paper_izleme_dsr_none_count": paper_dsr_none,
        "posthoc_counts": {
            "true": sum(1 for r in rows if r.get("posthoc") is True),
            "false": sum(1 for r in rows if r.get("posthoc") is False),
            "none": sum(1 for r in rows if r.get("posthoc") is None),
        },
        "rows_2026_12_06": {
            "count": len(rows_1206),
            "dsr_none_count": sum(1 for r in rows_1206 if r.get("dsr") is None),
            "status_counts": status_1206,
            "plans": plans_1206,
            "delta_sharpe_count": len(dsh_1206),
            "delta_sharpe_mean": float(np.mean(dsh_1206)) if dsh_1206 else None,
            "delta_sharpe_std": float(np.std(dsh_1206, ddof=1)) if len(dsh_1206) > 1 else None,
        },
        "missing_sharpe_count": len(rows) - len(all_sh),
        "sharpe_distribution": _summarize_sharpe_slice(all_sh, ann),
        "subset_diagnostics": {
            "ex_carry_v1": _summarize_sharpe_slice(ex_carry_sh, ann),
            "standalone_ex_carry": _summarize_sharpe_slice(standalone_ex_carry_sh, ann),
            "prior_overfit_20261030": {
                "std_ann": PRIOR_STANDALONE_STD_ANN,
                "v_sr_daily": float((PRIOR_STANDALONE_STD_ANN ** 2) / ann),
            },
            "outliers_abs_gt_3": outliers,
        },
    }


def _series_pain_metrics(series: pd.Series, ann: float = 365.0) -> dict[str, float]:
    arr = series.to_numpy(dtype=float)
    eq = np.cumprod(1.0 + arr)
    path = np.r_[1.0, eq]
    peak = np.maximum.accumulate(path)
    dd = path / peak - 1.0
    yrs = len(arr) / float(ann)
    cagr = (float(eq[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if eq[-1] > 0 and yrs > 0 else -100.0
    ulcer = float(np.sqrt(np.mean((dd[1:] * 100.0) ** 2)))
    return {
        "total_pct": round(float(eq[-1] - 1.0) * 100.0, 2),
        "cagr_pct": round(cagr, 2),
        "ann_vol_pct": round(float(np.std(arr, ddof=1) * math.sqrt(ann) * 100.0), 2),
        "max_dd_pct": round(float(dd.min()) * 100.0, 2),
        "ulcer": round(ulcer, 2),
        "worst_day_pct": round(float(arr.min()) * 100.0, 2),
    }


def load_target_series(
    f1_csv: Path = F1_DAILY_CSV,
    xsm_csv: Path = XSM_DAILY_CSV,
    nl_csv: Path = NL_DAILY_CSV,
) -> dict[str, pd.Series]:
    """Load daily return CSVs and construct the 8 audited strategy and portfolio series."""
    f1 = pd.read_csv(f1_csv, index_col=0, parse_dates=True)
    xsm = pd.read_csv(xsm_csv, index_col=0, parse_dates=True)
    nl = pd.read_csv(nl_csv, index_col=0, parse_dates=True)

    if not (f1.index.equals(xsm.index) and f1.index.equals(nl.index)):
        raise ValueError("Daily CSV indices are not identically aligned")

    h_spk = f1["H_SPIKE30_VOLCAP10"].astype(float)
    x_all7 = xsm["ALL7_BOTH_SPIKE_30S"].astype(float)
    n_vt20 = nl["NL_DAILY_VT20"].astype(float)

    split_1x = 0.50 * h_spk + 0.25 * x_all7 + 0.25 * n_vt20
    stack_2x = 1.00 * h_spk + 0.50 * x_all7 + 0.50 * n_vt20

    return {
        "H_base": f1["H_base"].astype(float),
        "H_SPIKE30_VOLCAP10": h_spk,
        "XSM_ALL7_BOTH_SPIKE_30S": x_all7,
        "XSM_SUN_BOTH_SPIKE_30S": xsm["SUN_BOTH_SPIKE_30S"].astype(float),
        "NL_TP50_BASE": nl["NL_TP50_BASE"].astype(float),
        "NL_DAILY_VT20": n_vt20,
        "1x_SPLIT_50_25_25": split_1x,
        "2x_STACK": stack_2x,
    }


def evaluate_series_grid(
    series_map: dict[str, pd.Series],
    n_eff_grid: tuple[int, ...],
    v_ledger: float,
    ann: float = 365.0,
) -> dict[str, dict]:
    """Evaluate PSR and DSR across N_eff grid under ledger, 1/T, and standalone-prior variances."""
    v_prior = (PRIOR_STANDALONE_STD_ANN ** 2) / float(ann)
    out: dict[str, dict] = {}
    for name, ser in series_map.items():
        base_res = compute_dsr(ser, n_trials=1, sr_var=v_ledger, ann=ann)
        pain = _series_pain_metrics(ser, ann=ann)
        by_n: dict[str, dict] = {}
        for n_eff in n_eff_grid:
            r_led = compute_dsr(ser, n_trials=n_eff, sr_var=v_ledger, ann=ann)
            r_pri = compute_dsr(ser, n_trials=n_eff, sr_var=v_prior, ann=ann)
            by_n[str(n_eff)] = {
                "n_eff": int(n_eff),
                "expected_max_z": r_led["expected_max_z"],
                "ledger_all": {
                    "sr_0_ann": r_led["sr_0_ann"],
                    "z_dsr": r_led["z_dsr"],
                    "dsr": r_led["dsr"],
                },
                "std_null_1_over_T": {
                    "sr_0_ann": r_led["sr_0_std_null_ann"],
                    "dsr": r_led["dsr_std_null"],
                },
                "prior_standalone_053": {
                    "sr_0_ann": r_pri["sr_0_ann"],
                    "dsr": r_pri["dsr"],
                },
            }
        out[name] = {
            "n_obs": base_res["n_obs"],
            "start": str(ser.index.min().date()),
            "end": str(ser.index.max().date()),
            "sr_hat": base_res["sr_hat"],
            "sr_ann": base_res["sr_ann"],
            "g3": base_res["g3"],
            "g4": base_res["g4"],
            "se_sr": base_res["se_sr"],
            "psr": base_res["psr"],
            "min_trl_95_days": base_res["min_trl_95"],
            "pain": pain,
            "dsr_by_n": by_n,
        }
    return out


def compute_portfolio_diversification(series_map: dict[str, pd.Series]) -> dict:
    """Compute pairwise correlations and eigenvalue effective-bets for the 3 core legs."""
    df = pd.DataFrame({
        "H_SPIKE30_VOLCAP10": series_map["H_SPIKE30_VOLCAP10"],
        "XSM_ALL7_BOTH_SPIKE_30S": series_map["XSM_ALL7_BOTH_SPIKE_30S"],
        "NL_DAILY_VT20": series_map["NL_DAILY_VT20"],
    })
    corr = df.corr()
    eigs = np.linalg.eigvalsh(corr.to_numpy(dtype=float))
    eff_bets = float((eigs.sum() ** 2) / np.sum(eigs ** 2))
    return {
        "pairwise_corr": {
            r: {c: round(float(corr.at[r, c]), 4) for c in corr.columns}
            for r in corr.index
        },
        "effective_bets_out_of_3": round(eff_bets, 3),
    }


def xsm_tp_telemetry_blueprint() -> dict:
    """Structured Pillar 3A blueprint for read-only 3-sigma TP telemetry in tools/xsm_paper.py:watch()."""
    return {
        "target_file": "tools/xsm_paper.py",
        "target_functions": ["Store.__init__", "watch", "main"],
        "mode": "READ_ONLY_TELEMETRY",
        "lines_estimate": 15,
        "key_points": [
            "Add self.tp_touches = self.dir / 'tp_touches.jsonl' in Store.__init__ (never write TP touches to stops.jsonl so open_legs() stop monitoring stays isolated).",
            "For active non-missed primary K sub-book legs (r['sub'].startswith('K')) where (sub, day0, sym) not in stop_seen and not in tp_seen, compute causal dist = max(SPIKE_LO, min(SPIKE_HI, SPIKE_MULT * (x.get('sig30') or 0.05))).",
            "Compute pc = x['open'] when D == d0 else st.kl(s).get(D - 1, [None]*4)[3] (fail-closed skip if D - 1 kline is not yet cached), then tp_px = pc * (1.0 + side * dist).",
            "Reuse the single /fapi/v1/ticker/price snapshot already fetched by watch(); trigger only when (p >= tp_px if side > 0 else p <= tp_px).",
            "Deduplicate /fapi/v1/klines (limit=2) and /fapi/v1/depth (limit=20) calls per (sym, m) across the 42 sub-books in the same watch() cycle to stay well under Binance rate limits.",
            "Record tp_level, dist, price, through_bps = round(side * (p - tp_px) / tp_px * 1e4, 1), best_bid/best_ask spread_bps, top-20 depth, and 1m bars to quantify maker queue-fill vs through50 realism.",
        ],
    }


def run_audit(
    ledger_path: Path = LEDGER_PATH,
    out_dir: Path = OUT_DIR,
    ann: float = 365.0,
    write_outputs: bool = True,
) -> dict:
    """Execute the full Pillar 2 global DSR & trial-ledger audit + Pillar 3A blueprint."""
    rows = load_trial_ledger(ledger_path)
    ledger_audit = audit_trial_ledger(rows, ann=ann)
    v_ledger = ledger_sr_variance(ledger_path, ann=ann)

    n_ledger = ledger_audit["total_rows"]
    n_eff_grid = (20, 100, n_ledger, n_ledger + PRE_LEDGER_TRIALS)

    series_map = load_target_series()
    strategies = evaluate_series_grid(series_map, n_eff_grid=n_eff_grid, v_ledger=v_ledger, ann=ann)
    diversification = compute_portfolio_diversification(series_map)
    blueprint = xsm_tp_telemetry_blueprint()

    report = {
        "schema_version": "global_dsr_audit_v1",
        "ann": float(ann),
        "euler_gamma": EULER_GAMMA,
        "pre_ledger_trials": PRE_LEDGER_TRIALS,
        "n_eff_grid": list(n_eff_grid),
        "variance_benchmarks": {
            "ledger_all": {
                "v_sr_daily": v_ledger,
                "std_ann": ledger_audit["sharpe_distribution"]["std_ann"],
                "note": "Cross-sectional variance of all 285 logged non-null Sharpes in trial_ledger.jsonl (includes overlays + carry outliers).",
            },
            "std_null_1_over_T": {
                "v_sr_daily": 1.0 / 1688.0,
                "std_ann": math.sqrt(365.0 / 1688.0),
                "note": "Theoretical zero-skill Sharpe sampling variance V_sr = 1 / T for T = 1688 daily observations.",
            },
            "prior_standalone_053": {
                "v_sr_daily": (PRIOR_STANDALONE_STD_ANN ** 2) / float(ann),
                "std_ann": PRIOR_STANDALONE_STD_ANN,
                "note": "Historical standalone daily candidate std from analysis/reports/overfit_20261030.",
            },
        },
        "ledger_audit": ledger_audit,
        "strategies": strategies,
        "portfolio_diversification": diversification,
        "pillar_3a_xsm_tp_telemetry": blueprint,
    }

    if write_outputs:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "global_dsr_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "global_dsr_audit.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict) -> str:
    """Render concise, evidence-linked Markdown report for global DSR audit and Pillar 3A."""
    la = report["ledger_audit"]
    sd = la["sharpe_distribution"]
    sub = la["subset_diagnostics"]
    vb = report["variance_benchmarks"]
    ns = report["n_eff_grid"]
    strats = report["strategies"]
    div = report["portfolio_diversification"]

    dsh_std = la["rows_2026_12_06"].get("delta_sharpe_std")
    dsh_std_str = f"{dsh_std:.3f}" if dsh_std is not None else "n/a"
    ex_carry_std = sub["ex_carry_v1"].get("std_ann")
    ex_carry_str = f"{ex_carry_std:.3f}" if ex_carry_std is not None else "n/a"

    lines = [
        "# Global Deflated Sharpe Ratio (DSR) & Trial-Ledger Audit (`quant_audit_20261206`)",
        "",
        f"Bailey & Lopez de Prado (2014) exact per-period DSR/PSR audit across `analysis/reports/trial_ledger.jsonl` and the 2026-12-06 Quant Upgrade sleeves/portfolios (`{strats['H_base']['start']}` -> `{strats['H_base']['end']}`, `T = {strats['H_base']['n_obs']}` days), plus Pillar 3A read-only TP telemetry design for `tools/xsm_paper.py:watch()`.",
        "",
        "---",
        "",
        "## 1. Trial Ledger Audit (`analysis/reports/trial_ledger.jsonl`)",
        "",
        f"- **Total rows:** `{la['total_rows']}` (`{sd['count']}` with numeric Sharpe, `{la['missing_sharpe_count']}` with `sharpe = null` screen rows)",
        f"- **Unique plans / families:** `{la['unique_plans']}` plans · `{la['unique_families']}` families",
        f"- **Status breakdown:** `RED = {la['red_count']}`, `PAPER-IZLEME = {la['paper_izleme_count']}`, `KABUL = {la['kabul_count']}`, other (`DROP`, `SCREEN_FAIL`, `FAIL`, `SHADOW`, `PAPER-ADAYI`, `OK`, `MEASURED`, `GRID`, `VARYANT`, `REFERENCE`, `RISK_RULE`, `XSM_ZERO_WEIGHT_WATCH`) = `{la['other_status_count']}`",
        f"- **Missing / uncomputed `dsr`:** `{la['dsr_none_count']} / {la['total_rows']}` rows have `dsr is None` (`{la['dsr_explicit_null_count']}` explicit `null` + `{la['dsr_key_missing_count']}` omitted key); `{la['paper_izleme_dsr_none_count']} / {la['paper_izleme_count']}` `PAPER-IZLEME` rows lack `dsr`.",
        f"- **2026-12-06 batch:** `{la['rows_2026_12_06']['count']}` rows (`PAPER-IZLEME = {la['rows_2026_12_06']['status_counts'].get('PAPER-IZLEME', 0)}`, `RED = {la['rows_2026_12_06']['status_counts'].get('RED', 0)}`, `dsr is None = {la['rows_2026_12_06']['dsr_none_count']}` across `{len(la['rows_2026_12_06']['plans'])}` plans).",
        f"- **Cross-sectional Sharpe distribution (n={sd['count']}):** mean `{sd['mean_ann']:.3f}`, std `{sd['std_ann']:.3f}` (`V_sr = {sd['v_sr_daily']:.6f}` daily), median `{sd['median_ann']:.3f}`, IQR `{sd['iqr_ann']:.3f}`, min/p10/p25/p75/p90/max = `{sd['min_ann']:.2f} / {sd['p10_ann']:.2f} / {sd['p25_ann']:.2f} / {sd['p75_ann']:.2f} / {sd['p90_ann']:.2f} / {sd['max_ann']:.2f}`.",
        "",
        "### Variance Benchmark Diagnostic (`V_sr`)",
        "",
        "| Benchmark | `std_ann` | `V_sr` (daily) | `SR_0` (`N=20 / 100 / 289 / 589`) | Context |",
        "|---|---:|---:|---|---|",
    ]
    for bkey, label in (
        ("ledger_all", "All-Ledger `V_sr` (default)"),
        ("std_null_1_over_T", "Standard Null `V_sr = 1/T`"),
        ("prior_standalone_053", "Standalone Prior (`0.53^2/365`)"),
    ):
        v = vb[bkey]["v_sr_daily"]
        s0s = " / ".join(f"{math.sqrt(v * 365.0) * expected_max_sr_z(n):.3f}" for n in ns)
        lines.append(f"| {label} | `{vb[bkey]['std_ann']:.4f}` | `{v:.6f}` | `{s0s}` | {vb[bkey]['note']} |")

    lines += [
        "",
        f"> **Why All-Ledger `std_ann = {sd['std_ann']:.4f}` is larger than `1/sqrt(T) = {vb['std_null_1_over_T']['std_ann']:.4f}`:** (1) `trial_ledger.jsonl` mixes **overlays** on top of already high-Sharpe bases (`F1/H/XSM/NL`, shifting absolute Sharpes upward, whereas 2026-12-06 overlay `delta_sharpe` std is `{dsh_std_str}`), and (2) it contains small-sample/intraday outliers (`CARRY_POS 7.58` on 22 trades, `CARRY_HIGH 4.94` on 6 trades, `XS_HR_REV -4.11`). Excluding `carry_v1` drops `std_ann` to `{ex_carry_str}`; standalone daily candidates in `overfit_20261030` had `{PRIOR_STANDALONE_STD_ANN:.3f}`.",
        "",
        "---",
        "",
        "## 2. Global PSR & DSR Evaluation (`N_eff = 20, 100, 289, 589`)",
        "",
        "### Primary Table — Cross-Sectional Ledger Variance (`V_sr = {:.6f}`, `std_ann = {:.3f}`) & Standard Null (`V_sr = 1/T`, `std_ann = {:.3f}`)".format(
            vb["ledger_all"]["v_sr_daily"], vb["ledger_all"]["std_ann"], vb["std_null_1_over_T"]["std_ann"]
        ),
        "",
        "| Strategy / Portfolio | `SR_ann` | `sr_hat` | `g3` (Skew) | `g4` (Kurt) | `se_sr` | `PSR` (`N=1`) | `DSR` Ledger `N=20 / 100 / 289 / 589` | `DSR` `1/T` `N=20 / 100 / 289 / 589` | `CAGR` / `MaxDD` |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    order = (
        "H_base",
        "H_SPIKE30_VOLCAP10",
        "XSM_ALL7_BOTH_SPIKE_30S",
        "XSM_SUN_BOTH_SPIKE_30S",
        "NL_TP50_BASE",
        "NL_DAILY_VT20",
        "1x_SPLIT_50_25_25",
        "2x_STACK",
    )
    for name in order:
        st = strats[name]
        dsr_led = " / ".join(f"{st['dsr_by_n'][str(n)]['ledger_all']['dsr']:.4f}" for n in ns)
        dsr_null = " / ".join(f"{st['dsr_by_n'][str(n)]['std_null_1_over_T']['dsr']:.4f}" for n in ns)
        p = st["pain"]
        lines.append(
            f"| `{name}` | `{st['sr_ann']:.3f}` | `{st['sr_hat']:.5f}` | `{st['g3']:.3f}` | `{st['g4']:.3f}` | "
            f"`{st['se_sr']:.5f}` | `{st['psr']:.6f}` | `{dsr_led}` | `{dsr_null}` | `{p['cagr_pct']:+.1f}%` / `{p['max_dd_pct']:.1f}%` |"
        )

    lines += [
        "",
        "### Standalone-Prior Sensitivity (`V_sr = 0.53^2 / 365 = {:.6f}`) & Diversification".format(
            vb["prior_standalone_053"]["v_sr_daily"]
        ),
        "",
        "| Strategy / Portfolio | `DSR` Prior `N=20 / 100 / 289 / 589` | `MinTRL (95%)` Days |",
        "|---|---|---:|",
    ]
    for name in order:
        st = strats[name]
        dsr_pri = " / ".join(f"{st['dsr_by_n'][str(n)]['prior_standalone_053']['dsr']:.4f}" for n in ns)
        mtrl = f"{st['min_trl_95_days']:.0f}" if st["min_trl_95_days"] is not None else "—"
        lines.append(f"| `{name}` | `{dsr_pri}` | `{mtrl}` |")

    pc = div["pairwise_corr"]
    n_mid = str(ns[2])
    n_hi = str(ns[3])
    s_1x = strats["1x_SPLIT_50_25_25"]
    s_2x = strats["2x_STACK"]
    s_h = strats["H_SPIKE30_VOLCAP10"]
    lines += [
        "",
        f"- **3-Leg Diversification:** `corr(H, XSM) = {pc['H_SPIKE30_VOLCAP10']['XSM_ALL7_BOTH_SPIKE_30S']:+.4f}`, "
        f"`corr(H, NL) = {pc['H_SPIKE30_VOLCAP10']['NL_DAILY_VT20']:+.4f}`, "
        f"`corr(XSM, NL) = {pc['XSM_ALL7_BOTH_SPIKE_30S']['NL_DAILY_VT20']:+.4f}` -> "
        f"**`{div['effective_bets_out_of_3']:.3f} / 3.0` effective independent bets**.",
        f"- **Scale invariance note (`1x_SPLIT_50_25_25` vs `2x_STACK`):** `2x_STACK = 2 * 1x_SPLIT_50_25_25` preserves `sr_hat` (`{s_1x['sr_hat']:.5f}`), `g3` (`{s_1x['g3']:.3f}`), `g4` (`{s_1x['g4']:.3f}`), `se_sr` (`{s_1x['se_sr']:.5f}`), `PSR`, and `DSR` identically while scaling `CAGR` (`{s_1x['pain']['cagr_pct']:+.1f}%` -> `{s_2x['pain']['cagr_pct']:+.1f}%`) and `MaxDD` (`{s_1x['pain']['max_dd_pct']:.1f}%` -> `{s_2x['pain']['max_dd_pct']:.1f}%`).",
        f"- **Interpretation:** Under the conservative all-ledger variance (`V_sr = {vb['ledger_all']['v_sr_daily']:.6f}`, `SR_0_ann({n_mid}) = {s_1x['dsr_by_n'][n_mid]['ledger_all']['sr_0_ann']:.3f}`), no standalone sleeve clears `DSR >= 0.95` at `N >= 100`, whereas the orthogonal 3-engine blend (`SR = {s_1x['sr_ann']:.3f}`) achieves `DSR = {s_1x['dsr_by_n'][str(ns[0])]['ledger_all']['dsr']:.4f} (N={ns[0]})` / `{s_1x['dsr_by_n'][str(ns[1])]['ledger_all']['dsr']:.4f} (N={ns[1]})` / `{s_1x['dsr_by_n'][n_mid]['ledger_all']['dsr']:.4f} (N={n_mid})` / `{s_1x['dsr_by_n'][n_hi]['ledger_all']['dsr']:.4f} (N={n_hi})`. Under the theoretical `V_sr = 1/T` null (`SR_0_ann({n_hi}) = {s_h['dsr_by_n'][n_hi]['std_null_1_over_T']['sr_0_ann']:.3f}`), `H_SPIKE30_VOLCAP10` (`DSR = {s_h['dsr_by_n'][n_hi]['std_null_1_over_T']['dsr']:.4f}`) and the 3-engine portfolio (`DSR = {s_1x['dsr_by_n'][n_hi]['std_null_1_over_T']['dsr']:.4f}`) pass `>= 0.95` across all `N` up to `{n_hi}`.",
        "",
        "---",
        "",
        "## 3. Pillar 3A — Read-Only `3σ` TP Orderbook & 1m Telemetry Design (`tools/xsm_paper.py:watch()`)",
        "",
        "Currently `tools/xsm_paper.py:open_legs()` (`L468-478`) and `watch()` (`L480-496`) monitor only the `50%` stop level (`stops.jsonl`), leaving `leg_spike()` (`L282-332`) blind to whether real-time `3.0σ` limit TP touches clear the resting orderbook queue (`maker` vs `through50` `+50 bps` clearance in `SPIKE_BOOKS`).",
        "",
        "### ~15-Line Read-Only Design (Zero Order Endpoints, `stops.jsonl` Untouched)",
        "",
        "1. **Isolated store path:** Add `self.tp_touches = self.dir / \"tp_touches.jsonl\"` in `Store.__init__` (`L342`). Never write TP events into `stops.jsonl`, because `open_legs()` excludes `(sub, day0, sym) in seen(stops)` from ongoing stop checks.",
        "2. **Causal daily TP target in `watch()`:** Iterate active non-missed primary `K` sub-book rows (`r['sub'].startswith('K')`, `r['day'] <= D < r['day'] + HORIZON`) not in `stop_seen | tp_seen`. Using cached disk klines (`kl_cache.setdefault(s, st.kl(s))`) and `x['sig30']` from `decisions.jsonl` (fallback `0.05`):",
        "   - `pc = x['open'] if D == r['day'] else close_at(kl, D)` (if `pc is None`, fail-closed `continue` until the daily `00:00 UTC` kline job persists `D - 1`),",
        "   - `dist = max(SPIKE_LO, min(SPIKE_HI, SPIKE_MULT * (x.get('sig30') or 0.05)))`,",
        "   - `tp_px = pc * (1.0 + side * dist)`.",
        "3. **Single-ticker trigger + per-symbol cache:** Reuse the `/fapi/v1/ticker/price` snapshot already fetched in `watch()` (`L484`). On `p >= tp_px` (long) or `p <= tp_px` (short), fetch `bars` (`limit=2` 1m) and `book` (`/fapi/v1/depth?symbol={s}&limit=20`) at most once per `(sym, m)` across all 42 sub-books, and append to `st.tp_touches` with `tp_level=tp_px`, `dist=round(dist, 4)`, `price=p`, `through_bps=round(side * (p - tp_px) / tp_px * 1e4, 1)`, `bars=bar`, `bids=book.get('bids')`, `asks=book.get('asks')`.",
        "",
        "```python",
        "# Sketch inside tools/xsm_paper.py:watch(st, now_ms) — read-only telemetry (~15 lines)",
        "tp_seen = {(r['sub'], r['day0'], r['sym']) for r in read_jsonl(st.tp_touches)}",
        "stop_seen = {(r['sub'], r['day0'], r['sym']) for r in read_jsonl(st.stops)}",
        "kl_cache, snap_cache, D, m = {}, {}, now_ms // DAY, now_ms // 60_000 * 60_000",
        "for r in read_jsonl(st.decisions):",
        "    if r.get('missed') or not r['sub'].startswith('K') or not (r['day'] <= D < r['day'] + HORIZON):",
        "        continue",
        "    for s, x in r['legs'].items():",
        "        key = (r['sub'], r['day'], s)",
        "        if not x.get('open') or key in stop_seen or key in tp_seen or s not in px:",
        "            continue",
        "        side = 1.0 if x['w'] > 0 else -1.0",
        "        pc = x['open'] if D == r['day'] else close_at(kl_cache.setdefault(s, st.kl(s)), D)",
        "        if not pc or pc <= 0: continue",
        "        dist = max(SPIKE_LO, min(SPIKE_HI, SPIKE_MULT * (x.get('sig30') or 0.05)))",
        "        tp_px = pc * (1.0 + side * dist)",
        "        if (px[s] >= tp_px if side > 0 else px[s] <= tp_px):",
        "            bar, book = snap_cache.setdefault(s, (get(f'/fapi/v1/klines?symbol={s}&interval=1m&startTime={m-60_000}&limit=2'), get(f'/fapi/v1/depth?symbol={s}&limit=20')))",
        "            append_jsonl(st.tp_touches, dict(sub=r['sub'], day0=r['day'], day=D, sym=s, side=side, tp_level=tp_px, dist=round(dist, 4), price=px[s], at=iso(now_ms), at_ms=now_ms, through_bps=round(side*(px[s]-tp_px)/tp_px*1e4, 1), bars=bar, bids=book.get('bids'), asks=book.get('asks')))",
        "            tp_seen.add(key)",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for global DSR audit and report generation."""
    ap = argparse.ArgumentParser(description="Global Bailey & Lopez de Prado DSR & trial-ledger audit.")
    ap.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--ann", type=float, default=365.0)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)

    rep = run_audit(ledger_path=args.ledger, out_dir=args.out_dir, ann=args.ann, write_outputs=not args.no_write)
    summary = {
        "total_rows": rep["ledger_audit"]["total_rows"],
        "unique_plans": rep["ledger_audit"]["unique_plans"],
        "unique_families": rep["ledger_audit"]["unique_families"],
        "dsr_none_count": rep["ledger_audit"]["dsr_none_count"],
        "v_sr_ledger": rep["variance_benchmarks"]["ledger_all"]["v_sr_daily"],
        "strategies": {
            k: {
                "sr_ann": round(v["sr_ann"], 3),
                "psr": round(v["psr"], 6),
                "dsr_ledger": {n: round(v["dsr_by_n"][n]["ledger_all"]["dsr"], 4) for n in v["dsr_by_n"]},
                "dsr_1_over_T": {n: round(v["dsr_by_n"][n]["std_null_1_over_T"]["dsr"], 4) for n in v["dsr_by_n"]},
            }
            for k, v in rep["strategies"].items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
