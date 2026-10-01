"""Current-window risk and diversification diagnostics for the retail funnel.

This module is deliberately a surveillance layer.  It does not choose a fund
or simulate an executable portfolio.  It answers a narrower question: among
the currently retained candidates, which risk and correlation properties need
to be understood before combining funds?  The window is anchored to the last
observed NAV, so this output is not an out-of-sample promotion test.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if hasattr(value, "item"):
        return _clean(value.item())
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): _clean(v) for k, v in row.items()} for row in frame.to_dict(orient="records")]


def _max_drawdown(prices: pd.Series) -> float:
    clean = prices.dropna().astype(float)
    if clean.empty:
        return float("nan")
    wealth = clean / clean.iloc[0]
    return float((wealth / wealth.cummax() - 1.0).min())


def _downside_deviation(returns: pd.Series) -> float:
    clean = returns.dropna().astype(float)
    if clean.empty:
        return float("nan")
    downside = np.minimum(clean.to_numpy(dtype=float), 0.0)
    return float(np.sqrt(np.mean(np.square(downside))) * np.sqrt(252.0))


def build_portfolio_diagnostics(
    history_path: Path,
    funnel_path: Path,
    output_dir: Path,
    *,
    lookback_days: int = 252,
    min_observations: int = 180,
    top_n_per_category: int = 5,
) -> dict[str, Any]:
    history = pd.read_parquet(history_path, columns=["kind", "fund_code", "fund_name", "date", "price"])
    funnel = pd.read_parquet(
        funnel_path,
        columns=[
            "kind",
            "fund_code",
            "fund_name",
            "category_heuristic",
            "channel_eligibility",
            "security_id",
            "risk_min",
            "risk_max",
            "fee_annual_numeric",
        ],
    )
    keys = funnel[["kind", "fund_code"]].drop_duplicates()
    history = history.merge(keys, on=["kind", "fund_code"], how="inner")
    history["date"] = pd.to_datetime(history["date"], errors="coerce")
    history["price"] = pd.to_numeric(history["price"], errors="coerce")
    history = history.dropna(subset=["date", "price"])
    history = history[history["price"] > 0].drop_duplicates(["kind", "fund_code", "date"], keep="last")
    if history.empty:
        raise ValueError("No positive NAV history remains after funnel join")
    as_of = history["date"].max().normalize()
    # Use observed NAV dates rather than calendar dates.  This gives a fixed
    # number of market observations while still preserving any missing NAVs
    # inside the window (they are never forward-filled).
    observed_dates = history["date"].drop_duplicates().sort_values().tail(lookback_days + 1)
    prices = history.pivot(index="date", columns="fund_code", values="price").reindex(observed_dates)
    returns = prices.pct_change(fill_method=None)

    # A fund is eligible for this diagnostic only if its current window has
    # enough actual observations.  Missing NAVs are not forward-filled.
    obs = prices.notna().sum()
    eligible_codes = obs[obs.ge(min_observations)].index.astype(str).tolist()
    prices = prices[eligible_codes]
    returns = returns[eligible_codes]
    meta = funnel.drop_duplicates(["fund_code"]).set_index("fund_code")
    metric_rows: list[dict[str, Any]] = []
    for code in eligible_codes:
        series = prices[code].dropna()
        ret = returns[code].dropna()
        total_return = float(series.iloc[-1] / series.iloc[0] - 1.0) if len(series) >= 2 else float("nan")
        annualized_return = float((1.0 + total_return) ** (252.0 / max(len(ret), 1)) - 1.0) if total_return > -1 else float("nan")
        vol = float(ret.std(ddof=1) * np.sqrt(252.0)) if len(ret) > 1 else float("nan")
        downside = _downside_deviation(ret)
        sharpe = float(ret.mean() / ret.std(ddof=1) * np.sqrt(252.0)) if len(ret) > 1 and ret.std(ddof=1) > 0 else float("nan")
        sortino = float(ret.mean() * 252.0 / downside) if downside > 0 else float("nan")
        zero_return_ratio = float(np.isclose(ret.to_numpy(dtype=float), 0.0, atol=1e-12).mean()) if len(ret) else float("nan")
        row = {
            "schema_version": "fund_portfolio_diagnostics_v1",
            "as_of_date": as_of.date().isoformat(),
            "fund_code": code,
            "kind": str(meta.loc[code, "kind"]) if code in meta.index else None,
            "fund_name": str(meta.loc[code, "fund_name"]) if code in meta.index else None,
            "category_heuristic": str(meta.loc[code, "category_heuristic"]) if code in meta.index else None,
            "channel_eligibility": str(meta.loc[code, "channel_eligibility"]) if code in meta.index else None,
            "security_id": str(meta.loc[code, "security_id"]) if code in meta.index else None,
            "risk_min": _clean(meta.loc[code, "risk_min"]) if code in meta.index else None,
            "risk_max": _clean(meta.loc[code, "risk_max"]) if code in meta.index else None,
            "fee_annual_numeric": _clean(meta.loc[code, "fee_annual_numeric"]) if code in meta.index else None,
            "lookback_calendar_days": int(lookback_days),
            "observations": int(len(ret)),
            "total_return_gross_nav": total_return,
            "annualized_return_gross_nav": annualized_return,
            "annualized_volatility": vol,
            "downside_deviation": downside,
            "sharpe_zero_rf": sharpe,
            "sortino_zero_rf": sortino,
            "max_drawdown": _max_drawdown(series),
            "missing_nav_ratio": float(1.0 - len(series) / len(prices.index)),
            "zero_return_ratio": zero_return_ratio,
            "stale_nav_flag": bool(zero_return_ratio > 0.20),
        }
        metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows)

    corr = returns.corr(min_periods=min_observations)
    corr_values: list[dict[str, Any]] = []
    for code in eligible_codes:
        values = corr[code].drop(labels=[code], errors="ignore").dropna()
        corr_values.append(
            {
                "fund_code": code,
                "pair_count": int(len(values)),
                "median_pairwise_corr": float(values.median()) if len(values) else None,
                "p90_pairwise_corr": float(values.quantile(0.90)) if len(values) else None,
                "low_corr_peer_ratio": float((values < 0.50).mean()) if len(values) else None,
            }
        )
    corr_summary = pd.DataFrame(corr_values)
    metrics = metrics.merge(corr_summary, on="fund_code", how="left")
    for column in ["median_pairwise_corr", "p90_pairwise_corr", "low_corr_peer_ratio"]:
        metrics[column] = pd.to_numeric(metrics[column], errors="coerce")
    metrics["risk_adjusted_return"] = metrics["annualized_return_gross_nav"] / metrics["annualized_volatility"].replace(0, np.nan)
    metrics["diversifier_score"] = -metrics["median_pairwise_corr"]

    category = (
        metrics.groupby("category_heuristic", dropna=False)
        .agg(
            funds=("fund_code", "size"),
            median_return=("total_return_gross_nav", "median"),
            median_volatility=("annualized_volatility", "median"),
            median_max_drawdown=("max_drawdown", "median"),
            median_pairwise_corr=("median_pairwise_corr", "median"),
            p90_pairwise_corr=("p90_pairwise_corr", "median"),
            median_risk_adjusted_return=("risk_adjusted_return", "median"),
            stale_nav_ratio=("stale_nav_flag", "mean"),
        )
        .reset_index()
        .sort_values("funds", ascending=False)
    )
    ranked = (
        metrics.sort_values(["category_heuristic", "risk_adjusted_return", "diversifier_score"], ascending=[True, False, False])
        .groupby("category_heuristic", dropna=False, group_keys=False)
        .head(top_n_per_category)
        .copy()
    )
    ranked["surveillance_only"] = True
    ranked["selection_note"] = "Current 252-day risk/correlation diagnostic; not an OOS or buy recommendation."

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "fund_portfolio_metrics_v1.parquet"
    category_path = output_dir / "fund_portfolio_category_v1.parquet"
    surveillance_path = output_dir / "fund_portfolio_surveillance_v1.parquet"
    metrics.to_parquet(metrics_path, index=False)
    category.to_parquet(category_path, index=False)
    ranked.to_parquet(surveillance_path, index=False)
    report = {
        "schema_version": "fund_portfolio_diagnostics_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "history_input": str(history_path),
        "funnel_input": str(funnel_path),
        "as_of_date": as_of.date().isoformat(),
        "lookback_observed_nav_dates": int(len(observed_dates)),
        "lookback_requested_observations": lookback_days,
        "min_observations": min_observations,
        "candidate_funds": int(len(keys)),
        "eligible_funds": int(len(metrics)),
        "excluded_for_insufficient_observations": int(len(keys) - len(metrics)),
        "stale_nav_flags": int(metrics["stale_nav_flag"].sum()) if not metrics.empty else 0,
        "pairwise_corr_min_observations": min_observations,
        "category_rows": int(len(category)),
        "surveillance_rows": int(len(ranked)),
        "surveillance_only": True,
        "gates": [
            {"gate_id": "NO_FORWARD_FILL", "status": "PASS", "note": "Missing NAVs are not filled; observation eligibility is explicit."},
            {"gate_id": "CURRENT_WINDOW_RISK", "status": "PASS", "note": "Return, volatility, drawdown and downside metrics are computed for the fixed latest window."},
            {"gate_id": "DIVERSIFICATION", "status": "REVIEW", "note": "Correlation is a NAV-return proxy and does not expose underlying holdings or look-through concentration."},
            {"gate_id": "OOS_PROMOTION", "status": "BLOCKED", "note": "Current-window ranks are not a forward test and cannot promote a fund."},
        ],
        "missing_data_reasons": [
            "Ziraat internet/mobile eligibility and transaction terms are not established for the full funnel",
            "management fee is already embedded in NAV and is not separately re-subtracted here",
            "underlying holdings, benchmark series, FX and inflation are not used in this diagnostic",
            "correlation is based on fund NAV returns and can hide shared look-through exposures",
            "stale NAV flags are diagnostic only; a zero return can reflect an unreported valuation or a genuinely flat NAV",
        ],
        "artifacts": {"metrics": str(metrics_path), "category": str(category_path), "surveillance": str(surveillance_path)},
        "category_summary": _records(category),
        "surveillance_summary": _records(ranked),
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
    }
    report_path = output_dir / "fund_portfolio_diagnostics_v1_report.json"
    report_path.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    md = [
        "# Fon Portföy/Risk Teşhisi",
        "",
        f"- As-of: **{report['as_of_date']}**",
        f"- Son pencere: **{lookback_days} gözlenen NAV tarihi**",
        f"- Aday: **{report['candidate_funds']}**, yeterli NAV gözlemi: **{report['eligible_funds']}**",
        "- Karar: **RESEARCH_ONLY**; tablo alım önerisi değildir.",
        "",
        "Bu katman mevcut son pencerede risk ve korelasyon teşhisidir. Gelecek getiriyi seçmez; dış benchmark, Ziraat erişimi ve look-through portföy yoğunluğu olmadan terfi vermez.",
        "",
        "## Kategori özeti",
        "",
        "| Kategori | Fon | Medyan getiri | Medyan volatilite | Medyan max düşüş | Medyan korelasyon | Stale NAV oranı |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in category.to_dict(orient="records"):
        md.append(f"| {row['category_heuristic']} | {int(row['funds'])} | {float(row['median_return']) * 100:.2f}% | {float(row['median_volatility']) * 100:.2f}% | {float(row['median_max_drawdown']) * 100:.2f}% | {float(row['median_pairwise_corr']):.2f} | {float(row['stale_nav_ratio']) * 100:.1f}% |")
    md += ["", "## Sadece surveillance satırları", "", "Fon bazlı parquet'te risk-ayarlı getiri ve düşük korelasyon teşhisleri bulunur; bu satırlar alım listesi değildir.", ""]
    (output_dir / "fund_portfolio_diagnostics_v1.md").write_text("\n".join(md), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/fund_research/history_5y/tefas_nav_history_v1.parquet"))
    parser.add_argument("--funnel", type=Path, default=Path("data/fund_research/funnel_retail_5y/fund_candidate_cards_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/portfolio_diagnostics_5y"))
    parser.add_argument("--lookback-days", type=int, default=252)
    parser.add_argument("--min-observations", type=int, default=180)
    parser.add_argument("--top-n-per-category", type=int, default=5)
    args = parser.parse_args()
    report = build_portfolio_diagnostics(args.history, args.funnel, args.output_dir, lookback_days=args.lookback_days, min_observations=args.min_observations, top_n_per_category=args.top_n_per_category)
    print(json.dumps({"decision": report["decision"], "eligible_funds": report["eligible_funds"], "artifacts": report["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
