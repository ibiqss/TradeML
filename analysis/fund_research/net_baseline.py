"""Build a cost/settlement-aware descriptive baseline for retail funds.

The NAV series already contains the fund's reported unit-price path.  This
module therefore reports disclosed management fees without subtracting them a
second time, applies the tax scenarios, applies explicit entry/exit
commissions where both values are known, and models Ziraat branch valör as an
explicit scenario for the small set of branch-listed codes.  Unknown terms
remain unknown; they are never filled with zero.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_TAX = 0.175
EQUITY_SCENARIO_TAX = 0.0
STRESS_LAGS = (1, 3)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def _tax(gross: float | None, rate: float) -> float | None:
    if gross is None or not np.isfinite(gross):
        return None
    return float(gross - max(0.0, gross) * rate)


def _commissioned(gross: float | None, entry_pct: float | None, exit_pct: float | None, tax_rate: float) -> float | None:
    if gross is None or entry_pct is None or exit_pct is None:
        return None
    # Commission fields are percentages of the subscription/redemption value.
    after_commission = (1.0 - entry_pct / 100.0) * (1.0 + gross) * (1.0 - exit_pct / 100.0) - 1.0
    return _tax(after_commission, tax_rate)


def _term_lag(value: Any) -> int | None:
    """Return the maximum T+n lag explicitly present in a dealing term."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    text = str(value)
    values = [int(item) for item in re.findall(r"\(\s*T\s*\+\s*(\d+)\s*\)", text, flags=re.IGNORECASE)]
    if re.search(r"\(\s*T\s*\)", text, flags=re.IGNORECASE):
        values.append(0)
    return max(values) if values else None


def _clean_json(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if hasattr(value, "item"):
        return _clean_json(value.item())
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    return value


def _price_at(prices: np.ndarray, index: int) -> float | None:
    if index < 0 or index >= len(prices):
        return None
    value = float(prices[index])
    return value if np.isfinite(value) and value > 0 else None


def _return_between(prices: np.ndarray, start: int, end: int) -> float | None:
    first = _price_at(prices, start)
    last = _price_at(prices, end)
    if first is None or last is None:
        return None
    return float(last / first - 1.0)


def _summary(rows: pd.DataFrame) -> list[dict[str, Any]]:
    available = rows[rows["cell_status"].eq("FORWARD_AVAILABLE")].copy()
    if available.empty:
        return []
    group_cols = ["category_heuristic", "horizon"]
    result = (
        available.groupby(group_cols, dropna=False)
        .agg(
            cells=("fund_code", "size"),
            funds=("fund_code", "nunique"),
            mean_nav_tax_default=("forward_after_default_tax", "mean"),
            median_nav_tax_default=("forward_after_default_tax", "median"),
            mean_commission_tax_default=("forward_after_explicit_commission_default_tax", "mean"),
            commission_cells=("forward_after_explicit_commission_default_tax", lambda s: int(s.notna().sum())),
            mean_valor_1d_tax_default=("forward_valor_stress_1d_default_tax", "mean"),
            mean_valor_3d_tax_default=("forward_valor_stress_3d_default_tax", "mean"),
            valor_cells=("net_return_ziraat_valor_default_tax", lambda s: int(s.notna().sum())),
            mean_peer_excess_tax_default=("peer_excess_after_default_tax", "mean"),
            positive_ratio=("forward_after_default_tax", lambda s: float((s > 0).mean())),
        )
        .reset_index()
    )
    return [{str(k): _clean_json(v) for k, v in row.items()} for row in result.to_dict(orient="records")]


def build_net_baseline(
    history_path: Path,
    rolling_path: Path,
    funnel_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    history = pd.read_parquet(history_path)
    rolling = pd.read_parquet(rolling_path)
    funnel = pd.read_parquet(funnel_path)
    history["date"] = pd.to_datetime(history["date"])
    history["price"] = pd.to_numeric(history["price"], errors="coerce")
    history = history[history["price"].gt(0)].sort_values(["kind", "fund_code", "date"])

    funnel = funnel.copy()
    funnel["entry_commission_num"] = funnel["entry_commission_pct"].apply(_number)
    funnel["exit_commission_num"] = funnel["exit_commission_pct"].apply(_number)
    funnel["management_fee_annual_num"] = funnel["management_fee_annual_pct"].apply(_number)
    funnel["buy_lag_days"] = funnel["ziraat_buy_terms"].apply(_term_lag)
    funnel["sell_lag_days"] = funnel["ziraat_sell_terms"].apply(_term_lag)
    funnel_keys = funnel.set_index(["kind", "fund_code"], drop=False)

    price_map: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for key, group in history.groupby(["kind", "fund_code"], sort=False):
        group = group.drop_duplicates("date").sort_values("date")
        price_map[(str(key[0]), str(key[1]))] = (
            group["date"].to_numpy(dtype="datetime64[ns]"),
            group["price"].to_numpy(dtype=float),
        )

    rows: list[dict[str, Any]] = []
    for source in rolling.to_dict(orient="records"):
        kind = str(source["kind"])
        code = str(source["fund_code"])
        key = (kind, code)
        meta = funnel_keys.loc[key] if key in funnel_keys.index else None
        available = source.get("cell_status") == "FORWARD_AVAILABLE"
        actual_date = pd.Timestamp(source["actual_as_of_date"]) if source.get("actual_as_of_date") else None
        dates, prices = price_map.get(key, (np.array([], dtype="datetime64[ns]"), np.array([], dtype=float)))
        asof_idx = int(np.searchsorted(dates, actual_date.to_datetime64(), side="right") - 1) if actual_date is not None else -1
        horizon = int(source.get("horizon_observations") or 0)

        entry_pct = _number(meta.get("entry_commission_pct")) if meta is not None else None
        exit_pct = _number(meta.get("exit_commission_pct")) if meta is not None else None
        management_fee = _number(meta.get("management_fee_annual_pct")) if meta is not None else None
        branch_listed = bool(meta.get("ziraat_branch_listed", False)) if meta is not None else False
        buy_lag = _number(meta.get("buy_lag_days")) if meta is not None else None
        sell_lag = _number(meta.get("sell_lag_days")) if meta is not None else None
        buy_lag_i = int(buy_lag) if buy_lag is not None else None
        sell_lag_i = int(sell_lag) if sell_lag is not None else None
        explicit_commission = entry_pct is not None and exit_pct is not None
        ziraat_valor_available = branch_listed and buy_lag_i is not None and sell_lag_i is not None

        base = source.get("forward_return_gross_nav")
        base_default = _tax(base, DEFAULT_TAX)
        base_equity = _tax(base, EQUITY_SCENARIO_TAX)
        row: dict[str, Any] = {
            "schema_version": "fund_net_baseline_v1",
            "kind": kind,
            "fund_code": code,
            "fund_name": source.get("fund_name"),
            "category_heuristic": source.get("category_heuristic"),
            "requested_as_of_date": source.get("requested_as_of_date"),
            "actual_as_of_date": source.get("actual_as_of_date"),
            "horizon": source.get("horizon"),
            "horizon_observations": horizon,
            "forward_end_date": source.get("forward_end_date"),
            "cell_status": "FORWARD_AVAILABLE" if available else "FORWARD_NOT_AVAILABLE",
            "forward_return_nav": base if available else None,
            "forward_after_default_tax": base_default if available else None,
            "forward_after_equity_tax_scenario": base_equity if available else None,
            "entry_commission_pct": entry_pct,
            "exit_commission_pct": exit_pct,
            "commission_status": "EXPLICIT_BOTH" if explicit_commission else "INCOMPLETE",
            "management_fee_annual_pct_disclosed": management_fee,
            "fee_treatment": "REPORTED_NOT_SUBTRACTED_FROM_NAV",
            "fee_note": "Unit-price/NAV path is not fee-stressed a second time; disclosed fee is retained for comparison and audit.",
            "ziraat_branch_listed": branch_listed,
            "ziraat_buy_lag_days": buy_lag_i,
            "ziraat_sell_lag_days": sell_lag_i,
            "valor_status": "ZIRAAT_BRANCH_SCENARIO" if ziraat_valor_available else "UNVERIFIED",
            "forward_after_explicit_commission_default_tax": _commissioned(base, entry_pct, exit_pct, DEFAULT_TAX) if available else None,
            "forward_after_explicit_commission_equity_tax": _commissioned(base, entry_pct, exit_pct, EQUITY_SCENARIO_TAX) if available else None,
            "forward_valor_stress_1d_default_tax": None,
            "forward_valor_stress_3d_default_tax": None,
            "net_return_ziraat_valor_default_tax": None,
            "peer_excess_after_default_tax": None,
            "analysis_status": "NET_COMPARABLE_PARTIAL" if available and explicit_commission else "NAV_TAX_ONLY_OR_UNKNOWN",
            "promotion_allowed": False,
        }
        if available and asof_idx >= 0:
            for lag in STRESS_LAGS:
                stress = _return_between(prices, asof_idx + lag, asof_idx + horizon + lag)
                row[f"forward_valor_stress_{lag}d_default_tax"] = _tax(stress, DEFAULT_TAX)
            if ziraat_valor_available:
                valor = _return_between(prices, asof_idx + buy_lag_i, asof_idx + buy_lag_i + horizon + sell_lag_i)
                row["net_return_ziraat_valor_default_tax"] = _commissioned(valor, entry_pct, exit_pct, DEFAULT_TAX)
                if row["net_return_ziraat_valor_default_tax"] is None:
                    row["net_return_ziraat_valor_default_tax"] = _tax(valor, DEFAULT_TAX)
                row["analysis_status"] = "NET_ZIRAAT_VALOR_SCENARIO" if explicit_commission else "NAV_TAX_PLUS_VALOR_SCENARIO"
        rows.append(row)

    result = pd.DataFrame(rows)
    available = result[result["cell_status"].eq("FORWARD_AVAILABLE")].copy()
    if not available.empty:
        peer = (
            available.groupby(["category_heuristic", "requested_as_of_date", "horizon"], dropna=False)["forward_after_default_tax"]
            .median()
            .rename("peer_median_after_default_tax")
            .reset_index()
        )
        result = result.merge(peer, on=["category_heuristic", "requested_as_of_date", "horizon"], how="left")
        result["peer_excess_after_default_tax"] = result["forward_after_default_tax"] - result["peer_median_after_default_tax"]
    else:
        result["peer_median_after_default_tax"] = np.nan

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_net_baseline_v1.parquet"
    result.sort_values(["fund_code", "requested_as_of_date", "horizon"]).to_parquet(artifact, index=False)
    forward = result[result["cell_status"].eq("FORWARD_AVAILABLE")]
    report = {
        "schema_version": "fund_net_baseline_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "history_input": str(history_path),
        "rolling_input": str(rolling_path),
        "funnel_input": str(funnel_path),
        "rows": int(len(result)),
        "forward_available_cells": int(len(forward)),
        "forward_unavailable_cells": int(len(result) - len(forward)),
        "tax_scenarios": {"default_new_purchase_rate": DEFAULT_TAX, "equity_intensive_scenario_rate": EQUITY_SCENARIO_TAX},
        "commission_coverage": {
            "both_explicit": int(result["commission_status"].eq("EXPLICIT_BOTH").sum()),
            "forward_both_explicit": int(forward["commission_status"].eq("EXPLICIT_BOTH").sum()),
            "entry_known": int(result["entry_commission_pct"].notna().sum()),
            "exit_known": int(result["exit_commission_pct"].notna().sum()),
        },
        "fee_metadata_coverage": int(result["management_fee_annual_pct_disclosed"].notna().sum()),
        "ziraat_valor_coverage": int(result["net_return_ziraat_valor_default_tax"].notna().sum()),
        "valor_stress_cells": {
            "1d": int(result["forward_valor_stress_1d_default_tax"].notna().sum()),
            "3d": int(result["forward_valor_stress_3d_default_tax"].notna().sum()),
        },
        "summary_rows": _summary(result),
        "gates": [
            {"gate_id": "FEE_TREATMENT", "status": "PASS", "note": "Disclosed management fee is reported but not subtracted twice from NAV path."},
            {"gate_id": "EXPLICIT_COMMISSION", "status": "REVIEW", "note": "Only cells with both explicit entry and exit fields receive commission-adjusted returns."},
            {"gate_id": "ZIRAAT_VALOR", "status": "NOT_READY", "note": "Branch-table valör is available only for the listed point-in-time subset; unlisted channel access is unknown."},
            {"gate_id": "NET_RETURN", "status": "NOT_READY", "note": "Fund class, acquisition date, channel terms and benchmark normalization are incomplete."},
            {"gate_id": "ROLLING_OOS", "status": "NOT_RUN", "note": "This is a baseline/coverage layer, not a promotion test."},
        ],
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
        "missing_data_reasons": [
            "management fee is retained as disclosed metadata and not double-subtracted from NAV",
            "entry/exit commissions are unknown for part of the retail universe",
            "Ziraat branch valör is a point-in-time scenario and does not establish mobile/internet terms",
            "tax is a dated scenario pending acquisition date, investor type and legal fund class",
            "category benchmarks, FX/inflation and lifecycle lineage remain pending",
        ],
        "artifact": str(artifact),
    }
    report_path = output_dir / "fund_net_baseline_v1_report.json"
    report_path.write_text(json.dumps(_clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/fund_research/history_5y/tefas_nav_history_v1.parquet"))
    parser.add_argument("--rolling", type=Path, default=Path("data/fund_research/rolling_baseline_5y/fund_rolling_baseline_v1.parquet"))
    parser.add_argument("--funnel", type=Path, default=Path("data/fund_research/funnel_retail_5y/fund_candidate_cards_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/net_baseline_5y"))
    args = parser.parse_args()
    report = build_net_baseline(args.history, args.rolling, args.funnel, args.output_dir)
    print(json.dumps({"decision": report["decision"], "rows": report["rows"], "forward_available_cells": report["forward_available_cells"], "artifact": report["artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
