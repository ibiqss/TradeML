# -*- coding: utf-8 -*-
"""Economic optimization foundation for the five frozen strategy surfaces.

This lab deliberately separates four quantities that were previously easy to
mix up:

1. unlevered market return (gross bps),
2. exchange costs and historical funding,
3. wallet-risk sizing, and
4. leverage as a margin-capacity ceiling.

The current strategy signals and entries are immutable inputs.  This first
stage normalizes their ledgers, verifies configured-cost parity, measures cost
drag, attaches historical funding, and builds small-account risk economics.
It does *not* select a stop or an exit.  Risk-sized promotion remains blocked
until a candidate-specific causal stop/exit overlay supplies a valid stop for
every trade and passes the declared research sequence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.risk_contract import size_for_stop  # noqa: E402


VERSION = "economic_optimization_lab_v1"
DEFAULT_PROFILE = ROOT / "analysis/strategy_factory/optimization_profiles/five_strategy_economic_lab_v1.json"
DEFAULT_JSON = ROOT / "analysis/reports/five_strategy_economic_optimization_foundation_20260903.json"
DEFAULT_COST_CSV = ROOT / "analysis/reports/five_strategy_cost_sensitivity_20260903.csv"
DEFAULT_RISK_CSV = ROOT / "analysis/reports/five_strategy_small_account_risk_matrix_20260903.csv"
DEFAULT_LEDGER_CSV = ROOT / "analysis/reports/five_strategy_economic_normalized_ledger_20260903.csv"
DEFAULT_MD = ROOT / "analysis/reports/five_strategy_economic_optimization_foundation_20260903.md"
SYMBOLS = ("BTC", "ETH", "SOL")


@dataclass(frozen=True)
class CostScenario:
    scenario_id: str
    fee_bps_per_side: float
    slippage_bps_per_side: float
    extra_stress_bps_round_trip: float
    include_historical_funding: bool
    decision_eligible: bool
    entry_fee_bps: float | None = None
    exit_fee_bps: float | None = None
    entry_slippage_bps: float | None = None
    exit_slippage_bps: float | None = None
    order_profile: str = "TAKER_ENTRY_TAKER_EXIT"
    fill_model_required: bool = False

    @property
    def round_trip_bps(self) -> float:
        entry_fee = self.fee_bps_per_side if self.entry_fee_bps is None else self.entry_fee_bps
        exit_fee = self.fee_bps_per_side if self.exit_fee_bps is None else self.exit_fee_bps
        entry_slip = self.slippage_bps_per_side if self.entry_slippage_bps is None else self.entry_slippage_bps
        exit_slip = self.slippage_bps_per_side if self.exit_slippage_bps is None else self.exit_slippage_bps
        return entry_fee + exit_fee + entry_slip + exit_slip + self.extra_stress_bps_round_trip


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_path(payload: Any, dotted: str) -> Any:
    value = payload
    for key in str(dotted).split("."):
        if not isinstance(value, Mapping) or key not in value:
            raise KeyError(f"missing JSON path: {dotted}")
        value = value[key]
    return value


def _profile(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "economic_optimization_profile_v1":
        raise ValueError("invalid economic optimization profile")
    if payload.get("research_only") is not True or payload.get("live_promotion") is not False:
        raise ValueError("optimization profile must remain research-only")
    return payload


def _cost_scenarios(profile: Mapping[str, Any]) -> list[CostScenario]:
    output: list[CostScenario] = []
    for raw in profile.get("cost_scenarios", []):
        output.append(
            CostScenario(
                scenario_id=str(raw["id"]),
                fee_bps_per_side=float(raw["fee_bps_per_side"]),
                slippage_bps_per_side=float(raw["slippage_bps_per_side"]),
                extra_stress_bps_round_trip=float(raw.get("extra_stress_bps_round_trip", 0.0)),
                include_historical_funding=bool(raw.get("include_historical_funding", False)),
                decision_eligible=bool(raw.get("decision_eligible", False)),
                entry_fee_bps=float(raw["entry_fee_bps"]) if raw.get("entry_fee_bps") is not None else None,
                exit_fee_bps=float(raw["exit_fee_bps"]) if raw.get("exit_fee_bps") is not None else None,
                entry_slippage_bps=float(raw["entry_slippage_bps"]) if raw.get("entry_slippage_bps") is not None else None,
                exit_slippage_bps=float(raw["exit_slippage_bps"]) if raw.get("exit_slippage_bps") is not None else None,
                order_profile=str(raw.get("order_profile", "TAKER_ENTRY_TAKER_EXIT")),
                fill_model_required=bool(raw.get("fill_model_required", False)),
            )
        )
    if not output:
        raise ValueError("at least one cost scenario is required")
    return output


def _load_candidate_ledger(candidate_id: str, spec: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = ROOT / str(spec["path"])
    if not path.exists():
        raise FileNotFoundError(path)
    fmt = str(spec.get("format", path.suffix.lstrip("."))).lower()
    if fmt == "csv":
        frame = pd.read_csv(path)
        selector = spec.get("selector")
        if isinstance(selector, Mapping):
            frame = frame[frame[str(selector["column"])].astype(str) == str(selector["value"])].copy()
    elif fmt == "json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = _json_path(payload, str(spec.get("trades_path", "trades")))
        frame = pd.DataFrame(rows)
    else:
        raise ValueError(f"unsupported ledger format: {fmt}")
    if frame.empty:
        raise ValueError(f"empty candidate ledger: {candidate_id}")

    if "side" not in frame and spec.get("side"):
        frame["side"] = str(spec["side"]).upper()
    required = {"symbol", "side", "entry_time", "exit_time", "entry_price", "exit_price", "net_return_bps"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{candidate_id} ledger missing columns: {missing}")
    frame = frame.copy()
    frame["candidate_id"] = candidate_id
    frame["symbol"] = frame["symbol"].astype(str).str.upper()
    frame["side"] = frame["side"].astype(str).str.upper()
    frame["entry_time"] = pd.to_datetime(frame["entry_time"], utc=True)
    frame["exit_time"] = pd.to_datetime(frame["exit_time"], utc=True)
    for column in ("entry_price", "exit_price", "net_return_bps", "gross_return_bps", "fees_bps", "slippage_bps", "stress_bps"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    declared_source_cost = float(spec.get("source_cost_bps_round_trip", 20.0))
    if "gross_return_bps" not in frame or frame["gross_return_bps"].isna().all():
        frame["gross_return_bps"] = frame["net_return_bps"] + declared_source_cost
        gross_lineage = "inferred_from_source_net_plus_declared_cost"
    else:
        gross_lineage = "declared_in_source_ledger"
    if not frame["side"].isin(["LONG", "SHORT"]).all():
        raise ValueError(f"{candidate_id}: invalid side")
    if not np.isfinite(frame[["entry_price", "exit_price", "gross_return_bps", "net_return_bps"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{candidate_id}: non-finite price or return")
    if (frame[["entry_price", "exit_price"]] <= 0).any().any() or (frame["exit_time"] < frame["entry_time"]).any():
        raise ValueError(f"{candidate_id}: invalid price or execution chronology")
    physical_gross = np.where(frame["side"].eq("LONG"), 1.0, -1.0) * (frame["exit_price"] / frame["entry_price"] - 1.0) * 10000.0
    price_delta = physical_gross - frame["gross_return_bps"]
    if not np.isclose(price_delta, 0.0, atol=1e-5, rtol=0.0).all():
        raise ValueError(f"{candidate_id}: price/gross arithmetic mismatch; explicit fill convention required")
    frame["source_fee_bps"] = frame["fees_bps"] if "fees_bps" in frame else declared_source_cost / 2.0
    frame["source_slippage_bps"] = frame["slippage_bps"] if "slippage_bps" in frame else declared_source_cost / 2.0
    frame["source_stress_bps"] = frame["stress_bps"] if "stress_bps" in frame else 0.0
    frame[["source_fee_bps", "source_slippage_bps", "source_stress_bps"]] = frame[
        ["source_fee_bps", "source_slippage_bps", "source_stress_bps"]
    ].fillna(0.0)
    frame["source_rebuilt_net_bps"] = (
        frame["gross_return_bps"] - frame["source_fee_bps"] - frame["source_slippage_bps"] - frame["source_stress_bps"]
    )
    frame["source_parity_delta_bps"] = frame["source_rebuilt_net_bps"] - frame["net_return_bps"]
    frame = frame.sort_values(["exit_time", "entry_time", "symbol"], kind="stable").reset_index(drop=True)
    lineage = {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": _sha256(path),
        "rows": int(len(frame)),
        "gross_lineage": gross_lineage,
        "max_abs_source_parity_delta_bps": float(frame["source_parity_delta_bps"].abs().max()),
    }
    return frame, lineage


def _funding_lookup(symbol: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    path = ROOT / "data/futures_context" / f"{symbol}USDT_funding.parquet"
    if not path.exists():
        return np.array([], dtype="datetime64[ns]"), np.array([], dtype=float), {"path": None, "status": "MISSING"}
    frame = pd.read_parquet(path, columns=["timestamp", "funding_rate"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["funding_rate"] = pd.to_numeric(frame["funding_rate"], errors="coerce")
    frame = frame.dropna().drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    times = frame["timestamp"].to_numpy(dtype="datetime64[ns]")
    cumulative = np.concatenate(([0.0], np.cumsum(frame["funding_rate"].to_numpy(dtype=float))))
    return times, cumulative, {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": _sha256(path),
        "status": "AVAILABLE" if len(frame) else "EMPTY",
        "rows": int(len(frame)),
        "start": frame["timestamp"].min().isoformat() if len(frame) else None,
        "end": frame["timestamp"].max().isoformat() if len(frame) else None,
    }


def _attach_funding(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    output = frame.copy()
    output["funding_rate_sum"] = np.nan
    output["funding_pnl_bps"] = np.nan
    output["funding_covered"] = False
    lineage: dict[str, Any] = {}
    for symbol in sorted(output["symbol"].unique()):
        times, cumulative, info = _funding_lookup(str(symbol))
        lineage[str(symbol)] = info
        if len(times) == 0:
            continue
        mask = output["symbol"].eq(symbol)
        for index, row in output.loc[mask].iterrows():
            entry = pd.Timestamp(row["entry_time"]).tz_convert("UTC").tz_localize(None).to_datetime64()
            exit_ = pd.Timestamp(row["exit_time"]).tz_convert("UTC").tz_localize(None).to_datetime64()
            # Binance funding at the exact entry timestamp belongs to an
            # already-open position only after fill; use (entry, exit].
            left = int(np.searchsorted(times, entry, side="right"))
            right = int(np.searchsorted(times, exit_, side="right"))
            rate_sum = float(cumulative[right] - cumulative[left])
            side_sign = 1.0 if str(row["side"]).upper() == "LONG" else -1.0
            output.at[index, "funding_rate_sum"] = rate_sum
            output.at[index, "funding_pnl_bps"] = -side_sign * rate_sum * 10000.0
            output.at[index, "funding_covered"] = bool(times[0] <= entry and times[-1] >= exit_)
    return output, lineage


def _max_drawdown_bps(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    equity = np.concatenate(([0.0], np.cumsum(values)))
    peak = np.maximum.accumulate(equity)
    return float(np.max(peak - equity))


def _metrics(frame: pd.DataFrame, return_column: str) -> dict[str, Any]:
    values = pd.to_numeric(frame[return_column], errors="coerce").dropna().to_numpy(dtype=float)
    wins = values[values > 0]
    losses = values[values < 0]
    gross_wins = float(wins.sum())
    gross_losses = abs(float(losses.sum()))
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()),
        "average_trade_bps": float(values.mean()) if len(values) else None,
        "median_trade_bps": float(np.median(values)) if len(values) else None,
        "win_rate_pct": float(100.0 * len(wins) / len(values)) if len(values) else None,
        "profit_factor": gross_wins / gross_losses if gross_losses > 0 else None,
        "max_drawdown_bps": _max_drawdown_bps(values),
        "gross_winner_bps": gross_wins,
        "gross_loser_bps_abs": gross_losses,
        "worst_trade_bps": float(values.min()) if len(values) else None,
        "best_trade_bps": float(values.max()) if len(values) else None,
    }


def _window_metrics(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    end = frame["exit_time"].max()
    start = frame["entry_time"].min()
    recent = frame[frame["exit_time"] >= end - pd.Timedelta(days=120)]
    holdout_start = start + (end - start) * 0.70
    holdout = frame[frame["exit_time"] >= holdout_start]
    return {
        "full": _metrics(frame, column),
        "recent_120d": _metrics(recent, column),
        "holdout_last_30pct_calendar": _metrics(holdout, column),
    }


def _scenario_rows(candidate_id: str, frame: pd.DataFrame, scenarios: Iterable[CostScenario]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    summaries: list[dict[str, Any]] = []
    ledgers: list[pd.DataFrame] = []
    gross_total = float(frame["gross_return_bps"].sum())
    gross_profit_total = float(frame.loc[frame["gross_return_bps"] > 0, "gross_return_bps"].sum())
    for scenario in scenarios:
        scenario_frame = frame.copy()
        scenario_frame["cost_scenario"] = scenario.scenario_id
        scenario_frame["round_trip_execution_cost_bps"] = scenario.round_trip_bps
        funding = scenario_frame["funding_pnl_bps"].fillna(0.0) if scenario.include_historical_funding else 0.0
        scenario_frame["economic_net_return_bps"] = scenario_frame["gross_return_bps"] - scenario.round_trip_bps + funding
        total_cost = float(scenario.round_trip_bps * len(scenario_frame))
        funding_total = float(scenario_frame["funding_pnl_bps"].fillna(0.0).sum()) if scenario.include_historical_funding else 0.0
        window = _window_metrics(scenario_frame, "economic_net_return_bps")
        summaries.append(
            {
                "candidate_id": candidate_id,
                "scenario": scenario.scenario_id,
                "decision_eligible": scenario.decision_eligible,
                "order_profile": scenario.order_profile,
                "fill_model_required": scenario.fill_model_required,
                "round_trip_execution_cost_bps": scenario.round_trip_bps,
                "historical_funding_included": scenario.include_historical_funding,
                "historical_funding_pnl_bps": funding_total,
                "total_execution_cost_bps": total_cost,
                "gross_market_return_bps": gross_total,
                "cost_to_gross_profit_pct": 100.0 * total_cost / gross_profit_total if gross_profit_total > 0 else None,
                "cost_to_final_net_pct": 100.0 * total_cost / window["full"]["net_return_bps"] if window["full"]["net_return_bps"] > 0 else None,
                "break_even_average_gross_bps": scenario.round_trip_bps - (funding_total / len(scenario_frame) if len(scenario_frame) else 0.0),
                **{f"full_{key}": value for key, value in window["full"].items()},
                "recent_120d_net_bps": window["recent_120d"]["net_return_bps"],
                "holdout_net_bps": window["holdout_last_30pct_calendar"]["net_return_bps"],
            }
        )
        ledgers.append(scenario_frame)
    return summaries, pd.concat(ledgers, ignore_index=True)


def _small_account_matrix(profile: Mapping[str, Any], scenarios: Iterable[CostScenario]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        if not scenario.decision_eligible:
            continue
        cost_pct = scenario.round_trip_bps / 10000.0
        for wallet in profile["initial_wallets_usd"]:
            for risk_budget in profile["risk_budget_grid_pct"]:
                for stop_distance in profile["stop_distance_grid_pct"]:
                    # Unit entry/stop prices isolate sizing economics from a
                    # symbol's nominal quote price.
                    for leverage in profile["leverage_grid"]:
                        sizing = size_for_stop(
                            entry_price=1.0,
                            stop_price=1.0 - float(stop_distance),
                            side="LONG",
                            leverage_cap=float(leverage),
                            risk_budget_pct=float(risk_budget),
                            wallet_utilization=float(profile["wallet_utilization"]),
                            cost_buffer_pct=cost_pct,
                        )
                        multiple = float(sizing["notional_multiple"])
                        notional = float(wallet) * multiple
                        execution_cost = notional * cost_pct
                        rows.append(
                            {
                                "scenario": scenario.scenario_id,
                                "wallet_usd": float(wallet),
                                "risk_budget_pct": float(risk_budget) * 100.0,
                                "stop_distance_pct": float(stop_distance) * 100.0,
                                "leverage": float(leverage),
                                "notional_multiple": multiple,
                                "notional_usd": notional,
                                "margin_required_usd": notional / float(leverage),
                                "round_trip_execution_cost_usd": execution_cost,
                                "round_trip_execution_cost_pct_wallet": 100.0 * execution_cost / float(wallet),
                                "planned_wallet_loss_at_stop_pct": abs(float(sizing["risk_loss_bps"])) / 100.0,
                                "capacity_limited": multiple >= float(leverage) * float(profile["wallet_utilization"]) - 1e-9,
                            }
                        )
    return pd.DataFrame(rows)


def _markdown(report: Mapping[str, Any], cost_frame: pd.DataFrame, risk_frame: pd.DataFrame) -> str:
    configured = cost_frame[cost_frame["scenario"] == "configured_plus_funding"]
    stress = cost_frame[cost_frame["scenario"] == "execution_stress"]
    lines = [
        "# Five-strategy economic optimization foundation",
        "",
        "Bu rapor sinyal/entry mekanizmasını değiştirmez. Maliyetleri, funding'i ve küçük-cüzdan risk matematiğini ortaklaştırır; stop/exit seçimi henüz yapılmaz.",
        "",
        "## Mevcut maliyet ekonomisi",
        "",
        "| Strateji | İşlem | Config+funding net | PF | Maliyet / gross winner | Stress net | Funding coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate in report["candidates"]:
        cid = candidate["candidate_id"]
        base_row = configured[configured["candidate_id"] == cid].iloc[0]
        stress_row = stress[stress["candidate_id"] == cid].iloc[0]
        lines.append(
            f"| `{cid}` | {int(base_row['full_trade_count'])} | {base_row['full_net_return_bps']:,.0f} bps | "
            f"{base_row['full_profit_factor']:.2f} | {base_row['cost_to_gross_profit_pct']:.1f}% | "
            f"{stress_row['full_net_return_bps']:,.0f} bps | {candidate['funding_coverage_pct']:.1f}% |"
        )
    sample = risk_frame[
        (risk_frame["scenario"] == "configured_plus_funding")
        & (risk_frame["wallet_usd"] == 100.0)
        & (risk_frame["risk_budget_pct"] == 5.0)
        & (risk_frame["leverage"] == 10.0)
    ].sort_values("stop_distance_pct")
    lines.extend(
        [
            "",
            "## $100 / %5 risk / 10x kapasite örneği",
            "",
            "| Stop mesafesi | Notional | Gerekli margin | Round-trip execution cost |",
            "|---:|---:|---:|---:|",
        ]
    )
    for _, row in sample.iterrows():
        lines.append(
            f"| {row['stop_distance_pct']:.1f}% | ${row['notional_usd']:.2f} | ${row['margin_required_usd']:.2f} | "
            f"${row['round_trip_execution_cost_usd']:.2f} ({row['round_trip_execution_cost_pct_wallet']:.2f}% cüzdan) |"
        )
    lines.extend(
        [
            "",
            "## Karar",
            "",
            f"**{report['decision']}**",
            "",
            "Maliyet/funding katmanı çalışır ve kaynak netleri yeniden üretir. Beş adayın hiçbiri için seçilmiş causal stop/exit bulunmadığından bu çıktı 10x/%5 shadow onayı değildir.",
            "",
            "Sıradaki çalışma her aday için ayrı exit attribution üretir: kurtarılan loser bps, öldürülen winner bps, trigger yoğunluğu, katkı konsantrasyonu, holdout/WF/stress. Yalnız bu kapıdan geçen exit risk×leverage ve portföy overlap replay'ine girer.",
            "",
        ]
    )
    return "\n".join(lines)


def run(profile_path: Path = DEFAULT_PROFILE) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    profile = _profile(profile_path)
    catalog_path = ROOT / str(profile["catalog"])
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog_ids = [str(item["strategy_id"]) for item in catalog.get("strategies", [])]
    ledger_specs = profile.get("candidate_ledgers", {})
    if set(catalog_ids) != set(ledger_specs):
        raise ValueError("optimization profile candidate set does not match frozen catalog")
    scenarios = _cost_scenarios(profile)
    candidate_reports: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    normalized_ledgers: list[pd.DataFrame] = []
    funding_lineage: dict[str, Any] = {}
    for candidate_id in catalog_ids:
        frame, lineage = _load_candidate_ledger(candidate_id, ledger_specs[candidate_id])
        frame, funding = _attach_funding(frame)
        funding_lineage.update(funding)
        summaries, scenario_ledger = _scenario_rows(candidate_id, frame, scenarios)
        cost_rows.extend(summaries)
        normalized_ledgers.append(scenario_ledger)
        stop_valid = False
        if "initial_stop_price" in frame:
            stop_valid = bool(pd.to_numeric(frame["initial_stop_price"], errors="coerce").notna().all())
        candidate_reports.append(
            {
                "candidate_id": candidate_id,
                "source": lineage,
                "side": str(frame["side"].iloc[0]),
                "symbols": sorted(frame["symbol"].unique().tolist()),
                "trade_count": int(len(frame)),
                "funding_coverage_pct": float(100.0 * frame["funding_covered"].mean()),
                "funding_pnl_bps": float(frame["funding_pnl_bps"].fillna(0.0).sum()),
                "configured_cost_parity": "PASS" if lineage["max_abs_source_parity_delta_bps"] <= 1e-6 else "FAIL",
                "protective_stop_coverage": "COMPLETE" if stop_valid else "MISSING",
                "exit_optimization_status": "PENDING_CANDIDATE_SPECIFIC_CAUSAL_RESEARCH",
                "risk_sizing_status": "BLOCKED_UNTIL_STOP_EXIT_SELECTED",
            }
        )
    cost_frame = pd.DataFrame(cost_rows)
    risk_frame = _small_account_matrix(profile, scenarios)
    ledger_frame = pd.concat(normalized_ledgers, ignore_index=True)
    parity_ok = all(item["configured_cost_parity"] == "PASS" for item in candidate_reports)
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "FIVE_STRATEGY_ECONOMIC_OPTIMIZATION_FOUNDATION",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "profile": str(profile_path.relative_to(ROOT)).replace("\\", "/"),
        "profile_sha256": _sha256(profile_path),
        "catalog": str(catalog_path.relative_to(ROOT)).replace("\\", "/"),
        "catalog_sha256": _sha256(catalog_path),
        "candidate_count": len(candidate_reports),
        "decision": "FOUNDATION_READY_EXIT_RISK_RESEARCH_REQUIRED" if parity_ok else "BLOCKED_SOURCE_PARITY_FAILURE",
        "cost_semantics": {
            "fees_are_proportional_to_notional": True,
            "no_fixed_tax_per_trade_is_assumed": True,
            "gross_return_bps": "unlevered price return before fee/slippage/stress",
            "funding_pnl_bps": "historical signed transfer; positive means the position received funding",
            "leverage": "margin-capacity ceiling, not an extra multiplier after risk sizing",
            "small_account_note": "minimum notional and exchange precision are execution filters; no fixed commission floor is invented here",
        },
        "research_contract": profile["research_contract"],
        "selection_policy": profile["selection_policy"],
        "maker_entry_research": profile["maker_entry_research"],
        "candidates": candidate_reports,
        "funding_lineage": funding_lineage,
        "artifacts": {},
    }
    markdown = _markdown(report, cost_frame, risk_frame)
    return report, cost_frame, risk_frame, ledger_frame, markdown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE))
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--cost-csv", default=str(DEFAULT_COST_CSV))
    parser.add_argument("--risk-csv", default=str(DEFAULT_RISK_CSV))
    parser.add_argument("--ledger-csv", default=str(DEFAULT_LEDGER_CSV))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    profile_path = Path(args.profile).resolve()
    report, cost_frame, risk_frame, ledger_frame, markdown = run(profile_path)
    targets = {
        "json": Path(args.save).resolve(),
        "cost_csv": Path(args.cost_csv).resolve(),
        "risk_csv": Path(args.risk_csv).resolve(),
        "ledger_csv": Path(args.ledger_csv).resolve(),
        "markdown": Path(args.markdown).resolve(),
    }
    for path in targets.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    cost_frame.to_csv(targets["cost_csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    risk_frame.to_csv(targets["risk_csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    ledger_frame.to_csv(targets["ledger_csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    targets["markdown"].write_text(markdown, encoding="utf-8")
    report["artifacts"] = {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in targets.items() if key != "json"}
    report["report_hash"] = hashlib.sha256(
        json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    targets["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "candidate_count": report["candidate_count"], "artifacts": {k: str(v) for k, v in targets.items()}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
