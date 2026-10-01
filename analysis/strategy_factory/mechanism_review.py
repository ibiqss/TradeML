# -*- coding: utf-8 -*-
"""Review gate for pre-strategy market mechanisms."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame  # noqa: E402
from analysis.strategy_factory.mechanism import (  # noqa: E402
    MechanismReviewResult,
    MechanismSpec,
    NextAction,
    load_mechanisms,
    load_negative_evidence,
    negative_evidence_ids,
    normalize_required_data,
    validate_mechanism,
)
from analysis.strategy_factory.research_contracts import mechanism_artifact_hash  # noqa: E402
from data.futures_context import context_file_candidates  # noqa: E402
from data.historical_loader import historical_file_candidates, load_historical_ohlcv  # noqa: E402
from data.microstructure import aggtrade_output_path  # noqa: E402
from data.orderbook_context import bookdepth_output_path  # noqa: E402


DEFAULT_MECHANISM_DIR = Path("analysis/strategy_factory/mechanisms")
DEFAULT_NEGATIVE_EVIDENCE = Path("analysis/strategy_factory/negative_evidence.json")
DEFAULT_REPORT = Path("analysis/reports/mechanism_review_report.json")


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return value


def discover_available_features(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    futures_context_dir: str | Path = "data/futures_context",
    microstructure_dir: str | Path = "data/microstructure",
    spot_microstructure_dir: str | Path = "data/microstructure_spot",
    orderbook_context_dir: str | Path = "data/orderbook_context",
) -> set[str]:
    data_path = Path(data_dir)
    context_path = Path(futures_context_dir)
    available = {"HISTORICAL_STORAGE"}
    symbol_key = symbol.upper().replace("/USDT", "").replace("USDT", "")
    for path in data_path.glob("*USDT_1h.parquet"):
        peer = path.stem.removesuffix("_1h").removesuffix("USDT")
        if peer:
            available.add(f"{peer}_1H_OHLCV")
    for path in data_path.glob("*USDT_1h.csv"):
        peer = path.stem.removesuffix("_1h").removesuffix("USDT")
        if peer:
            available.add(f"{peer}_1H_OHLCV")
    if any(path.exists() for path in historical_file_candidates(symbol_key, data_path)):
        available.add(f"{symbol_key}_1H_OHLCV")
    if any(path.exists() for path in historical_file_candidates("BTC", data_path)):
        available.add("BTC_1H_OHLCV")
    if any(path.exists() for path in historical_file_candidates("ETH", data_path)):
        available.add("ETH_1H_OHLCV")
    if any(path.exists() for path in context_file_candidates(symbol_key, "funding", context_dir=context_path)):
        available.add("FUNDING")
        available.add("FUTURES_CONTEXT")
    if any(path.exists() for path in context_file_candidates(symbol_key, "premium_index", context_dir=context_path)):
        available.add("PREMIUM_INDEX")
        available.add("FUTURES_CONTEXT")
    if aggtrade_output_path(symbol_key, context_dir=microstructure_dir).exists():
        available.add("MICROSTRUCTURE")
    if aggtrade_output_path(
        symbol_key,
        context_dir=spot_microstructure_dir,
    ).exists():
        available.add("SPOT_MICROSTRUCTURE")
    if bookdepth_output_path(
        symbol_key,
        context_dir=orderbook_context_dir,
    ).exists():
        available.add("ORDER_BOOK")
    if Path("data/spot_historical/BTCUSDT_1h.parquet").exists():
        available.add("BTC_SPOT_1H")
    if len(list(Path("data/delivery_futures").glob("BTCUSD_*_1h.parquet"))) >= 8:
        available.add("BTC_COIN_M_DELIVERY_1H")
    try:
        raw = load_historical_ohlcv(symbol, data_path, index=True)
        features = build_feature_frame(raw)
        available.add("FEATURE_LAYER")
        available.update(str(col).upper() for col in features.columns)
    except Exception:
        pass
    return {normalize_required_data(item) for item in available}


def _valid_negative_evidence_supersession(value: Any) -> tuple[bool, list[str]]:
    required = (
        "prior_mechanism_id",
        "changed_data",
        "changed_event_definition",
        "why_prior_failure_no_longer_applies",
        "reviewer_note",
    )
    if not isinstance(value, dict):
        return False, list(required)
    missing = [field for field in required if not value.get(field)]
    return not missing, missing


def _valid_observable_feature_contract(spec: dict[str, Any]) -> tuple[bool, list[str]]:
    missing: list[str] = []
    pressure_features = spec.get("observable_pressure_features")
    release_features = spec.get("release_trigger_features")
    autopsy_plan = spec.get("autopsy_plan")

    if not isinstance(pressure_features, list) or not pressure_features:
        missing.append("observable_pressure_features")
    if not isinstance(release_features, list) or not release_features:
        missing.append("release_trigger_features")
    if not isinstance(autopsy_plan, dict) or not autopsy_plan:
        missing.append("autopsy_plan")
    else:
        if not isinstance(autopsy_plan.get("primary_failure_questions"), list) or not autopsy_plan.get("primary_failure_questions"):
            missing.append("autopsy_plan.primary_failure_questions")
        if not isinstance(autopsy_plan.get("allowed_breakdowns"), list):
            missing.append("autopsy_plan.allowed_breakdowns")
        if autopsy_plan.get("refinement_requires_new_review") is not True:
            missing.append("autopsy_plan.refinement_requires_new_review")
    return not missing, missing


def review_mechanism(
    spec: dict[str, Any],
    available_features: set[str],
    *,
    negative_evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    complete, missing_fields = validate_mechanism(spec)
    mechanism_id = str(spec.get("id", ""))
    if not complete:
        result = MechanismReviewResult(
            mechanism_id=mechanism_id,
            status="REJECTED",
            next_action=NextAction.MECHANISM_REJECTED,
            missing_fields=missing_fields,
            missing_data=(),
            reason="MISSING_REQUIRED_MECHANISM_FIELDS",
        ).to_dict()
        result["mechanism_sha256"] = mechanism_artifact_hash(spec)
        return result

    measurable, missing_contract = _valid_observable_feature_contract(spec)
    if not measurable:
        result = MechanismReviewResult(
            mechanism_id=mechanism_id,
            status="REJECTED",
            next_action=NextAction.MECHANISM_REJECTED,
            missing_fields=tuple(missing_contract),
            missing_data=(),
            reason="MISSING_OBSERVABLE_MECHANISM_CONTRACT",
        ).to_dict()
        result["mechanism_sha256"] = mechanism_artifact_hash(spec)
        return result

    mechanism = MechanismSpec(spec)
    required = mechanism.required_data()
    missing_data = tuple(sorted(required - set(available_features)))
    if missing_data:
        result = MechanismReviewResult(
            mechanism_id=mechanism.id,
            status="BLOCKED",
            next_action=NextAction.NEEDS_DATA,
            missing_fields=(),
            missing_data=missing_data,
            reason="REQUIRED_DATA_NOT_AVAILABLE",
        ).to_dict()
        result["mechanism_sha256"] = mechanism_artifact_hash(spec)
        return result

    evidence = negative_evidence or []
    duplicate_warning = mechanism.id in negative_evidence_ids(evidence)
    supersession_valid, supersession_missing = _valid_negative_evidence_supersession(
        spec.get("supersedes_negative_evidence")
    )
    if duplicate_warning and not supersession_valid:
        result = MechanismReviewResult(
            mechanism_id=mechanism.id,
            status="REJECTED",
            next_action=NextAction.MECHANISM_REJECTED,
            missing_fields=(),
            missing_data=(),
            reason="DUPLICATE_NEGATIVE_EVIDENCE",
        ).to_dict()
        result["mechanism_sha256"] = mechanism_artifact_hash(spec)
        result["duplicate_negative_evidence_warning"] = True
        result["required_override"] = "supersedes_negative_evidence"
        result["supersedes_negative_evidence_missing_fields"] = supersession_missing
        return result

    result = MechanismReviewResult(
        mechanism_id=mechanism.id,
        status="REVIEW_READY",
        next_action=NextAction.RUN_MECHANISM_DIAGNOSTICS,
        missing_fields=(),
        missing_data=(),
        reason="MECHANISM_MEASURABLE_REQUIRES_DIAGNOSTICS",
    ).to_dict()
    result["mechanism_sha256"] = mechanism_artifact_hash(spec)
    result["duplicate_negative_evidence_warning"] = bool(duplicate_warning)
    return result


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    mechanism_dir: str | Path = DEFAULT_MECHANISM_DIR,
    negative_evidence_path: str | Path = DEFAULT_NEGATIVE_EVIDENCE,
    futures_context_dir: str | Path = "data/futures_context",
    microstructure_dir: str | Path = "data/microstructure",
    spot_microstructure_dir: str | Path = "data/microstructure_spot",
    orderbook_context_dir: str | Path = "data/orderbook_context",
) -> dict[str, Any]:
    mechanisms = load_mechanisms(mechanism_dir)
    available = discover_available_features(
        symbol,
        data_dir,
        futures_context_dir,
        microstructure_dir,
        spot_microstructure_dir,
        orderbook_context_dir,
    )
    negative = load_negative_evidence(negative_evidence_path)
    reviews = [
        review_mechanism(item, available, negative_evidence=negative)
        for item in mechanisms
    ]
    counts: dict[str, int] = {}
    for row in reviews:
        action = str(row.get("next_action"))
        counts[action] = counts.get(action, 0) + 1
    return {
        "schema_version": "mechanism_review_v1",
        "report": "SOL_MECHANISM_REVIEW",
        "generated_at_utc": utc_run_id("mechanism_review", symbol, "1h"),
        "symbol": symbol.upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism_dir": str(mechanism_dir),
        "futures_context_dir": str(futures_context_dir),
        "microstructure_dir": str(microstructure_dir),
        "spot_microstructure_dir": str(spot_microstructure_dir),
        "orderbook_context_dir": str(orderbook_context_dir),
        "available_features": sorted(available),
        "mechanism_count": len(mechanisms),
        "next_action_counts": counts,
        "reviews": reviews,
        "negative_evidence": negative,
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "mechanism_count": report.get("mechanism_count"),
        "next_action_counts": report.get("next_action_counts"),
        "strategy_candidate_generation": report.get("strategy_candidate_generation"),
    }


def print_summary(report: dict[str, Any]) -> None:
    print(
        f"{report['report']} | {report['symbol']} | "
        f"mechanisms={report['mechanism_count']}"
    )
    for row in report.get("reviews", []):
        print(f"  {row['mechanism_id']}: {row['next_action']} | {row['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Review mechanism candidates before blueprint creation")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--mechanism-dir", default=str(DEFAULT_MECHANISM_DIR))
    parser.add_argument("--negative-evidence", default=str(DEFAULT_NEGATIVE_EVIDENCE))
    parser.add_argument("--futures-context-dir", default="data/futures_context")
    parser.add_argument("--microstructure-dir", default="data/microstructure")
    parser.add_argument("--spot-microstructure-dir", default="data/microstructure_spot")
    parser.add_argument("--orderbook-context-dir", default="data/orderbook_context")
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(
        symbol=args.symbol,
        data_dir=args.data_dir,
        mechanism_dir=args.mechanism_dir,
        negative_evidence_path=args.negative_evidence,
        futures_context_dir=args.futures_context_dir,
        microstructure_dir=args.microstructure_dir,
        spot_microstructure_dir=args.spot_microstructure_dir,
        orderbook_context_dir=args.orderbook_context_dir,
    )
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("mechanism_review", args.symbol, "1h"),
            run_type="mechanism_review",
            symbol=args.symbol,
            timeframe="1h",
            data_dir=Path(args.data_dir),
            script="analysis/strategy_factory/mechanism_review.py",
            params={
                "mechanism_dir": args.mechanism_dir,
                "negative_evidence": args.negative_evidence,
                "futures_context_dir": args.futures_context_dir,
                "microstructure_dir": args.microstructure_dir,
                "spot_microstructure_dir": args.spot_microstructure_dir,
                "orderbook_context_dir": args.orderbook_context_dir,
                "research_only": True,
            },
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
