# -*- coding: utf-8 -*-
"""Bounded evidence check for the frozen LONG 69k raw signal.

The raw producer is the existing ``long_69k_parent_reconstruction`` module.
Its canonical parent CSV is opened only after the producer has generated its
events, and is used for comparison only.  This module does not create a
strategy, register an experiment, run historical data, or grant observation
or promotion permission.
"""

from __future__ import annotations

import argparse
import builtins
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory import long_69k_parent_reconstruction as raw_parent  # noqa: E402
from analysis.strategy_factory import research_governance  # noqa: E402


VERSION = "long_69k_raw_signal_rescue_v1"
REPORT_NAME = "LONG_69K_RAW_SIGNAL_RESCUE"
EXPECTED_EVENT_COUNT = 250
EXPECTED_ENTRY_DELAY_BARS = 5
SOURCE_LEDGER = raw_parent.SOURCE_LEDGER
DEFAULT_OUTPUT_DIR = ROOT / "analysis/reports/long_69k_raw_signal_rescue_20260912"
REGISTRATION_PATH = ROOT / "analysis/research_protocol/registrations/three_ref_long_raw_signal_rescue_current/registration.json"
CONTRACT_REPORT_NAME = "research_report.json"
BASELINE_COMPARISON_ARTIFACT = ROOT / "analysis/reports/long_69k_parent_reconstruction_20260904.json"
RAW_PRODUCER_PATH = Path(raw_parent.__file__).resolve()

EVENT_COLUMNS = (
    "trade_id",
    "symbol",
    "signal_time",
    "parent_entry_time",
    "parent_entry_price",
    "parent_exit_time",
    "parent_exit_reason",
    "parent_net_return_bps",
    "signal_index",
    "entry_index",
    "exit_index",
    "scheduled_exit_index",
)
TEXT_COLUMNS = ("trade_id", "symbol", "signal_time", "parent_entry_time", "parent_exit_time", "parent_exit_reason")
NUMERIC_COLUMNS = ("parent_entry_price", "parent_net_return_bps")
INDEX_COLUMNS = ("signal_index", "entry_index", "exit_index", "scheduled_exit_index")
NUMERIC_TOLERANCE = 1e-6
REQUIRED_REGISTRATION_INPUTS = {
    "analysis/strategy_factory/long_69k_raw_signal_rescue.py",
    "analysis/strategy_factory/long_69k_parent_reconstruction.py",
    "analysis/strategy_factory/long_50k_combo_circuit_breaker_search.py",
    "analysis/strategy_factory/contextual_regime_research.py",
    "analysis/strategy_factory/long_50k_dynamic_horizon_search.py",
    "analysis/strategy_factory/research_experiment.py",
    "analysis/strategy_factory/long_50k_trade_autopsy.py",
    "analysis/strategy_factory/long_per_symbol_feature_separator_search.py",
    "analysis/strategy_factory/long_per_symbol_temporal_search.py",
    "analysis/strategy_factory/long_alpha_mechanism_grid_research.py",
    "analysis/strategy_factory/regime_mechanism_search.py",
    "analysis/strategy_factory/regime_contract.py",
    "analysis/strategy_factory/event_study_core.py",
    "analysis/strategy_factory/long_50k_combo_extension_validation.py",
    "analysis/strategy_factory/long_50k_combo_extension_probe.py",
    "analysis/strategy_factory/long_50k_loss_gate_combo_search.py",
    "analysis/strategy_factory/long_50k_multiscope_extension_search.py",
    "analysis/strategy_factory/long_50k_rolling_loss_window_search.py",
    "analysis/strategy_factory/long_50k_combo_extension_validation.py",
    "analysis/strategy_factory/long_50k_combo_extension_probe.py",
    "analysis/strategy_factory/long_50k_loss_gate_combo_search.py",
    "analysis/strategy_factory/long_50k_multiscope_extension_search.py",
    "analysis/strategy_factory/long_50k_combo_circuit_breaker_search.py",
    "archive/strategy_surface_overflow_20260903/long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json",
    "archive/strategy_surface_overflow_20260903/long_50k_loss_gate_combo_search_730d_20260828.json",
    "data/microstructure/BTCUSDT_aggtrades_1h.parquet",
    "data/microstructure/ETHUSDT_aggtrades_1h.parquet",
    "data/microstructure/SOLUSDT_aggtrades_1h.parquet",
    "data/futures_context/BTCUSDT_metrics_5m.parquet",
    "data/futures_context/ETHUSDT_metrics_5m.parquet",
    "data/futures_context/SOLUSDT_metrics_5m.parquet",
    "data/futures_context/BTCUSDT_open_interest_1h.parquet",
    "data/futures_context/ETHUSDT_open_interest_1h.parquet",
    "data/futures_context/SOLUSDT_open_interest_1h.parquet",
}


def _validate_registration() -> dict[str, Any]:
    """Validate the immutable registration before any raw generation starts."""

    registration = research_governance.registration(ROOT, REGISTRATION_PATH)
    plan = registration["plan"]
    if plan["candidate_id"] != "LONG_FROZEN_CORE_69K":
        raise ValueError("registration candidate identity mismatch")
    paths = {str(item["path"]) for item in plan["inputs"]}
    missing = sorted(REQUIRED_REGISTRATION_INPUTS - paths)
    if missing:
        raise ValueError(f"registration omits raw generation dependencies: {missing}")
    if plan["baseline"]["path"] != "archive/strategy_surface_overflow_20260903/long_69k_parent_reconstruction_ledger_20260831.csv":
        raise ValueError("registration baseline is not the canonical comparison ledger")
    return registration


def _validate_source_binding(source_csv: str | Path | None, registration: dict[str, Any]) -> Path:
    """Allow only the registered comparison ledger on authoritative paths."""

    expected = research_governance.resolve(ROOT, registration["plan"]["baseline"]["path"])
    declared = expected if source_csv is None else Path(source_csv).resolve()
    resolved = _resolve_archived_artifact(declared).resolve()
    if resolved != expected.resolve():
        raise ValueError(
            "comparison source override is not the registered canonical ledger; "
            "test fixtures must patch this binding explicitly"
        )
    if _sha256(resolved) != registration["plan"]["baseline"]["sha256"]:
        raise ValueError("registered comparison ledger hash drift")
    return resolved


def _environment_payload(registration: dict[str, Any], started_at: str) -> dict[str, Any]:
    return {
        "schema_version": "long_69k_raw_signal_rescue_environment_v1",
        "experiment_id": registration["plan"]["experiment_id"],
        "registration_hash": registration["registration_hash"],
        "started_at": started_at,
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "raw_producer": _relative(RAW_PRODUCER_PATH),
        "pinned_inputs": registration["plan"]["inputs"],
    }


def _same_path(value: Any, target: Path) -> bool:
    if isinstance(value, (str, Path)):
        try:
            return Path(value).resolve() == target.resolve()
        except (OSError, TypeError, ValueError):
            return False
    return False


@contextmanager
def _deny_comparison_reads(target: Path):
    """Deny common file I/O routes to the comparison CSV during generation."""

    original_open = builtins.open
    original_read_csv = pd.read_csv
    original_path_open = Path.open
    original_read_text = Path.read_text
    original_read_bytes = Path.read_bytes

    def guarded_open(file, *args, **kwargs):
        if _same_path(file, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_open(file, *args, **kwargs)

    def guarded_read_csv(filepath_or_buffer, *args, **kwargs):
        if _same_path(filepath_or_buffer, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_read_csv(filepath_or_buffer, *args, **kwargs)

    def guarded_path_open(self, *args, **kwargs):
        if _same_path(self, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_path_open(self, *args, **kwargs)

    def guarded_read_text(self, *args, **kwargs):
        if _same_path(self, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_read_text(self, *args, **kwargs)

    def guarded_read_bytes(self, *args, **kwargs):
        if _same_path(self, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_read_bytes(self, *args, **kwargs)

    builtins.open = guarded_open
    pd.read_csv = guarded_read_csv
    Path.open = guarded_path_open
    Path.read_text = guarded_read_text
    Path.read_bytes = guarded_read_bytes
    try:
        yield
    finally:
        builtins.open = original_open
        pd.read_csv = original_read_csv
        Path.open = original_path_open
        Path.read_text = original_read_text
        Path.read_bytes = original_read_bytes


def _generated_events() -> Any:
    """Delegate to the existing raw producer; kept patchable for offline tests."""

    comparison_path = _resolve_archived_artifact(SOURCE_LEDGER)
    producer_source = inspect.getsource(raw_parent._generated_events)
    if "SOURCE_LEDGER" in producer_source or "_source_events" in producer_source:
        raise RuntimeError("raw producer source references the comparison ledger")
    source_reader = getattr(raw_parent, "_source_events", None)
    if not callable(source_reader):
        raise RuntimeError("raw producer source reader is unavailable for isolation check")

    def comparison_reader_forbidden() -> Any:
        raise RuntimeError("comparison ledger was accessed during raw generation")

    setattr(raw_parent, "_source_events", comparison_reader_forbidden)
    try:
        with _deny_comparison_reads(comparison_path):
            return raw_parent._generated_events()
    finally:
        setattr(raw_parent, "_source_events", source_reader)


def _resolve_archived_artifact(path: Path) -> Path:
    """Reuse the producer's explicit, basename-preserving archive fallback."""

    return raw_parent._resolve_archived_artifact(path)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _rows_hash(frame: pd.DataFrame | None) -> str | None:
    if frame is None:
        return None
    rows = []
    for values in frame.loc[:, EVENT_COLUMNS].itertuples(index=False, name=None):
        rows.append({field: _scalar(value) for field, value in zip(EVENT_COLUMNS, values)})
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalise_events(frame: Any, label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        try:
            frame = pd.DataFrame(frame)
        except Exception as exc:  # pragma: no cover - defensive boundary
            raise ValueError(f"{label} events are not tabular: {exc}") from exc
    missing = sorted(set(EVENT_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} events lack required columns: {missing}")

    result = frame.loc[:, EVENT_COLUMNS].copy()
    for field in ("trade_id", "symbol", "parent_exit_reason"):
        if result[field].isna().any():
            raise ValueError(f"{label} events contain missing {field}")
        result[field] = result[field].astype(str)
    result["symbol"] = result["symbol"].str.upper()
    if result["trade_id"].duplicated().any():
        raise ValueError(f"{label} events contain duplicate trade_id")

    for field in ("signal_time", "parent_entry_time", "parent_exit_time"):
        parsed = pd.to_datetime(result[field], errors="coerce", utc=True)
        if parsed.isna().any():
            raise ValueError(f"{label} events contain invalid {field}")
        result[field] = [stamp.isoformat() for stamp in parsed]

    for field in NUMERIC_COLUMNS + INDEX_COLUMNS:
        values = pd.to_numeric(result[field], errors="coerce")
        if values.isna().any() or not values.map(lambda value: math.isfinite(float(value))).all():
            raise ValueError(f"{label} events contain invalid {field}")
        if field in INDEX_COLUMNS and not (values % 1 == 0).all():
            raise ValueError(f"{label} events contain non-integer {field}")
        result[field] = values.astype("int64" if field in INDEX_COLUMNS else "float64")

    return result.sort_values("trade_id", kind="stable").reset_index(drop=True)


def _load_comparison_source(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"missing comparison CSV: {path}")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"could not parse comparison CSV {path}: {exc}") from exc
    return _normalise_events(frame, "comparison source")


def _delay_evidence(frame: pd.DataFrame | None, label: str, error: str | None = None) -> dict[str, Any]:
    if frame is None:
        return {
            "status": "FAIL",
            "label": label,
            "expected_bars": EXPECTED_ENTRY_DELAY_BARS,
            "event_count": None,
            "exact_count": 0,
            "unique_delays": [],
            "reason": error or "events unavailable",
        }
    delays = (frame["entry_index"] - frame["signal_index"]).astype(int)
    unique = sorted(int(value) for value in delays.unique().tolist())
    exact_count = int((delays == EXPECTED_ENTRY_DELAY_BARS).sum())
    passed = len(frame) == EXPECTED_EVENT_COUNT and exact_count == EXPECTED_EVENT_COUNT
    return {
        "status": "PASS" if passed else "FAIL",
        "label": label,
        "expected_bars": EXPECTED_ENTRY_DELAY_BARS,
        "event_count": int(len(frame)),
        "exact_count": exact_count,
        "unique_delays": unique,
        "reason": "all event entry indices are exactly signal index + 5" if passed else "entry delay is not exactly 5 for all 250 events",
    }


def _compare_events(source: pd.DataFrame, generated: pd.DataFrame) -> list[dict[str, Any]]:
    source_by_id = source.set_index("trade_id", drop=False)
    generated_by_id = generated.set_index("trade_id", drop=False)
    mismatches: list[dict[str, Any]] = []
    for trade_id in sorted(set(source_by_id.index) | set(generated_by_id.index)):
        expected = source_by_id.loc[trade_id] if trade_id in source_by_id.index else None
        actual = generated_by_id.loc[trade_id] if trade_id in generated_by_id.index else None
        if expected is None or actual is None:
            mismatches.append({"trade_id": str(trade_id), "field": "presence", "expected": expected is not None, "actual": actual is not None})
            continue
        for field in EVENT_COLUMNS[1:]:
            left, right = _scalar(expected[field]), _scalar(actual[field])
            if field in NUMERIC_COLUMNS:
                equal = abs(float(left) - float(right)) <= NUMERIC_TOLERANCE
            else:
                equal = left == right
            if not equal:
                mismatches.append({"trade_id": str(trade_id), "field": field, "expected": left, "actual": right})
    return mismatches


def _artifact(path: Path, *, comparison_only: bool = False) -> dict[str, Any]:
    resolved = path.resolve()
    exists = resolved.is_file()
    return {
        "path": _relative(resolved),
        "exists": exists,
        "sha256": _sha256(resolved),
        "comparison_only": comparison_only,
    }


def build_report(
    source_csv: str | Path | None = None,
    report_json_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
    *,
    started_at: str | None = None,
    registration: dict[str, Any] | None = None,
    environment_path: Path | None = None,
) -> dict[str, Any]:
    """Build fail-closed raw-signal evidence without writing research state."""

    validated_registration = _validate_registration()
    if registration is not None and registration.get("registration_hash") != validated_registration.get("registration_hash"):
        raise ValueError("caller-supplied registration does not match the canonical registration")
    registration = validated_registration
    run_started_at = started_at or datetime.now(timezone.utc).isoformat()
    _validate_source_binding(source_csv, registration)
    errors: list[str] = []
    generated: pd.DataFrame | None = None
    scheduler: Any = {}
    generator_ok = False

    # This call intentionally precedes all comparison-source resolution/read.
    try:
        produced = _generated_events()
        if isinstance(produced, tuple) and len(produced) == 2:
            produced, scheduler = produced
        generated = _normalise_events(produced, "raw generator")
        generator_ok = True
    except Exception as exc:
        errors.append(f"raw generator: {type(exc).__name__}: {exc}")

    declared_source = Path(source_csv) if source_csv is not None else Path(SOURCE_LEDGER)
    try:
        resolved_source = _resolve_archived_artifact(declared_source)
    except Exception as exc:
        resolved_source = declared_source
        errors.append(f"comparison source resolution: {type(exc).__name__}: {exc}")

    source: pd.DataFrame | None = None
    source_error: str | None = None
    try:
        source = _load_comparison_source(resolved_source)
    except Exception as exc:
        source_error = f"{type(exc).__name__}: {exc}"
        errors.append(f"comparison source: {source_error}")

    generated_error = next((item for item in errors if item.startswith("raw generator:")), None)
    generated_delay = _delay_evidence(generated, "generated", generated_error)
    source_delay = _delay_evidence(source, "comparison source", source_error)
    count_pass = (
        generated is not None
        and source is not None
        and len(generated) == EXPECTED_EVENT_COUNT
        and len(source) == EXPECTED_EVENT_COUNT
    )

    mismatches: list[dict[str, Any]] = []
    if generated is not None and source is not None:
        mismatches = _compare_events(source, generated)
    parity_pass = generated is not None and source is not None and not mismatches
    mismatch_by_field: dict[str, int] = {}
    for mismatch in mismatches:
        field = str(mismatch["field"])
        mismatch_by_field[field] = mismatch_by_field.get(field, 0) + 1

    raw_input_based = bool(
        raw_parent.__name__ == "analysis.strategy_factory.long_69k_parent_reconstruction"
        and callable(getattr(raw_parent, "_generated_events", None))
    )
    comparison_only = True
    delay_pass = generated_delay["status"] == "PASS" and source_delay["status"] == "PASS"
    raw_pass = bool(raw_input_based and comparison_only and generator_ok and count_pass and parity_pass and delay_pass)

    report_path = Path(report_json_path) if report_json_path is not None else DEFAULT_OUTPUT_DIR / "report.json"
    markdown_file = Path(markdown_path) if markdown_path is not None else DEFAULT_OUTPUT_DIR / "README.md"
    source_artifact = _artifact(resolved_source, comparison_only=True)
    source_artifact.update(
        {
            "declared_path": _relative(declared_source),
            "resolved_path": _relative(resolved_source),
            "row_count": int(len(source)) if source is not None else None,
            "source_kind": "canonical_raw_parent_comparison_csv",
        }
    )
    producer_artifact = _artifact(RAW_PRODUCER_PATH)
    producer_artifact.update(
        {
            "function": "long_69k_parent_reconstruction._generated_events",
            "raw_input_based": raw_input_based,
            "used_for_generation": True,
        }
    )

    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": REPORT_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "started_at": run_started_at,
        "registration": {
            "path": _relative(REGISTRATION_PATH),
            "sha256": _sha256(REGISTRATION_PATH),
            "registration_hash": registration.get("registration_hash"),
        },
        "status": "RESEARCH_MORE",
        "overall": "RESEARCH_MORE",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "shadow_observation": False,
        "live_promotion": False,
        "promotion_allowed": False,
        "observation_permission": "NOT_GRANTED",
        "identity": {"candidate_id": "LONG_FROZEN_CORE_69K", "variant": "canonical_raw_parent", "side": "LONG"},
        "generation_order": ["raw_producer._generated_events", "comparison_source_csv_load"],
        "artifacts": {
            "raw_producer_module": producer_artifact,
            "comparison_source_csv": source_artifact,
            "report_json": {"path": _relative(report_path)},
            "markdown": {"path": _relative(markdown_file)},
            "environment": {"path": _relative(environment_path)} if environment_path is not None else None,
        },
        "hashes": {
            "raw_producer_module_sha256": producer_artifact["sha256"],
            "comparison_source_csv_sha256": source_artifact["sha256"],
            "generated_event_rows_sha256": _rows_hash(generated),
            "comparison_event_rows_sha256": _rows_hash(source),
        },
        "counts": {
            "expected": EXPECTED_EVENT_COUNT,
            "generated": int(len(generated)) if generated is not None else None,
            "comparison_source": int(len(source)) if source is not None else None,
            "pass": count_pass,
        },
        "entry_delay": {
            "expected_bars": EXPECTED_ENTRY_DELAY_BARS,
            "generated": generated_delay,
            "comparison_source": source_delay,
            "pass": delay_pass,
        },
        "parity": {
            "status": "PASS" if parity_pass else "FAIL",
            "exact": parity_pass,
            "mismatch_count": int(len(mismatches)),
            "mismatch_by_field": mismatch_by_field,
            "mismatches": mismatches[:100],
        },
        "raw_reproduction": {
            "status": "PASS" if raw_pass else "FAIL",
            "criteria": {
                "generator_raw_input_based": raw_input_based,
                "generator_invocation": generator_ok,
                "source_comparison_only": comparison_only,
                "event_count_250": count_pass,
                "exact_event_parity": parity_pass,
                "entry_delay_exactly_5": delay_pass,
            },
            "reason": "raw producer output is an exact 250-event, N+5 comparison match" if raw_pass else "raw reproduction failed closed; resolve source, schema, count, delay, or parity evidence",
        },
        "independent_signal": {
            "status": "NOT_VALIDATED",
            "reason": "This calls the existing raw producer and compares its output to a canonical ledger; it is not a second signal implementation.",
        },
        "errors": errors,
        "scheduler": scheduler,
        "decision": {
            "status": "RESEARCH_MORE",
            "reason": "Technical raw reproduction evidence is bounded and research-only; independent signal validation and any promotion decision remain unresolved." if raw_pass else "Comparison evidence is incomplete or mismatched; keep the raw signal non-comparable and research-only until resolved.",
        },
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    counts = report["counts"]
    delays = report["entry_delay"]
    parity = report["parity"]
    source = report["artifacts"]["comparison_source_csv"]
    producer = report["artifacts"]["raw_producer_module"]
    lines = [
        "# Long 69k raw signal rescue evidence",
        "",
        f"Overall: **{report['overall']}**  ",
        f"Raw reproduction: **{report['raw_reproduction']['status']}**  ",
        f"Independent signal: **{report['independent_signal']['status']}**",
        "",
        f"Events: expected `{counts['expected']}`, generated `{counts['generated']}`, comparison source `{counts['comparison_source']}`.",
        f"Entry delay: generated `{delays['generated']['unique_delays']}`, source `{delays['comparison_source']['unique_delays']}`; expected exactly `{EXPECTED_ENTRY_DELAY_BARS}` bars.",
        f"Parity: **{parity['status']}**, mismatches `{parity['mismatch_count']}`.",
        "",
        "## Artifacts",
        "",
        f"- Raw producer: `{producer['path']}` (SHA-256 `{producer['sha256']}`)",
        f"- Comparison CSV declared: `{source['declared_path']}`",
        f"- Comparison CSV resolved: `{source['resolved_path']}` (SHA-256 `{source['sha256']}`)",
        f"- JSON: `{report['artifacts']['report_json']['path']}`",
        f"- Markdown: `{report['artifacts']['markdown']['path']}`",
        "",
        "The canonical CSV is comparison-only. This artifact does not create a candidate, shadow bundle, live configuration, or promotion permission.",
    ]
    if parity["mismatch_count"]:
        lines.extend(["", "First mismatch:", "", f"`{json.dumps(parity['mismatches'][0], ensure_ascii=False, sort_keys=True, default=str)}`"])
    if report["errors"]:
        lines.extend(["", "Errors:", "", *[f"- {error}" for error in report["errors"]]])
    return "\n".join(lines) + "\n"


def _contract_reference(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {"path": _relative(resolved), "sha256": _sha256(resolved)}


def build_contract_report(report: dict[str, Any], report_path: Path, markdown_path: Path, environment_path: Path) -> dict[str, Any]:
    """Wrap the rescue evidence in the mandatory report contract.

    The zero-valued diagnostic windows are deliberate: this run is a bounded
    provenance check, not a new economic validation. Every scientific gate
    remains unresolved and the report cannot grant observation or promotion.
    """

    trial_id = "long_69k_raw_signal_rescue_trial_1"
    unresolved = {
        name: {
            "status": "NOT_VALIDATED",
            "reason": "This bounded rescue run proves only raw reproduction; the fixed scientific gate is outside its scope.",
        }
        for name in (
            "causality", "data_coverage", "ledger_arithmetic", "walk_forward",
            "monte_carlo", "timing_controls", "cost_stress", "independent_signal",
            "portfolio_risk",
        )
    }
    return {
        "schema_version": "research_report_v1",
        "experiment_id": REGISTRATION_PATH.parent.name,
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "candidate_version": "legacy_parent_reference_20260907_v6",
        "registration": _contract_reference(REGISTRATION_PATH),
        "started_at": report["started_at"],
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "training_pnl_included_in_headline": False,
        "ledger_dimensions": {
            "scenario_id": "long_69k_raw_signal_reproduction_only",
            "engine": "existing_raw_producer_event_replay",
        },
        "selected_trial_id": trial_id,
        "trials": [{"trial_id": trial_id, "status": "RESEARCH_MORE", "artifact": _contract_reference(report_path)}],
        "artifacts": {
            "ledger": _contract_reference(Path(report["artifacts"]["comparison_source_csv"]["resolved_path"])),
            "baseline_comparison": _contract_reference(BASELINE_COMPARISON_ARTIFACT),
            "environment": _contract_reference(environment_path),
            "human_report": _contract_reference(markdown_path),
        },
        "metrics": {
            window: {
                "return_basis": "unlevered_fixed_notional_bps",
                "trade_count": 0,
                "net_bps": 0.0,
                "gross_winner_bps": 0.0,
                "gross_loser_bps": 0.0,
                "max_dd_bps": 0.0,
            }
            for window in ("train_diagnostic", "evaluation", "holdout", "recent_120d")
        },
        "checks": unresolved,
        "rescue_evidence": {
            "raw_reproduction_status": report["raw_reproduction"]["status"],
            "raw_reproduction_artifact": _contract_reference(report_path),
            "independent_signal_status": report["independent_signal"]["status"],
            "overall": "RESEARCH_MORE",
        },
        "conclusion": "LONG 69K raw producer exact event reproduction is recorded separately, but independent signal, causality, walk-forward, timing, Monte Carlo, cost-stress and portfolio gates remain NOT_VALIDATED. This contract does not grant shadow observation or live promotion.",
    }


def run(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    source_csv: str | Path | None = None,
    report_json_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write the bounded JSON/Markdown evidence bundle and return its report."""

    directory = Path(output_dir)
    report_path = Path(report_json_path) if report_json_path is not None else directory / "report.json"
    markdown_file = Path(markdown_path) if markdown_path is not None else directory / "README.md"
    directory.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    registration = _validate_registration()
    _validate_source_binding(source_csv, registration)
    environment_path = directory / "environment.json"
    environment_path.write_text(
        json.dumps(_environment_payload(registration, started_at), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = build_report(
        source_csv,
        report_path,
        markdown_file,
        started_at=started_at,
        registration=registration,
        environment_path=environment_path,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_file.write_text(render_markdown(report), encoding="utf-8")
    report["artifacts"]["markdown"]["sha256"] = _sha256(markdown_file)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    contract_path = directory / CONTRACT_REPORT_NAME
    contract = build_contract_report(report, report_path, markdown_file, environment_path)
    contract_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    research_governance.validate_report(contract, ROOT)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--source-csv", default=None, help="explicit comparison CSV override; default is the canonical parent ledger")
    parser.add_argument("--save", default=None, help="JSON path override")
    parser.add_argument("--markdown", default=None, help="Markdown path override")
    args = parser.parse_args(argv)
    report = run(args.output_dir, args.source_csv, args.save, args.markdown)
    print(json.dumps({"status": report["raw_reproduction"]["status"], "overall": report["overall"], "report": report["artifacts"]["report_json"]["path"]}, ensure_ascii=False))
    return 0 if report["raw_reproduction"]["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
