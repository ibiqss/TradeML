"""Auditable, non-promoting gate report for the active strategy catalog.

This is the strategy-side counterpart of the dashboard read model.  It does
not optimise, promote, start shadow, or place orders.  It separates:

 * reported research gates (walk-forward, Monte Carlo, holdout, timing and stress),
* an arithmetic recomputation from each immutable trade artifact,
* raw data-file lineage checks, and
* genuinely external validation (VectorBT/Backtrader), which can only be
  PASS when those packages are importable.

The distinction is intentional: a profitable report is not proof that its
signal was independently regenerated.  Missing evidence remains BLOCKED and
is never inferred from a filename or from a fill replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# Allow the file to be invoked both as ``python -m`` and as a script from the
# repository root (the latter is how the deployment/test matrix calls it).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.research_experiment import normalize_frame
from analysis.strategy_factory.event_study_core import DEFAULT_INITIAL_EQUITY_BPS
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.research_governance import _declared_artifact, _first_artifact
from tools.validation_environment import build_report as build_environment_report


CATALOG = ROOT / "analysis/reports/strategy_surface_20260903.json"
DEFAULT_SAVE = ROOT / "analysis/reports/strategy_gate_audit_20260904.json"
DEFAULT_MD = ROOT / "analysis/reports/strategy_gate_audit_20260904.md"
LEGACY_CATALOG_ID = "strategy_surface_20260903"
CURRENT_SHADOW_ROSTER = frozenset({
    "LONG_FROZEN_CORE_69K",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96",
})

SOURCE_REPORTS = {
    "LONG_FROZEN_CORE_69K": "analysis/reports/long_69k_raw_parent_reference_20260904.json",
    "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER": "analysis/reports/sideways_long_barrier_classifier_u500_d300_q70_h48_c6_p36_730d_20260903.json",
    "LONG_TRANSITION_BARRIER_PATH_CLASSIFIER": "analysis/reports/transition_long_barrier_classifier_u500_d300_q70_h48_c0_p36_730d_20260903.json",
    "SHORT_70K_SIDEWAYS_FEATURE_GUARD": "archive/strategy_surface_overflow_20260903/short_70k_sideways_peer_rpge40_atrge20_h72_latency254_mc10000_20260902.json",
    "SHORT_70K_TARGETED_CAUSAL_RANKER": "archive/strategy_surface_overflow_20260903/short_70k_targeted_transition_h96_q70_symbol_latency_2_4_4_mc10000_1h_730d_20260902.json",
}
EXPECTED_LEGACY_CATALOG_IDS = frozenset(SOURCE_REPORTS)

REPLAY_COMMANDS = {
    "LONG_FROZEN_CORE_69K": "analysis/strategy_factory/long_69k_parent_reconstruction.py",
    "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER": "tools/validate_sideways_long_barrier_classifier_loss_pause.py --up-bps 500 --down-bps 300 --horizon 48 --quantile 0.70 --confirmation-delay 6 --pause-hours 36 --scope-days 730",
    "LONG_TRANSITION_BARRIER_PATH_CLASSIFIER": "tools/validate_transition_long_barrier_classifier_loss_pause.py --regime TRANSITION --up-bps 500 --down-bps 300 --horizon 48 --quantile 0.70 --confirmation-delay 0 --pause-hours 36 --scope-days 730",
    "SHORT_70K_SIDEWAYS_FEATURE_GUARD": "tools/evaluate_sideways_feature_guard.py --horizon 72 --rank-quantile 0.80 --feature peer_basket_return_24 --direction ge --guard-quantile 0.20 --guard-symbols BTC,ETH,SOL --extra-guard range_position48:ge:0.40 --extra-guard atr_rank_240:ge:0.20 --latency-map BTC:2,ETH:5,SOL:4",
    "SHORT_70K_TARGETED_CAUSAL_RANKER": "tools/evaluate_ranker_candidate.py --regime TRANSITION --horizon 96 --quantile 0.70 --latency-map BTC:2,ETH:4,SOL:4",
}

# A package import is not a replay.  These manifests are produced only by the
# explicit raw-signal replay runner after it has executed the candidate
# adapter and recorded the input/output hashes.  Keeping the paths declared
# here prevents a saved fill ledger from being mistaken for signal evidence.
RAW_REPLAY_ARTIFACTS = {
    candidate_id: f"analysis/reports/independent_signal_replays/{candidate_id.lower()}_raw_replay.json"
    for candidate_id in REPLAY_COMMANDS
    if candidate_id != "LONG_FROZEN_CORE_69K"
}

SAME_IMPLEMENTATION_EVIDENCE_KIND = "same_implementation_reproducibility"
CORE_HISTORICAL_IDENTITIES = frozenset({"long_69k_parent_core_v1"})
SHADOW_OBSERVATION_ALLOWED = "ALLOWED_WITH_VALIDATION_CAVEAT"

# ``research_governance.CHECKS`` contains the nine protocol checks, while the
# historical gate reports also expose performance summaries as named gates.
# Keep the latter in an explicit local registry so a copied ``status=PASS``
# can never be accepted merely because the key happens to be in ``gates``.
# The method names for these summary gates are deliberately canonical and
# stable: their evidence bodies are validated by the corresponding
# ``PASS_EVIDENCE_MARKERS`` entry in research_governance.
PERFORMANCE_GATE_REGISTRY = {
    "minimum_closed_trades": {
        "check_id": "minimum_closed_trades",
        "method": "minimum_closed_trade_count",
        "measurement": "trade_count",
    },
    "full_pf": {
        "check_id": "full_pf",
        "method": "full_sample_profit_factor",
        "measurement": "profit_factor",
    },
    "recent_positive": {
        "check_id": "recent_positive",
        "method": "recent_120d_positive_net_bps",
        "measurement": "net_bps",
    },
    "holdout_positive": {
        "check_id": "holdout_positive",
        "method": "holdout_positive_net_bps",
        "measurement": "net_bps",
    },
    "stress_positive": {
        "check_id": "stress_positive",
        "method": "cost_stress_positive_net_bps",
        "measurement": "net_bps",
    },
    "max_drawdown": {
        "check_id": "max_drawdown",
        "method": "maximum_drawdown_below_threshold",
        "measurement": "max_drawdown_bps",
    },
}

PERFORMANCE_GATE_MEASUREMENTS = {
    "minimum_closed_trades": "trade_count",
    "full_pf": "profit_factor",
    "recent_positive": "net_bps",
    "holdout_positive": "net_bps",
    "stress_positive": "net_bps",
    "max_drawdown": "max_drawdown_bps",
}

# This is the audit-side view of the fixed research matrix.  Keeping the
# complete list here prevents an omitted key from silently disappearing from
# the aggregate research decision.
REQUIRED_RESEARCH_GATE_KEYS = (
    "causality",
    "data_coverage",
    "ledger_arithmetic",
    "minimum_closed_trades",
    "full_pf",
    "recent_positive",
    "holdout_positive",
    "stress_positive",
    "max_drawdown",
    "walk_forward",
    "monte_carlo",
    "timing_controls",
    "cost_stress",
    "independent_signal",
    "portfolio_risk",
    "random_p90_beaten",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _project_path(raw_path: Any) -> Path | None:
    """Resolve a manifest path without allowing it to escape the project."""

    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    try:
        path = (ROOT / raw_path).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            return None
    except (OSError, ValueError):
        return None
    return path


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def _registration_contract(
    result: dict[str, Any],
    *,
    candidate_id: str | None,
    candidate_version: str | None,
    registration_ref: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate the complete canonical registration/plan contract.

    The audit used to reconstruct only the registration and plan hashes.  That
    is insufficient because a hash-valid registration can still omit required
    plan fields or reference malformed inputs.  Delegate the authoritative
    shape/content checks to ``research_governance.registration`` and keep the
    explicit reference check here so a report cannot point at an unverified
    byte sequence.
    """

    if not isinstance(registration_ref, dict):
        return {
            "status": "NOT_REGISTERED",
            "registration_hash": None,
            "path": None,
            "reason": "canonical registration reference is missing",
        }
    raw_path = registration_ref.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        return {
            "status": "BLOCKED",
            "registration_hash": None,
            "path": raw_path if isinstance(raw_path, str) else None,
            "reason": "canonical registration path is missing",
        }
    try:
        path = (ROOT / raw_path).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            raise ValueError("registration is outside the research root or missing")
        declared_file_hash = registration_ref.get("sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", str(declared_file_hash or "")):
            raise ValueError("registration reference requires a SHA-256 hash")
        if _sha256(path) != declared_file_hash:
            raise ValueError("registration reference hash mismatch")
        from analysis.strategy_factory.research_governance import registration as validate_registration

        registration = validate_registration(ROOT, path)
        plan = registration.get("plan") if isinstance(registration.get("plan"), dict) else {}
        experiment_id = plan.get("experiment_id")
        if not isinstance(experiment_id, str) or not re.fullmatch(r"[a-z0-9_\-]{1,100}", experiment_id):
            raise ValueError("registration plan has an invalid experiment_id")
        registration_hash = registration.get("registration_hash")
        if not isinstance(registration_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", registration_hash):
            raise ValueError("registration has an invalid registration_hash")
        if plan.get("candidate_id") != candidate_id or plan.get("candidate_version") != candidate_version:
            raise ValueError("registration candidate identity mismatch")
        result_experiment_id = result.get("experiment_id")
        if result_experiment_id and plan.get("experiment_id") != result_experiment_id:
            raise ValueError("registration experiment identity mismatch")
        declared_hashes = (
            result.get("registration_hash"),
            result.get("registration", {}).get("registration_hash")
            if isinstance(result.get("registration"), dict)
            else None,
        )
        if any(value is not None and value != registration_hash for value in declared_hashes):
            raise ValueError("registration_hash mismatch")
        return {
            "status": "PASS",
            "registration_hash": registration_hash,
            "path": _relative(path),
            "sha256": _sha256(path),
            "experiment_id": experiment_id,
            "plan": plan,
        }
    except Exception as exc:
        return {
            "status": "BLOCKED",
            "registration_hash": None,
            "path": _relative((ROOT / raw_path).resolve()) if isinstance(raw_path, str) else raw_path,
            "reason": f"canonical registration validation failed: {type(exc).__name__}: {exc}",
        }


def _registered_identity(
    result: dict[str, Any],
    *,
    candidate_id: str | None,
    candidate_version: str | None,
    registration_ref: dict[str, Any] | None,
) -> str | None:
    """Return the hash only when the complete canonical plan is valid."""

    contract = _registration_contract(
        result,
        candidate_id=candidate_id,
        candidate_version=candidate_version,
        registration_ref=registration_ref,
    )
    return contract.get("registration_hash") if contract.get("status") == "PASS" else None


def _load_bound_json(ref: Any, *, label: str) -> tuple[Path, dict[str, Any]]:
    """Load a project-local JSON artifact only after checking its byte ref."""

    if not isinstance(ref, dict):
        raise ValueError(f"{label} reference is missing")
    raw_path = ref.get("path")
    declared_hash = str(ref.get("sha256") or "")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"{label} path is missing")
    if not re.fullmatch(r"[0-9a-f]{64}", declared_hash):
        raise ValueError(f"{label} requires a SHA-256 reference")
    path = (ROOT / raw_path).resolve()
    if not path.is_relative_to(ROOT.resolve()) or any(
        part.lower().startswith(".env") or part.lower() == ".ssh" for part in path.parts
    ):
        raise ValueError(f"{label} is outside the research root")
    if path.suffix.lower() != ".json" or not path.is_file() or _sha256(path) != declared_hash:
        raise ValueError(f"{label} is missing or changed")
    try:
        payload = _load(path)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not readable structured evidence") from exc
    return path, payload


def _same_reference(left: Any, right: Any) -> bool:
    """Compare two artifact refs by resolved path and declared hash."""

    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    left_path = left.get("path")
    right_path = right.get("path")
    if not isinstance(left_path, str) or not isinstance(right_path, str):
        return False
    try:
        return (
            (ROOT / left_path).resolve() == (ROOT / right_path).resolve()
            and left.get("sha256") == right.get("sha256")
        )
    except (OSError, TypeError, ValueError):
        return False


def _registered_gate_evidence(
    result: dict[str, Any],
    *,
    check_id: str,
    evidence_ref: Any,
) -> Any:
    """Require a gate evidence ref to agree with a report check registry.

    Older source reports predate the ``checks`` registry and are handled as
    report-only unless they carry a complete, directly bound evidence body.
    Once a report does publish ``checks``, however, a gate cannot point at a
    second ad-hoc file: the registry's PASS/evidence reference is canonical.
    """

    checks = result.get("checks")
    if checks is None and isinstance(result.get("result"), dict):
        checks = result["result"].get("checks")
    if checks is None:
        return evidence_ref
    if not isinstance(checks, dict):
        raise ValueError("research check registry is malformed")
    registered = checks.get(check_id)
    if not isinstance(registered, dict) or str(registered.get("status")).upper() != "PASS":
        raise ValueError(f"{check_id} is not registered as PASS")
    registered_ref = registered.get("evidence")
    if not isinstance(registered_ref, dict):
        raise ValueError(f"{check_id} registered PASS has no evidence reference")
    if evidence_ref is not None and not _same_reference(evidence_ref, registered_ref):
        raise ValueError(f"{check_id} evidence reference is not the registered artifact")
    return registered_ref


def _result(payload: dict[str, Any]) -> dict[str, Any]:
    nested = payload.get("result")
    return nested if isinstance(nested, dict) else payload


def _number(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _full_metrics(result: dict[str, Any]) -> dict[str, Any]:
    pooled = result.get("pooled")
    if not isinstance(pooled, dict):
        return {}
    full = pooled.get("full")
    return full if isinstance(full, dict) else {}


def _trade_net(row: dict[str, Any]) -> float | None:
    for key in ("net_return_bps", "parent_net_return_bps", "source_net_bps"):
        value = _number(row.get(key))
        if value is not None:
            return value
    return None


def _trade_gross(row: dict[str, Any]) -> float | None:
    value = _number(row.get("gross_return_bps"))
    if value is not None:
        return value
    entry = _number(row.get("entry_price") or row.get("parent_entry_price"))
    exit_ = _number(row.get("exit_price") or row.get("parent_exit_price"))
    if entry is None or exit_ is None or entry <= 0 or exit_ <= 0:
        return None
    side = str(row.get("side") or "LONG").upper()
    return ((exit_ - entry) / entry if side == "LONG" else (entry - exit_) / entry) * 10_000.0


def _summary(
    values: list[float],
    *,
    initial_equity: float = DEFAULT_INITIAL_EQUITY_BPS,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None}
    winners = float(array[array > 0].sum())
    losers = float(-array[array < 0].sum())
    # Keep the starting equity in the curve so an initial losing trade counts
    # as drawdown.  This mirrors the event-study PnL summaries.
    starting_equity = float(initial_equity)
    equity = np.concatenate((
        np.asarray([starting_equity], dtype=float),
        starting_equity + np.cumsum(array),
    ))
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(array)),
        "net_bps": float(array.sum()),
        "gross_winner_bps": winners,
        "gross_loser_bps": -losers,
        "pf": float(winners / losers) if losers else None,
        "win_rate": float((array > 0).mean()),
        "max_dd_bps": float(drawdown.max()) if len(drawdown) else 0.0,
    }


def _reconcile_trade_row(row: Any, *, allow_legacy_cost_names: bool = False) -> dict[str, float]:
    """Reconcile one persisted fill row from prices, costs, and net return."""

    if not isinstance(row, dict):
        raise ValueError("trade row is not a mapping")
    entry = _number(row.get("entry_price"))
    exit_ = _number(row.get("exit_price"))
    if entry is None or exit_ is None or entry <= 0.0 or exit_ <= 0.0:
        raise ValueError("trade row requires positive finite entry/exit prices")
    side = str(row.get("side") or "").upper()
    if side not in {"LONG", "SHORT"}:
        raise ValueError("trade row requires LONG or SHORT side")
    gross = _number(row.get("gross_return_bps"))
    net = _number(row.get("net_return_bps"))
    if gross is None or net is None:
        raise ValueError("trade row requires persisted gross_return_bps and net_return_bps")

    fee_key = "fee_bps"
    if fee_key not in row and allow_legacy_cost_names:
        fee_key = "fees_bps"
    fee = _number(row.get(fee_key)) if fee_key in row else None
    slippage = _number(row.get("slippage_bps"))
    funding_key = "funding_pnl_bps"
    if funding_key not in row and allow_legacy_cost_names and "funding_bps" in row:
        funding_key = "funding_bps"
    funding = _number(row.get(funding_key)) if funding_key in row else (0.0 if allow_legacy_cost_names else None)
    if fee is None or slippage is None or funding is None:
        raise ValueError("trade row requires persisted fee, slippage, and funding costs")
    if fee < 0.0 or slippage < 0.0:
        raise ValueError("trade row contains a negative fee or slippage cost")

    direction = 1.0 if side == "LONG" else -1.0
    expected_gross = direction * (exit_ / entry - 1.0) * 10_000.0
    expected_net = expected_gross - fee - slippage + funding
    return {
        "gross": gross,
        "net": net,
        "expected_gross": expected_gross,
        "expected_net": expected_net,
        "price_error": abs(gross - expected_gross),
        "cost_error": abs((gross + funding - net) - (fee + slippage)),
    }


def _load_bound_ledger(ref: Any) -> tuple[Path, list[dict[str, Any]]]:
    """Load a hash-bound JSON/parquet ledger for arithmetic validation."""

    if not isinstance(ref, dict):
        raise ValueError("ledger reference is missing")
    raw_path = ref.get("path")
    declared_hash = str(ref.get("sha256") or "")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("ledger path is missing")
    if not re.fullmatch(r"[0-9a-f]{64}", declared_hash):
        raise ValueError("ledger requires a SHA-256 reference")
    path = (ROOT / raw_path).resolve()
    if (
        not path.is_relative_to(ROOT.resolve())
        or any(part.lower().startswith(".env") or part.lower() == ".ssh" for part in path.parts)
        or not path.is_file()
        or _sha256(path) != declared_hash
    ):
        raise ValueError("ledger is outside the research root, missing, or changed")
    try:
        if path.suffix.lower() == ".json":
            payload = _load(path)
            rows = payload.get("trades", payload.get("rows"))
        elif path.suffix.lower() == ".parquet":
            rows = pd.read_parquet(path).to_dict(orient="records")
        else:
            raise ValueError("ledger must be JSON or parquet")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("ledger is not readable persisted evidence") from exc
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("ledger requires persisted trade rows")
    return path, rows


def _validate_ledger_arithmetic_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Require actual persisted price/cost/net reconciliation for PASS."""

    ledger_ref = _first_artifact(
        evidence,
        ("ledger_artifact", "ledger_file", "trade_artifact", "ledger"),
    )
    if not _declared_artifact(ledger_ref):
        raise ValueError("ledger_arithmetic PASS requires a hashed persisted ledger")
    ledger_path, rows = _load_bound_ledger(ledger_ref)
    if type(evidence.get("rows")) is not int or evidence["rows"] != len(rows):
        raise ValueError("ledger_arithmetic evidence row count disagrees with persisted ledger")
    if not rows:
        raise ValueError("ledger_arithmetic PASS requires non-empty persisted trade rows")
    if "ledger_path" in evidence:
        declared_path = evidence.get("ledger_path")
        if not isinstance(declared_path, str) or (ROOT / declared_path).resolve() != ledger_path:
            raise ValueError("ledger_arithmetic evidence ledger_path disagrees with persisted ledger")

    errors: list[str] = []
    price_errors: list[float] = []
    cost_errors: list[float] = []
    for index, row in enumerate(rows):
        for key in ("candidate_id", "candidate_version"):
            if key in row and row.get(key) != evidence.get(key):
                errors.append(f"row {index} identity mismatch: {key}")
        try:
            reconciled = _reconcile_trade_row(row)
        except ValueError as exc:
            errors.append(f"row {index}: {exc}")
            continue
        price_errors.append(reconciled["price_error"])
        cost_errors.append(reconciled["cost_error"])
    if errors:
        raise ValueError("ledger_arithmetic persisted reconciliation failed: " + "; ".join(errors))
    max_price_error = max(price_errors, default=math.inf)
    max_cost_error = max(cost_errors, default=math.inf)
    for key, actual in (
        ("max_abs_price_error_bps", max_price_error),
        ("max_abs_cost_error_bps", max_cost_error),
    ):
        declared = _number(evidence.get(key))
        if declared is None or not math.isclose(declared, actual, rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError(f"ledger_arithmetic {key} disagrees with persisted reconciliation")
    return {
        "status": "PASS",
        "rows": len(rows),
        "ledger_path": _relative(ledger_path),
        "max_abs_price_error_bps": max_price_error,
        "max_abs_cost_error_bps": max_cost_error,
    }


def _metric_recompute(result: dict[str, Any], source_path: Path) -> dict[str, Any]:
    try:
        if source_path.suffix.lower() == ".csv":
            frame = pd.read_csv(source_path)
            rows = frame.to_dict(orient="records")
        else:
            rows = result.get("trades", [])
            rows = rows if isinstance(rows, list) else []
    except (OSError, TypeError, ValueError, pd.errors.ParserError) as exc:
        return {
            "status": "FAIL",
            "source_rows": 0,
            "net": _summary([]),
            "gross": _summary([]),
            "comparisons": {},
            "arithmetic_reconciliation": {"status": "FAIL", "reason": f"source ledger is unreadable: {exc}"},
            "source_artifact": _relative(source_path),
        }
    reconciled_rows: list[dict[str, float]] = []
    invalid_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        try:
            reconciled_rows.append(_reconcile_trade_row(row, allow_legacy_cost_names=True))
        except ValueError as exc:
            invalid_rows.append({"row": index, "reason": str(exc)})
    net_values = [item["net"] for item in reconciled_rows]
    gross_values = [item["gross"] for item in reconciled_rows]
    recomputed = _summary(net_values)
    recomputed_gross = _summary(gross_values)
    expected = _full_metrics(result)
    comparisons: dict[str, Any] = {}
    metric_sources = {
        "trade_count": (expected.get("trade_count"), recomputed.get("trades")),
        "net_return_bps": (expected.get("net_return_bps"), recomputed.get("net_bps")),
        "gross_return_bps": (expected.get("gross_return_bps"), recomputed_gross.get("net_bps")),
        "profit_factor": (
            expected.get("profit_factor", expected.get("pf")),
            # PF is an accounting metric for the same net-return series as
            # the report.  Gross PF is exposed separately and must not be
            # compared with a net PF value.
            recomputed.get("pf"),
        ),
        "max_drawdown_bps": (
            expected.get("max_drawdown_bps", expected.get("max_dd_bps")),
            recomputed.get("max_dd_bps"),
        ),
    }
    for key, (expected_raw, actual_raw) in metric_sources.items():
        expected_value = _number(expected_raw)
        actual_value = _number(actual_raw)
        comparisons[key] = {
            "expected": expected_value,
            "actual": actual_value,
            "delta": (actual_value - expected_value) if expected_value is not None and actual_value is not None else None,
            "pass": expected_value is not None and actual_value is not None and math.isclose(actual_value, expected_value, abs_tol=1e-6),
        }
    return {
        "status": "PASS" if not invalid_rows and all(item["pass"] for item in comparisons.values()) else "FAIL",
        "source_rows": len(rows),
        "net": recomputed,
        "gross": recomputed_gross,
        "comparisons": comparisons,
        "arithmetic_reconciliation": {
            "status": "PASS" if not invalid_rows else "FAIL",
            "rows": len(rows),
            "invalid_rows": invalid_rows,
            "max_abs_price_error_bps": max((item["price_error"] for item in reconciled_rows), default=None),
            "max_abs_cost_error_bps": max((item["cost_error"] for item in reconciled_rows), default=None),
        },
        "source_artifact": _relative(source_path),
    }


def _ohlc_hash(path: Path, *, timeframe: str = "1h") -> dict[str, Any]:
    if not path.is_file():
        return {"status": "MISSING", "path": _relative(path)}
    try:
        frame = pd.read_parquet(path)
        values = normalize_frame(frame, timeframe=timeframe)
        digest = hashlib.sha256()
        digest.update(pd.util.hash_pandas_object(values[["open", "high", "low", "close"]], index=True).to_numpy().tobytes())
        return {
            "status": "PASS",
            "path": _relative(path),
            "rows": int(len(values)),
            "start": values.index.min().isoformat() if len(values) else None,
            "end": values.index.max().isoformat() if len(values) else None,
            "ohlc_hash": digest.hexdigest(),
        }
    except Exception as exc:  # pragma: no cover - malformed local data
        return {"status": "ERROR", "path": _relative(path), "reason": f"{type(exc).__name__}: {exc}"}


def _data_lineage(payload: dict[str, Any], *, symbols: list[str], cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    lineage = payload.get("lineage") if isinstance(payload.get("lineage"), dict) else {}
    if not lineage:
        spec = payload.get("spec") if isinstance(payload.get("spec"), dict) else {}
        lineage = spec.get("lineage") if isinstance(spec.get("lineage"), dict) else {}
    expected_by_symbol = lineage.get("input_by_symbol") if isinstance(lineage.get("input_by_symbol"), dict) else {}
    checks: list[dict[str, Any]] = []
    for symbol in symbols:
        symbol = str(symbol).upper()
        if symbol not in cache:
            cache[symbol] = _ohlc_hash(ROOT / "data" / "historical" / f"{symbol}USDT_1h.parquet")
        actual = cache[symbol]
        expected = expected_by_symbol.get(symbol) if isinstance(expected_by_symbol.get(symbol), dict) else {}
        expected_hash = str(expected.get("ohlc_hash") or "")
        checks.append({
            "symbol": symbol,
            "expected_ohlc_hash": expected_hash or None,
            "actual_ohlc_hash": actual.get("ohlc_hash"),
            "match": bool(expected_hash and expected_hash == actual.get("ohlc_hash")),
            "actual": actual,
        })
    hash_checks_exist = bool(expected_by_symbol)
    all_hashes_match = hash_checks_exist and bool(checks) and all(item["match"] for item in checks)
    expected_symbols = {
        str(symbol).upper().replace("/USDT", "").replace("-USDT", "")
        for symbol in symbols
    }

    def valid_scope(scope: Any) -> bool:
        if not isinstance(scope, dict):
            return False
        declared_symbols = scope.get("symbols")
        if not isinstance(declared_symbols, list) or not declared_symbols:
            return False
        normalized_symbols = {
            str(symbol).upper().replace("/USDT", "").replace("-USDT", "")
            for symbol in declared_symbols
        }
        if normalized_symbols != expected_symbols or str(scope.get("timeframe", "")).lower() != "1h":
            return False
        start = pd.to_datetime(scope.get("start"), utc=True, errors="coerce")
        end = pd.to_datetime(scope.get("end"), utc=True, errors="coerce")
        return bool(pd.notna(start) and pd.notna(end) and start < end)

    def valid_snapshot_data(path: Path, scope: Any) -> bool:
        """Check that the claimed independent artifact is actually OHLC data.

        A hash proves bytes, not that the bytes are a data snapshot.  The
        audit accepts a multi-symbol file only when a symbol column allows
        every audited symbol to be checked separately against the declared
        time range and 1h OHLC schema.
        """
        if path.suffix.lower() not in {".parquet", ".csv"} or not path.is_file() or not isinstance(scope, dict):
            return False
        try:
            frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
            if "symbol" not in frame.columns:
                return False
            start = pd.to_datetime(scope["start"], utc=True, errors="raise")
            end = pd.to_datetime(scope["end"], utc=True, errors="raise")
            frame_symbols = {
                str(symbol).upper().replace("/USDT", "").replace("-USDT", "")
                for symbol in frame["symbol"].dropna().unique()
            }
            if frame_symbols != expected_symbols:
                return False
            for symbol in expected_symbols:
                rows = frame.loc[
                    frame["symbol"].astype(str).str.upper().str.replace("/USDT", "", regex=False).str.replace("-USDT", "", regex=False).eq(symbol)
                ].drop(columns=["symbol"])
                normalized = normalize_frame(rows, timeframe="1h")
                if normalized.empty:
                    return False
                ohlc = normalized[["open", "high", "low", "close"]].to_numpy(dtype=float)
                if (
                    not np.isfinite(ohlc).all()
                    or (ohlc <= 0).any()
                    or (normalized["high"] < normalized["low"]).any()
                    or (normalized["high"] < normalized[["open", "close"]].max(axis=1)).any()
                    or (normalized["low"] > normalized[["open", "close"]].min(axis=1)).any()
                ):
                    return False
                scoped = normalized.loc[(normalized.index >= start) & (normalized.index <= end)]
                expected_grid = pd.date_range(start, end, freq="1h")
                # Endpoint coverage is not enough: a gap-filled or two-point
                # file spanning the endpoints must not be called a complete
                # independent snapshot.
                if not scoped.index.equals(expected_grid):
                    return False
            return True
        except (OSError, KeyError, TypeError, ValueError, pd.errors.ParserError):
            return False
    # Long barrier reports carry a deterministic data_snapshot_id but not the
    # per-file hashes.  That is useful lineage, but it is not enough to claim
    # an independent data source.
    independent_snapshot = lineage.get("independent_snapshot")
    independent = False
    if lineage.get("independent_data_lineage") is True and isinstance(independent_snapshot, dict):
        try:
            snapshot_path = (ROOT / str(independent_snapshot.get("path", ""))).resolve()
            path_in_root = snapshot_path.is_relative_to(ROOT.resolve())
        except (OSError, ValueError):
            path_in_root = False
            snapshot_path = ROOT
        snapshot_hash = str(independent_snapshot.get("sha256", ""))
        snapshot_id = str(independent_snapshot.get("snapshot_id", "")).strip()
        snapshot_kind = str(independent_snapshot.get("kind", "")).strip().lower()
        snapshot_source = str(independent_snapshot.get("source", "")).strip().lower()
        try:
            local_ohlc_root = (ROOT / "data" / "historical").resolve()
            is_local_ohlc = snapshot_path.is_relative_to(local_ohlc_root)
        except (OSError, ValueError):
            is_local_ohlc = False
        declared_scope = lineage.get("scope")
        snapshot_scope = independent_snapshot.get("scope")
        data_suffix = snapshot_path.suffix.lower()
        independent = bool(
            snapshot_id
            and re.fullmatch(r"[0-9a-f]{64}", snapshot_hash)
            and snapshot_kind in {"data_snapshot", "raw_ohlcv", "context_snapshot"}
            and snapshot_source not in {"", "local", "local_parquet", "same_parquet"}
            and data_suffix in {".parquet", ".csv"}
            and valid_scope(declared_scope)
            and valid_scope(snapshot_scope)
            and canonical_hash(declared_scope) == canonical_hash(snapshot_scope)
            and not is_local_ohlc
            and path_in_root
            and valid_snapshot_data(snapshot_path, snapshot_scope)
            and _sha256(snapshot_path) == snapshot_hash
        )
    return {
        # Matching the same local parquet files proves source integrity only.
        # It is provisional for qualification until an explicitly registered
        # independent snapshot is present; do not collapse that distinction
        # into a green lineage gate.
        "status": "PASS" if all_hashes_match and independent else "PROVISIONAL" if all_hashes_match else "BLOCKED",
        "source_integrity": "PASS" if all_hashes_match else "BLOCKED",
        "independent_data_lineage": independent,
        "reason": (
            "current OHLC snapshot hash does not match the report lineage"
            if not all_hashes_match
            else "current immutable OHLC snapshots are healthy; an external/raw-source snapshot is not registered"
            if not independent
            else "registered independent data snapshot matches the declared scope"
        ),
        "checks": checks,
        "feature_snapshot": {"status": "NOT_REGISTERED", "independent": False},
    }


def _research_gates(
    result: dict[str, Any],
    *,
    candidate_id: str | None = None,
    candidate_version: str | None = None,
    registration_hash: str | None = None,
    registration_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gates = result.get("gates")
    gates = gates if isinstance(gates, dict) else {}
    lineage = result.get("lineage") if isinstance(result.get("lineage"), dict) else {}
    registration = result.get("registration") if isinstance(result.get("registration"), dict) else {}
    candidate_version = candidate_version or result.get("candidate_version") or lineage.get("candidate_version")
    registration_hash = (
        registration_hash
        or result.get("registration_hash")
        or lineage.get("registration_hash")
        or registration.get("registration_hash")
    )
    registration_contract = _registration_contract(
        result,
        candidate_id=candidate_id,
        candidate_version=candidate_version,
        registration_ref=registration_ref or (registration if registration.get("path") else None),
    )
    bound_registration_hash = registration_contract.get("registration_hash")
    important = REQUIRED_RESEARCH_GATE_KEYS
    values: dict[str, Any] = {}
    from analysis.strategy_factory.research_governance import (
        CHECKS,
        PASS_EVIDENCE_MARKERS,
        _validate_pass_evidence,
    )

    # The protocol registry names scientific checks.  Performance summaries
    # have their own evidence markers in the same governance module, so bind
    # them explicitly rather than treating a ``gates`` key as authoritative.
    gate_registry = {
        key: {**definition, "validator": key}
        for key, definition in PERFORMANCE_GATE_REGISTRY.items()
        if key in important and key in PASS_EVIDENCE_MARKERS
    }
    # Prefer the live canonical method registry when it declares a performance
    # check.  The local definitions above are compatibility fallbacks for old
    # governance snapshots that only exposed the non-performance checks.
    for key in important:
        if key in CHECKS:
            gate_registry[key] = {
                "check_id": key,
                "method": CHECKS[key],
                "measurement": PERFORMANCE_GATE_MEASUREMENTS.get(key),
                "validator": key,
            }

    for key in important:
        item = gates.get(key)
        if isinstance(item, dict):
            reported_status = item.get("status")
            method = item.get("method")
            evidence_ref = item.get("evidence")
            status = reported_status
            binding_ok = True
            binding_reason: str | None = None
            evidence_payload: dict[str, Any] = {}
            definition = gate_registry.get(key)
            if str(reported_status).upper() == "PASS":
                # Every PASS gate must resolve to a canonical check/evidence
                # definition.  This also closes aliases such as
                # ``stress_positive`` that are not keys in CHECKS itself.
                if definition is None:
                    binding_ok = False
                    binding_reason = "gate is not present in the canonical evidence registry"
                else:
                    try:
                        evidence_ref = _registered_gate_evidence(
                            result,
                            check_id=definition["check_id"],
                            evidence_ref=evidence_ref,
                        )
                        evidence_path, evidence_payload = _load_bound_json(
                            evidence_ref,
                            label=f"{key} evidence",
                        )
                        expected_method = definition["method"]
                        binding_ok = (
                            method == expected_method
                            and evidence_payload.get("check_id") == definition["check_id"]
                            and evidence_payload.get("method") == expected_method
                            and evidence_payload.get("status") == "PASS"
                            and candidate_id is not None
                            and evidence_payload.get("candidate_id") == candidate_id
                            and isinstance(candidate_version, str)
                            and evidence_payload.get("candidate_version") == candidate_version
                            and isinstance(bound_registration_hash, str)
                            and evidence_payload.get("registration_hash") == bound_registration_hash
                            and (registration_hash in (None, bound_registration_hash))
                        )
                        if not binding_ok:
                            binding_reason = "registered method/evidence identity binding missing"
                        measurement = definition.get("measurement")
                        if binding_ok and measurement:
                            measured = evidence_payload.get(measurement)
                            binding_ok = _number(measured) is not None
                            if key == "minimum_closed_trades":
                                required = evidence_payload.get("required")
                                binding_ok = (
                                    type(measured) is int
                                    and measured >= 80
                                    and type(required) is int
                                    and required >= 80
                                )
                            elif key == "full_pf":
                                threshold = _number(evidence_payload.get("threshold"))
                                binding_ok = bool(
                                    binding_ok
                                    and _number(measured) is not None
                                    and float(measured) >= 1.20
                                    and threshold is not None
                                    and threshold >= 1.20
                                )
                            if binding_ok and "value" in item and item.get("value") is not None:
                                declared_value = _number(item.get("value"))
                                binding_ok = (
                                    declared_value is not None
                                    and math.isclose(float(declared_value), float(measured), abs_tol=1e-6)
                                )
                            if not binding_ok:
                                binding_reason = "registered evidence measurement is missing, invalid, or mismatched"
                        if binding_ok:
                            registered_artifacts = result.get("artifacts") if isinstance(result.get("artifacts"), dict) else {}
                            registered_ledger_ref = (
                                registered_artifacts.get("ledger")
                                or result.get("ledger_artifact")
                                or result.get("ledger")
                            )
                            validation_context = {
                                "plan": registration_contract.get("plan"),
                                "registered_ledger_ref": registered_ledger_ref,
                            }
                            _validate_pass_evidence(
                                definition["validator"],
                                evidence_payload,
                                ROOT,
                                context=validation_context,
                            )
                        if binding_ok and key == "ledger_arithmetic":
                            _validate_ledger_arithmetic_evidence(evidence_payload)
                    except Exception as exc:  # malformed or forged evidence fails closed
                        binding_ok = False
                        binding_reason = f"registered evidence validation failed: {exc}"
                if not binding_ok:
                    status = "REPORTED_ONLY"
            values[key] = {
                "status": status,
                "reported_status": reported_status,
                "method": method,
                "value": item.get("value"),
                "positive_windows": item.get("positive_windows"),
                "p05_final_bps": item.get("p05_final_bps"),
                "evidence": evidence_ref,
                "reason": binding_reason if status == "REPORTED_ONLY" else item.get("reason"),
            }
        else:
            values[key] = {"status": "MISSING"}
    statuses = [str(item.get("status", "")).upper() for item in values.values()]
    if not statuses or all(status == "MISSING" for status in statuses):
        status = "NOT_REGISTERED"
    elif all(status == "PASS" for status in statuses):
        status = "PASS"
    elif any(
        status in {
            "FAIL",
            "FAILED",
            "RESEARCH_MORE",
            "BLOCKED",
            "NOT_VALIDATED",
            "NON_COMPARABLE",
            "MISSING",
            "PROVISIONAL",
            "REPORTED_ONLY",
        }
        for status in statuses
    ):
        status = "RESEARCH_MORE"
    else:
        status = "MIXED"
    return {"status": status, "checks": values}


def _core_research_gates() -> dict[str, Any]:
    """Recompute the frozen 69K parent's descriptive gates from its CSV.

    The raw parent reconstruction deliberately does not carry the newer
    report-shaped ``gates`` object.  Recomputing these four checks here keeps
    the 69K candidate comparable without borrowing metrics from a pyramid or
    stop overlay that is not the active strategy.
    """
    path = ROOT / "archive/strategy_surface_overflow_20260903/long_69k_parent_reconstruction_ledger_20260831.csv"
    if not path.is_file():
        return {"status": "NOT_REGISTERED", "checks": {"source": {"status": "MISSING"}}}
    frame = pd.read_csv(path)
    rows = frame.to_dict(orient="records")
    values = [item for item in (_trade_net(row) for row in rows) if item is not None]
    full = _summary(values)
    times = pd.to_datetime(frame.get("signal_time"), utc=True, errors="coerce")
    end = times.max()
    recent_values = [float(row["parent_net_return_bps"]) for row, stamp in zip(rows, times) if pd.notna(stamp) and pd.notna(end) and stamp >= end - pd.Timedelta(120, unit="D")]
    holdout_values = [float(row["parent_net_return_bps"]) for row, stamp in zip(rows, times) if pd.notna(stamp) and pd.notna(end) and stamp >= end - pd.Timedelta(219, unit="D")]
    chunks = np.array_split(np.asarray(values, dtype=float), 6) if values else []
    wf_values = [float(chunk.sum()) for chunk in chunks if len(chunk)]
    rng = np.random.default_rng(20260904)
    paths = rng.choice(np.asarray(values, dtype=float), size=(10_000, len(values)), replace=True).sum(axis=1) if values else np.asarray([])
    p05 = float(np.percentile(paths, 5)) if len(paths) else None
    checks = {
        "minimum_closed_trades": {
            "status": "REPORTED_ONLY",
            "diagnostic_status": "PASS" if len(values) >= 80 else "FAIL",
            "value": len(values), "required": 80,
            "reason": "legacy trade-count diagnostic is not bound to registered evidence",
        },
        "full_pf": {
            "status": "REPORTED_ONLY",
            "diagnostic_status": "PASS" if (full.get("pf") or 0.0) >= 1.20 else "FAIL",
            "value": full.get("pf"),
            "reason": "legacy profit-factor diagnostic is not bound to registered evidence",
        },
        "recent_positive": {
            "status": "REPORTED_ONLY",
            "diagnostic_status": "PASS" if sum(recent_values) > 0 else "FAIL",
            "value": sum(recent_values),
            "reason": "legacy recent-window diagnostic is not bound to registered evidence",
        },
        "holdout_positive": {
            "status": "REPORTED_ONLY",
            "diagnostic_status": "PASS" if sum(holdout_values) > 0 else "FAIL",
            "value": sum(holdout_values),
            "reason": "legacy holdout diagnostic is not bound to registered evidence",
        },
        # These are useful descriptive diagnostics, but they are not the
        # registered methods named by the gate contract.  Equal trade chunks
        # do not refit a model and IID trade resampling is not a synchronous,
        # calendar-block portfolio path.  Never turn either into a scientific
        # PASS merely because the diagnostic numbers look positive.
        "walk_forward": {
            "status": "NOT_VALIDATED",
            "method": "temporal_trade_slices_without_refit",
            "reason": "equal trade chunks are descriptive diagnostics, not purged rolling refits",
            "diagnostic": {
                "positive_windows": sum(item > 0 for item in wf_values),
                "windows": len(wf_values),
                "window_net_bps": wf_values,
            },
        },
        "monte_carlo": {
            "status": "NOT_VALIDATED",
            "method": "trade_permutation_not_calendar_portfolio_bootstrap",
            "reason": "IID trade resampling does not preserve synchronous calendar portfolio paths",
            "diagnostic": {
                "p05_final_bps": p05,
                "p50_final_bps": float(np.percentile(paths, 50)) if len(paths) else None,
                "runs": 10_000,
                "seed": 20260904,
            },
        },
        "timing_controls": {
            "status": "NOT_VALIDATED",
            "method": "same_scope_shifted_random_latency",
            "reason": "legacy parent ledger has no registered timing-control comparison",
        },
        "portfolio_risk": {
            "status": "NOT_VALIDATED",
            "method": "synchronous_mark_to_market_overlap",
            "reason": "single-candidate trade ledger has no synchronous portfolio replay",
        },
        "max_drawdown": {
            "status": "REPORTED_ONLY",
            "value": full.get("max_dd_bps"),
            "reason": "drawdown is reported descriptively without a registered acceptance threshold",
        },
        "stress_positive": {
            "status": "NOT_VALIDATED",
            "method": "frozen_cost_scenarios",
            "reason": "no executable stress evidence is registered for this audit; inherited value is not recomputed",
        },
    }
    # The frozen parent predates the registered evidence protocol.  Preserve
    # its descriptive calculations, but make every missing canonical gate
    # visible so a future change cannot turn an incomplete legacy report into
    # an aggregate research PASS.
    legacy_missing = {
        "causality": "legacy parent has no registered outcome-availability receipt",
        "data_coverage": "legacy parent has no registered source-level coverage evidence",
        "ledger_arithmetic": "legacy parent arithmetic is not bound to a registered evidence artifact",
        "minimum_closed_trades": "legacy parent trade-count gate is not bound to registered evidence",
        "full_pf": "legacy parent profit-factor gate is not bound to registered evidence",
        "recent_positive": "legacy parent recent-window gate is not bound to registered evidence",
        "holdout_positive": "legacy parent holdout gate is not bound to registered evidence",
        "cost_stress": "legacy parent has no registered cost-scenario evidence",
        "independent_signal": "legacy parent has no separate signal-implementation evidence",
        "random_p90_beaten": "legacy parent has no registered same-lifecycle random control",
    }
    for key in REQUIRED_RESEARCH_GATE_KEYS:
        checks.setdefault(key, {"status": "NOT_VALIDATED", "reason": legacy_missing.get(key, "legacy parent gate is not registered")})
    return {"status": "PASS" if all(item.get("status") == "PASS" for item in checks.values()) else "RESEARCH_MORE", "checks": checks, "full": full, "recent_120d": _summary(recent_values), "holdout_219d": _summary(holdout_values)}


def _source_identity(candidate_id: str, manifest: dict[str, Any], signal: dict[str, Any]) -> tuple[bool, list[str]]:
    """Require the replay manifest to identify the audited candidate.

    The frozen core predates the catalog identity and therefore keeps its
    historical ``identity.strategy_id``.  That identity is accepted as an
    alias for the core only; every other candidate must declare its catalog
    ``candidate_id`` explicitly.  A hash match without this binding is not
    evidence for the candidate under audit.
    """

    expected = {candidate_id}
    if candidate_id == "LONG_FROZEN_CORE_69K":
        expected.update(CORE_HISTORICAL_IDENTITIES)
    observed: list[str] = []
    for container in (manifest, signal):
        if not isinstance(container, dict):
            continue
        for key in ("candidate_id", "strategy_id"):
            value = container.get(key)
            if isinstance(value, str) and value.strip():
                observed.append(value.strip())
        identity = container.get("identity")
        if isinstance(identity, dict):
            for key in ("candidate_id", "strategy_id"):
                value = identity.get(key)
                if isinstance(value, str) and value.strip():
                    observed.append(value.strip())
    return bool(observed) and all(value in expected for value in observed), observed


def _source_independence_reason(signal: dict[str, Any]) -> str | None:
    """Return a blocking reason unless the signal implementation is explicit."""

    evidence_kind = str(signal.get("evidence_kind") or "").strip().lower()
    if evidence_kind == SAME_IMPLEMENTATION_EVIDENCE_KIND:
        return (
            "same_implementation_reproducibility is reproducibility evidence, "
            "not external signal validation"
        )
    if evidence_kind != "separate_signal_implementation":
        return "replay manifest must declare evidence_kind=separate_signal_implementation and independent_signal_implementation=true"
    if signal.get("independent_signal_implementation") is not True:
        return "replay manifest must explicitly set independent_signal_implementation=true"
    return None


def _validated_source_provenance(
    candidate_id: str,
    signal: dict[str, Any],
    payload: dict[str, Any],
    *,
    candidate_version: str | None = None,
    registration_hash: str | None = None,
    registration_ref: dict[str, Any] | None = None,
    manifest_path: Path | None = None,
    replay_artifact: Path | None = None,
) -> dict[str, Any]:
    """Validate the registered evidence behind an independent signal PASS.

    A raw replay output and its hash only prove that a file exists.  The
    independent-signal check additionally needs a protocol evidence record,
    a canonical registration, and separate implementation/comparison
    artifacts whose contents carry the same candidate identity.  This keeps a
    same-implementation replay from becoming independent through label edits.
    """

    from analysis.strategy_factory.research_governance import (
        CHECKS,
        _validate_pass_evidence,
    )

    evidence_ref = next(
        (
            signal.get(key)
            for key in ("independent_signal_evidence", "evidence", "evidence_ref")
            if isinstance(signal.get(key), dict)
        ),
        None,
    )
    # If the source report has a canonical checks registry, it is the only
    # acceptable source for the evidence reference.
    evidence_ref = _registered_gate_evidence(
        payload,
        check_id="independent_signal",
        evidence_ref=evidence_ref,
    )
    evidence_path, evidence = _load_bound_json(
        evidence_ref,
        label="independent_signal evidence",
    )
    expected_method = CHECKS["independent_signal"]
    evidence_version = evidence.get("candidate_version")
    candidate_version = candidate_version or signal.get("candidate_version") or evidence_version
    if not isinstance(candidate_version, str) or not candidate_version:
        raise ValueError("independent_signal evidence requires candidate_version")
    if signal.get("candidate_version") not in (None, candidate_version):
        raise ValueError("independent_signal manifest candidate_version mismatch")
    if evidence_version != candidate_version:
        raise ValueError("independent_signal evidence candidate_version mismatch")

    report_result = _result(payload)
    registration_candidates = (
        signal.get("registration"),
        signal.get("registration_ref"),
        registration_ref,
        report_result.get("registration"),
        payload.get("registration"),
        report_result.get("registration_ref"),
        payload.get("registration_ref"),
    )
    canonical_registration_ref = next(
        (
            value
            for value in registration_candidates
            if isinstance(value, dict) and isinstance(value.get("path"), str)
        ),
        None,
    )
    registration_context = dict(report_result)
    if not registration_context.get("experiment_id"):
        registration_context["experiment_id"] = (
            signal.get("experiment_id")
            or evidence.get("experiment_id")
            or payload.get("experiment_id")
        )
    registration_contract = _registration_contract(
        registration_context,
        candidate_id=candidate_id,
        candidate_version=candidate_version,
        registration_ref=canonical_registration_ref,
    )
    bound_registration_hash = registration_contract.get("registration_hash") if registration_contract.get("status") == "PASS" else None
    if not isinstance(bound_registration_hash, str):
        raise ValueError("independent_signal evidence is not bound to a canonical registration")
    declared_registration_hashes = (
        signal.get("registration_hash"),
        evidence.get("registration_hash"),
        registration_hash,
        report_result.get("registration_hash"),
        payload.get("registration_hash"),
    )
    if any(
        value is not None and value != bound_registration_hash
        for value in declared_registration_hashes
    ):
        raise ValueError("independent_signal registration_hash mismatch")

    identity_ok, identity_values = _source_identity(candidate_id, signal, evidence)
    if not identity_ok:
        raise ValueError(f"independent_signal identity is missing or mismatched: {identity_values or 'none'}")
    if (
        evidence.get("check_id") != "independent_signal"
        or evidence.get("method") != expected_method
        or evidence.get("status") != "PASS"
        or evidence.get("candidate_id") != candidate_id
        or evidence.get("registration_hash") != bound_registration_hash
    ):
        raise ValueError("independent_signal evidence method/status/identity mismatch")
    registered_artifacts = report_result.get("artifacts") if isinstance(report_result.get("artifacts"), dict) else {}
    _validate_pass_evidence(
        "independent_signal",
        evidence,
        ROOT,
        context={
            "plan": registration_contract.get("plan"),
            "registered_ledger_ref": registered_artifacts.get("ledger"),
        },
    )

    implementation_ref = evidence.get("implementation_artifact")
    comparison_ref = evidence.get("comparison_artifact")
    implementation_path, implementation = _load_bound_json(
        implementation_ref,
        label="independent_signal implementation artifact",
    )
    comparison_path, comparison = _load_bound_json(
        comparison_ref,
        label="independent_signal comparison artifact",
    )
    forbidden_paths = {
        path.resolve()
        for path in (manifest_path, replay_artifact, evidence_path)
        if isinstance(path, Path)
    }
    if implementation_path.resolve() in forbidden_paths or comparison_path.resolve() in forbidden_paths:
        raise ValueError("independent_signal provenance artifacts must be separate from replay/evidence files")
    if implementation_path.resolve() == comparison_path.resolve():
        raise ValueError("independent_signal implementation and comparison artifacts must differ")

    implementation_name = next(
        (
            implementation.get(key)
            for key in ("implementation", "implementation_path", "signal_implementation")
            if isinstance(implementation.get(key), str) and implementation.get(key).strip()
        ),
        None,
    )
    if implementation_name is None or implementation_name != evidence.get("implementation"):
        raise ValueError("independent_signal implementation provenance mismatch")
    for artifact in (implementation, comparison):
        if any(
            artifact.get(key) == SAME_IMPLEMENTATION_EVIDENCE_KIND
            for key in ("evidence_kind", "provenance_kind", "validation_kind")
        ) or artifact.get("independent_signal_implementation") is False:
            raise ValueError("same-implementation provenance cannot satisfy independent_signal")

    return {
        "status": "PASS",
        "evidence_path": _relative(evidence_path),
        "evidence_sha256": _sha256(evidence_path),
        "candidate_version": candidate_version,
        "registration_hash": bound_registration_hash,
        "implementation_path": _relative(implementation_path),
        "implementation_sha256": _sha256(implementation_path),
        "comparison_path": _relative(comparison_path),
        "comparison_sha256": _sha256(comparison_path),
    }


def _source_validation(
    candidate_id: str,
    payload: dict[str, Any],
    environment: dict[str, Any],
    *,
    candidate_version: str | None = None,
    registration_hash: str | None = None,
    registration_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if candidate_id == "LONG_FROZEN_CORE_69K":
        manifest = ROOT / "analysis/reports/long_69k_raw_strategy_manifest_20260904.json"
        manifest_hash = _sha256(manifest)
        manifest_payload = _load(manifest) if manifest.is_file() else {}
        explicit = manifest_payload.get("independent_source_validation") if isinstance(manifest_payload.get("independent_source_validation"), dict) else {}
        signal = explicit.get("signal_replay") if isinstance(explicit.get("signal_replay"), dict) else {}
        replay_artifact = _project_path(signal.get("artifact_path"))
        replay_hash = _sha256(replay_artifact) if replay_artifact is not None else None
        identity_ok, identity_values = _source_identity(candidate_id, manifest_payload, signal)
        independence_reason = _source_independence_reason(signal)
        artifact_ok = signal.get("status") == "PASS" and bool(replay_hash) and signal.get("artifact_sha256") == replay_hash
        provenance: dict[str, Any] = {}
        if not manifest.is_file():
            status = "BLOCKED_NOT_RUN"
            reason = "frozen LONG core replay manifest is missing"
        elif not identity_ok:
            status = "BLOCKED_NOT_INDEPENDENT"
            reason = f"frozen LONG core replay identity is missing or mismatched: {identity_values or 'none'}"
        elif independence_reason:
            status = "BLOCKED_NOT_INDEPENDENT"
            reason = independence_reason
        elif not artifact_ok:
            status = "BLOCKED_INVALID_ARTIFACT"
            reason = "frozen LONG core replay manifest is not PASS or its artifact hash is invalid"
        else:
            try:
                provenance = _validated_source_provenance(
                    candidate_id,
                    signal,
                    payload,
                    candidate_version=candidate_version,
                    registration_hash=registration_hash,
                    registration_ref=registration_ref,
                    manifest_path=manifest,
                    replay_artifact=replay_artifact,
                )
            except Exception as exc:  # malformed or forged provenance fails closed
                status = "BLOCKED_NOT_INDEPENDENT"
                reason = f"frozen LONG core independent provenance is invalid: {exc}"
            else:
                status = "PASS"
                reason = "frozen LONG core replay/hash/independence provenance verified"
        return {
            "status": status,
            "mode": "standalone_raw_reconstruction",
            "used_trade_ledger": False,
            "artifact_path": _relative(manifest),
            "artifact_sha256": manifest_hash,
            "replay_artifact_path": _relative(replay_artifact) if replay_artifact is not None and replay_artifact.is_file() else None,
            "replay_artifact_sha256": replay_hash,
            "replay_command": REPLAY_COMMANDS[candidate_id],
            "candidate_id": candidate_id,
            "manifest_identity": identity_values,
            "evidence_kind": signal.get("evidence_kind"),
            "independent_signal_implementation": signal.get("independent_signal_implementation"),
            "independent_signal_evidence": provenance.get("evidence_path"),
            "registration_hash": provenance.get("registration_hash"),
            "reason": reason,
        }
    # The raw signal adapters use the research model dependency, but an import
    # alone is never evidence that a replay happened.  The explicit manifest
    # is written by the replay runner only after the command completes and
    # hashes its raw inputs and output ledger.
    model = environment.get("packages", {}).get("scikit_learn", {})
    missing = ["scikit_learn"] if not model.get("import_ok") else []
    replay_ref = RAW_REPLAY_ARTIFACTS.get(candidate_id)
    if not replay_ref:
        return {
            "status": "NOT_REGISTERED",
            "mode": "standalone_raw_reconstruction",
            "used_trade_ledger": False,
            "missing_dependencies": [],
            "manifest_path": None,
            "artifact_path": None,
            "artifact_sha256": None,
            "replay_command": REPLAY_COMMANDS.get(candidate_id),
            "reason": "candidate has no registered raw replay adapter",
        }
    manifest_path = ROOT / replay_ref
    provenance: dict[str, Any] = {}
    try:
        manifest: dict[str, Any] = _load(manifest_path) if manifest_path.is_file() else {}
        manifest_error = None
    except Exception as exc:  # pragma: no cover - malformed generated manifest
        manifest = {}
        manifest_error = f"{type(exc).__name__}: {exc}"
    artifact = _project_path(manifest.get("artifact_path"))
    if missing:
        status = "BLOCKED_DEPENDENCY"
        reason = "raw signal replay cannot run until scikit_learn imports successfully"
    elif manifest_error:
        status = "BLOCKED_INVALID_ARTIFACT"
        reason = f"raw signal replay manifest is unreadable: {manifest_error}"
    elif not manifest_path.is_file() or artifact is None or not artifact.is_file():
        status = "BLOCKED_NOT_RUN"
        reason = "raw signal replay manifest is missing; installed packages alone are not evidence"
    else:
        recorded_hash = str(manifest.get("artifact_sha256") or "")
        actual_hash = _sha256(artifact)
        declared = manifest.get("status") == "PASS"
        identity_ok, identity_values = _source_identity(candidate_id, manifest, {})
        independence_reason = _source_independence_reason(manifest)
        if not identity_ok:
            status = "BLOCKED_NOT_INDEPENDENT"
            reason = f"raw replay manifest identity is missing or mismatched: {identity_values or 'none'}"
        elif independence_reason:
            status = "BLOCKED_NOT_INDEPENDENT"
            reason = independence_reason
        else:
            try:
                provenance = _validated_source_provenance(
                    candidate_id,
                    manifest,
                    payload,
                    candidate_version=candidate_version,
                    registration_hash=registration_hash,
                    registration_ref=registration_ref,
                    manifest_path=manifest_path,
                    replay_artifact=artifact,
                )
            except Exception as exc:  # malformed or forged provenance fails closed
                status = "BLOCKED_NOT_INDEPENDENT"
                reason = f"raw replay independent provenance is invalid: {exc}"
            else:
                status = "PASS" if declared and recorded_hash == actual_hash else "BLOCKED_INVALID_ARTIFACT"
                reason = "raw replay manifest/hash/independence provenance verified" if status == "PASS" else "raw replay manifest is not PASS or its hash is invalid"
    return {
        "status": status,
        "mode": "standalone_raw_reconstruction",
        "used_trade_ledger": False,
        "missing_dependencies": missing,
        "manifest_path": _relative(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "artifact_path": _relative(artifact) if artifact.is_file() else None,
        "artifact_sha256": _sha256(artifact),
        "replay_command": REPLAY_COMMANDS[candidate_id],
        "reason": reason,
        "candidate_id": manifest.get("candidate_id"),
        "evidence_kind": manifest.get("evidence_kind"),
        "independent_signal_implementation": manifest.get("independent_signal_implementation"),
        "independent_signal_evidence": provenance.get("evidence_path"),
        "candidate_version": provenance.get("candidate_version"),
        "registration_hash": provenance.get("registration_hash"),
        "implementation_artifact": provenance.get("implementation_path"),
        "comparison_artifact": provenance.get("comparison_path"),
        "note": "Replay must run in the validation environment; package availability or an immutable fill report is not accepted as signal replay.",
    }


def _shadow_authorization_reference(candidate: dict[str, Any], payload: dict[str, Any]) -> Any:
    """Find an explicit authorization artifact without treating a claim as one."""

    keys = (
        "shadow_authorization",
        "shadow_authorization_ref",
        "observation_authorization",
        "observation_authorization_ref",
        "authorization_evidence",
        "authorization_ref",
        "shadow_permission_evidence",
    )
    result = _result(payload)
    for container in (candidate, payload, result):
        if not isinstance(container, dict):
            continue
        for key in keys:
            value = container.get(key)
            if value is not None:
                return value
    return None


def _validated_shadow_authorization(
    candidate: dict[str, Any],
    payload: dict[str, Any],
    audit: dict[str, Any],
    *,
    source_path: Path,
) -> dict[str, Any]:
    """Return permission only from a separate, identity-bound PASS artifact."""

    ref = _shadow_authorization_reference(candidate, payload)
    if ref is None:
        return {
            "status": "UNASSESSED",
            "evidence": None,
            "reason": "separate shadow-observation authorization evidence is absent",
        }
    if not _declared_artifact(ref):
        return {
            "status": "BLOCKED",
            "evidence": ref if isinstance(ref, dict) else None,
            "reason": "shadow-observation authorization must be a hashed JSON artifact reference",
        }

    try:
        authorization_path, authorization = _load_bound_json(
            ref,
            label="shadow-observation authorization",
        )
        forbidden = {source_path.resolve()}
        registration_path = audit.get("registration_contract", {}).get("path")
        if isinstance(registration_path, str):
            forbidden.add((ROOT / registration_path).resolve())
        if authorization_path.resolve() in forbidden:
            raise ValueError("authorization artifact must be separate from source and registration artifacts")

        candidate_id = audit.get("strategy_id")
        candidate_version = audit.get("candidate_version")
        registration_hash = audit.get("registration_contract", {}).get("registration_hash")
        for key, expected in (
            ("candidate_id", candidate_id),
            ("candidate_version", candidate_version),
            ("registration_hash", registration_hash),
        ):
            if not isinstance(expected, str) or authorization.get(key) != expected:
                raise ValueError(f"authorization identity mismatch: {key}")
        if authorization.get("status") != "PASS":
            raise ValueError("authorization artifact status is not PASS")

        contract = authorization.get("contract")
        contract_status = authorization.get("contract_status")
        if contract_status is None and isinstance(contract, dict):
            contract_status = contract.get("status")
        safety = authorization.get("safety")
        safety_status = authorization.get("safety_status")
        if safety_status is None and isinstance(safety, dict):
            safety_status = safety.get("status")
        if contract_status != "PASS" or safety_status != "PASS":
            raise ValueError("authorization requires explicit contract_status=PASS and safety_status=PASS")

        permission = next(
            (
                authorization.get(key)
                for key in ("shadow_observation", "observation_permission", "permission")
                if authorization.get(key) is not None
            ),
            None,
        )
        explicitly_allowed = (
            authorization.get("authorized") is True
            or authorization.get("shadow_observation_allowed") is True
            or permission == SHADOW_OBSERVATION_ALLOWED
        )
        if not explicitly_allowed:
            raise ValueError("authorization artifact does not explicitly allow shadow observation")

        prerequisite_statuses = {
            key: audit.get(key, {}).get("status")
            for key in (
                "registration_contract",
                "metric_recompute",
                "research_gates",
                "external_signal_replay",
                "data_lineage",
                "risk_sized_replay",
                "stress_replay",
                "pristine_lockbox",
            )
        }
        failed = [key for key, status in prerequisite_statuses.items() if status != "PASS"]
        if failed:
            raise ValueError("authorization prerequisites are not all PASS: " + ", ".join(failed))
        return {
            "status": SHADOW_OBSERVATION_ALLOWED,
            "evidence": {"path": _relative(authorization_path), "sha256": _sha256(authorization_path)},
            "reason": "separate identity-bound authorization passed contract, safety, and audit prerequisites",
            "contract_status": contract_status,
            "safety_status": safety_status,
            "checks": prerequisite_statuses,
        }
    except Exception as exc:
        return {
            "status": "BLOCKED",
            "evidence": ref,
            "reason": f"shadow-observation authorization validation failed: {type(exc).__name__}: {exc}",
        }


def _candidate_audit(candidate: dict[str, Any], environment: dict[str, Any], cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    candidate_id = str(candidate.get("strategy_id") or candidate.get("candidate_id") or "UNKNOWN")
    source_ref = SOURCE_REPORTS.get(candidate_id)
    source_path = (ROOT / source_ref).resolve() if source_ref else Path("")
    payload = _load(source_path) if source_path.is_file() else {}
    result = _result(payload)
    candidate_version = (
        candidate.get("candidate_version")
        or payload.get("candidate_version")
        or result.get("candidate_version")
    )
    registration_payload = result.get("registration") if isinstance(result.get("registration"), dict) else {}
    registration_hash = (
        candidate.get("registration_hash")
        or payload.get("registration_hash")
        or result.get("registration_hash")
        or registration_payload.get("registration_hash")
    )
    registration_ref = (
        candidate.get("registration_ref")
        or (candidate.get("registration") if isinstance(candidate.get("registration"), dict) else None)
        or payload.get("registration_ref")
        or (registration_payload if registration_payload.get("path") else None)
    )
    symbols = [str(item).upper() for item in (candidate.get("symbols") or result.get("symbols") or ["BTC", "ETH", "SOL"])]
    metric_source = source_path
    if candidate_id == "LONG_FROZEN_CORE_69K":
        metric_source = ROOT / "archive/strategy_surface_overflow_20260903/long_69k_parent_reconstruction_ledger_20260831.csv"
    metric = _metric_recompute(result if candidate_id != "LONG_FROZEN_CORE_69K" else {}, metric_source)
    # The core reference report intentionally has no embedded trades; the
    # parent CSV is audited from its parent_net_return_bps column instead.
    if candidate_id == "LONG_FROZEN_CORE_69K":
        frame = pd.read_csv(metric_source)
        rows = frame.to_dict(orient="records")
        values = [_trade_net(row) for row in rows]
        values = [item for item in values if item is not None]
        gross_values = [item for item in (_trade_gross(row) for row in rows) if item is not None]
        reference = _load(ROOT / "analysis/reports/long_69k_raw_parent_reference_20260904.json")
        expected = reference.get("overall") if isinstance(reference.get("overall"), dict) else {}
        actual_net = _summary(values)
        actual_gross = _summary(gross_values)
        # The frozen parent reference reports the winner/loser decomposition
        # and PF of its ``parent_net_return_bps`` series.  The reconstruction
        # CSV has no exit-price column, so a second gross-price series cannot
        # be recomputed from it.  Compare like with like and report that
        # unavailable basis explicitly instead of manufacturing a
        # ``gross_return_bps`` expectation that the reference never carries.
        metric_sources = {
            "trade_count": (expected.get("trade_count"), actual_net.get("trades")),
            "net_return_bps": (expected.get("net_return_bps"), actual_net.get("net_bps")),
            "gross_winner_bps": (expected.get("gross_winner_bps"), actual_net.get("gross_winner_bps")),
            "gross_loser_bps": (expected.get("gross_loser_bps"), actual_net.get("gross_loser_bps")),
            "profit_factor": (expected.get("profit_factor"), actual_net.get("pf")),
            "max_drawdown_bps": (expected.get("max_drawdown_bps"), actual_net.get("max_dd_bps")),
        }
        comparisons = {}
        for key, (expected_raw, actual_raw) in metric_sources.items():
            expected_value = _number(expected_raw)
            actual_value = _number(actual_raw)
            comparisons[key] = {
                "expected": expected_value,
                "actual": actual_value,
                "delta": actual_value - expected_value if expected_value is not None and actual_value is not None else None,
                "pass": expected_value is not None and actual_value is not None and math.isclose(actual_value, expected_value, abs_tol=1e-6),
            }
        comparisons["gross_price_return_bps"] = {
            "expected": None,
            "actual": None,
            "delta": None,
            "pass": False,
            "status": "NOT_RECOMPUTABLE",
            "reason": "parent reconstruction ledger has no exit prices or gross_return_bps column",
        }
        metric = {
            "status": "PASS" if all(item["pass"] for item in comparisons.values()) else "FAIL",
            "source_rows": len(values),
            "net": actual_net,
            "gross": actual_gross,
            "source_artifact": _relative(metric_source),
            "comparisons": comparisons,
        }
    audit = {
        "strategy_id": candidate_id,
        "candidate_version": candidate_version,
        "side": candidate.get("side"),
        "regime": candidate.get("regime"),
        "timeframe": candidate.get("timeframe"),
        "source": {"path": source_ref, "exists": source_path.is_file(), "sha256": _sha256(source_path)},
        "registration_contract": _registration_contract(
            result,
            candidate_id=candidate_id,
            candidate_version=candidate_version,
            registration_ref=registration_ref,
        ),
        "metric_recompute": metric,
        "research_gates": _core_research_gates() if candidate_id == "LONG_FROZEN_CORE_69K" else _research_gates(
            result,
            candidate_id=candidate_id,
            candidate_version=candidate_version,
            registration_hash=registration_hash,
            registration_ref=registration_ref,
        ),
        "data_lineage": _data_lineage(payload, symbols=symbols, cache=cache),
        "external_signal_replay": _source_validation(
            candidate_id,
            payload,
            environment,
            candidate_version=candidate_version,
            registration_hash=registration_hash,
            registration_ref=registration_ref,
        ),
        "risk_sized_replay": {"status": "NOT_REGISTERED", "reason": "risk replay must use a declared wallet/risk profile and raw-signal events; fixed-notional trade returns are not enough"},
        "stress_replay": {"status": "REPORTED_ONLY", "reason": "source report contains a stress result, but an independent raw-signal stress replay is not registered", "reported": _full_metrics(result)},
        "pristine_lockbox": {"status": "NOT_REGISTERED", "used_for_selection": None, "reason": "no pre-registered untouched snapshot is attached to this historical run"},
        "live_eligibility": "BLOCKED",
    }
    audit["shadow_authorization"] = _validated_shadow_authorization(
        candidate,
        payload,
        audit,
        source_path=source_path,
    )
    audit["shadow_observation"] = audit["shadow_authorization"]["status"]
    return audit


def build_report(catalog_path: Path = CATALOG) -> dict[str, Any]:
    catalog = _load(catalog_path)
    environment = build_environment_report()
    cache: dict[str, dict[str, Any]] = {}
    raw_catalog_items = catalog.get("strategies")
    catalog_items = raw_catalog_items if isinstance(raw_catalog_items, list) else []
    catalog_ids = [
        str(item.get("strategy_id") or item.get("candidate_id") or "UNKNOWN")
        if isinstance(item, dict)
        else "UNKNOWN"
        for item in catalog_items
    ]
    catalog_unique = len(catalog_ids) == len(set(catalog_ids))
    catalog_contract_pass = bool(
        catalog.get("catalog_id") == LEGACY_CATALOG_ID
        and isinstance(raw_catalog_items, list)
        and bool(raw_catalog_items)
        and all(isinstance(item, dict) for item in raw_catalog_items)
        and all(isinstance(item.get("strategy_id") or item.get("candidate_id"), str) for item in raw_catalog_items)
        and catalog_unique
        and set(catalog_ids) == EXPECTED_LEGACY_CATALOG_IDS
        and type(catalog.get("active_strategy_count")) is int
        and catalog["active_strategy_count"] == len(raw_catalog_items)
    )
    candidates = [_candidate_audit(item, environment, cache) for item in catalog_items if isinstance(item, dict)]
    has_candidates = bool(candidates)
    arithmetic_pass = has_candidates and all(item["metric_recompute"].get("status") == "PASS" for item in candidates)
    research_pass = has_candidates and all(item["research_gates"].get("status") == "PASS" for item in candidates)
    research_complete = research_pass and bool(candidates)
    external_pass = has_candidates and all(item["external_signal_replay"].get("status") == "PASS" for item in candidates) and environment.get("external_engine_gate") == "PASS"
    data_lineage_pass = has_candidates and all(item["data_lineage"].get("status") == "PASS" for item in candidates)
    risk_pass = has_candidates and all(item["risk_sized_replay"].get("status") == "PASS" for item in candidates)
    stress_pass = has_candidates and all(item["stress_replay"].get("status") == "PASS" for item in candidates)
    lockbox_pass = has_candidates and all(item["pristine_lockbox"].get("status") == "PASS" for item in candidates)
    full_gate_pass = all((catalog_contract_pass, arithmetic_pass, research_complete, external_pass, data_lineage_pass, risk_pass, stress_pass, lockbox_pass))
    if not catalog_contract_pass:
        decision = "LEGACY_CATALOG_CONTRACT_BLOCKED"
    elif full_gate_pass:
        decision = "INDEPENDENT_VALIDATION_READY"
    elif not external_pass:
        decision = "RESEARCH_EVIDENCE_AUDITED_EXTERNAL_VALIDATION_BLOCKED"
    else:
        decision = "EXTERNAL_VALIDATION_PASS_REMAINING_CONTROLS_BLOCKED"
    return {
        "schema_version": "strategy_gate_audit_v1",
        "report": "LEGACY_STRATEGY_GATE_AUDIT",
        "audit_scope": {
            "catalog_id": catalog.get("catalog_id"),
            "catalog_path": _relative(catalog_path),
            "catalog_is_legacy": catalog.get("catalog_id") == LEGACY_CATALOG_ID,
            "catalog_unique_candidate_ids": catalog_unique,
            "catalog_contract_pass": catalog_contract_pass,
            "expected_legacy_candidate_ids": sorted(EXPECTED_LEGACY_CATALOG_IDS),
            "current_shadow_roster": sorted(CURRENT_SHADOW_ROSTER),
            "covers_current_shadow_roster": set(catalog_ids) == CURRENT_SHADOW_ROSTER,
            "warning": "This audit is historical catalog evidence; it never authorizes or represents the current three-reference shadow roster.",
        },
        "generated_at": _now(),
        "research_only": True,
        "candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "environment": environment,
        "catalog": {"path": _relative(catalog_path), "sha256": _sha256(catalog_path)},
        "candidates": candidates,
        "decision": decision,
        "summary": {
            "candidate_count": len(candidates),
            "catalog_contract": "PASS" if catalog_contract_pass else "BLOCKED",
            "arithmetic_recompute": "PASS" if arithmetic_pass else "FAIL",
            "reported_research_gates": "PASS" if research_complete else "MIXED_OR_MISSING",
            "external_validation": "PASS" if external_pass else "BLOCKED",
            "data_lineage": "PASS" if data_lineage_pass else "BLOCKED",
            "risk_sized_replay": "PASS" if risk_pass else "BLOCKED",
            "stress_replay": "PASS" if stress_pass else "BLOCKED",
            "pristine_lockbox": "PASS" if lockbox_pass else "BLOCKED",
            "full_strategy_gate": "PASS" if full_gate_pass else "BLOCKED",
            "live": "BLOCKED",
        },
        "warnings": [
            "This command audits the legacy strategy_surface_20260903 catalog; it is not the current three-reference shadow acceptance gate.",
            "The legacy catalog must contain exactly the five registered strategy identities; malformed, duplicate, or partial catalogs are blocked.",
            "VectorBT/Backtrader fill parity is not source-independent signal validation.",
            "A saved-report PASS is contract metadata, not a new independent data provider or engine run.",
            "Legacy temporal slices, trade resampling and inherited stress values remain diagnostic/NOT_VALIDATED; no strategy is promoted by this command.",
            "Matching the current parquet hash is source integrity only; without an independent snapshot the lineage status remains PROVISIONAL.",
        ],
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    summary = report.get("summary", {})
    environment = report.get("environment", {})
    lines = [
        "# Legacy Strategy Gate Audit",
        "",
        "Bu rapor yalnızca strateji doğrulama kanıtlarını denetler; backtest çalıştırmaz, bundle üretmez ve canlıya terfi ettirmez.",
        "",
        f"Karar: **{report.get('decision')}**",
        f"- Arithmetic recompute: `{summary.get('arithmetic_recompute')}`",
        f"- Saved research gates: `{summary.get('reported_research_gates')}`",
        f"- External validation: `{summary.get('external_validation')}`",
        f"- Data lineage: `{summary.get('data_lineage')}`",
        f"- Risk-sized replay: `{summary.get('risk_sized_replay')}`",
        f"- Stress replay: `{summary.get('stress_replay')}`",
        f"- Pristine lockbox: `{summary.get('pristine_lockbox')}`",
        f"- Full strategy gate: `{summary.get('full_strategy_gate')}`",
        f"- Live: `{summary.get('live')}`",
        f"- VectorBT/Backtrader engine gate: `{environment.get('external_engine_gate')}`",
        f"- Raw replay model gate: `{environment.get('research_model_gate')}`",
        f"- Missing external engines: `{', '.join(environment.get('missing_external_engines', [])) or 'none'}`",
        f"- Missing research dependencies: `{', '.join(environment.get('missing_research_dependencies', [])) or 'none'}`",
        "",
        "| Candidate | Arithmetic | Research gates | Raw replay | Data lineage | Risk | Stress | Lockbox |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in report.get("candidates", []):
        lines.append(
            f"| `{item.get('strategy_id')}` | {item.get('metric_recompute', {}).get('status')} | {item.get('research_gates', {}).get('status')} | {item.get('external_signal_replay', {}).get('status')} | {item.get('data_lineage', {}).get('status')} | {item.get('risk_sized_replay', {}).get('status')} | {item.get('stress_replay', {}).get('status')} | {item.get('pristine_lockbox', {}).get('status')} |"
        )
    lines.extend([
        "",
        "## Yorum",
        "",
        "Saved research gate değerleri yalnızca rapor sözleşmesini yansıtır; legacy trade-slice WF, IID Monte Carlo ve inherited stress değerleri bilimsel PASS değildir. Gerçek bağımsız doğrulama için raw signal replay, veri/feature snapshot, risk-sized replay ve önceden kilitlenmiş lockbox gerekir.",
        "",
        "Harici engine kurulumu tamamlanmadan VectorBT/Backtrader sonucu PASS sayılamaz.",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=str(CATALOG))
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report = build_report(Path(args.catalog).resolve())
    report["report_hash"] = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    output = Path(args.save).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, Path(args.markdown).resolve())
    print(json.dumps({"decision": report["decision"], "summary": report["summary"], "report": _relative(output)}, ensure_ascii=False))
    return 0 if report["decision"] == "INDEPENDENT_VALIDATION_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
