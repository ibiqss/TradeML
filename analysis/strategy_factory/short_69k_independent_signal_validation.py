# -*- coding: utf-8 -*-
"""Independent raw-data validation for the two frozen SHORT references.

The module deliberately keeps the signal path separate from the live adapter:
raw/context frames are loaded, the frozen historical-replay joblib is evaluated,
and the regime gate and closed-candle lifecycle are applied before the canonical
runtime event artifact is opened for comparison.  Production shadow bundles
are lineage/schema checked separately.  This is provenance evidence only; it
is not a promotion or shadow-approval mechanism.
"""

from __future__ import annotations

import argparse
import builtins
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import platform
from pathlib import Path
import re
import sys
from collections import Counter
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory import research_governance  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.backtrader_reference_strategy import run_engine  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402


VERSION = "short_69k_independent_signal_validation_v1"
SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 96
START = pd.Timestamp("2024-08-22T09:00:00Z")
SPLIT = pd.Timestamp("2026-01-15T09:00:00Z")
END = pd.Timestamp("2026-08-22T09:00:00Z")
RESEARCH_VERSION = "causal_ranker_reference_h96_20260907_v6"
RUNTIME_VERSION = "three_reference_runtime_prepare_v1"
SCENARIO_ID = "RAW_REFERENCE_FIXED20_BPS"
ENGINE = "backtrader_reference_event_loop"
FEATURE_SCHEMA_HASH = "1406a8a6d1983e9b78124c59318d297564604ccf89b0c53682cab4aa0ceca6b3"
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")

BASE_FEATURES = (
    "return24", "range_position48", "close_location", "rvol20", "shock_ratio",
    "atr_rank_240", "compression_ratio96", "efficiency_96", "flow_delta",
    "flow_z48", "delta_ratio", "oi_pct_6", "oi_pct_24", "funding_z_48",
    "relative_strength_24", "peer_basket_return_24", "large_delta_ratio_50k",
    "large_sell_p95_240", "atr_pct", "z48", "range", "range20_mean",
)
FEATURE_COLUMNS = BASE_FEATURES + ("close_ema24_gap", "ema24_ema96_gap", "range_ratio")

SPECS: dict[str, dict[str, Any]] = {
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": {
        "regime": "SIDEWAYS_LOWVOL",
        "bundle_root": ROOT / "analysis/runs/reference-shadow-20260910v7_1",
        "validation_root": ROOT / "analysis/reports/three_reference_runtime_prepare_20260908_v1/short_causal_ranker_sideways_h96",
        "comparison": ROOT / "analysis/runs/reference-shadow-20260910v7_1/artifacts/trades.parquet",
        "signal_start": SPLIT,
        "label": "sideways",
    },
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": {
        "regime": "TRANSITION",
        "bundle_root": ROOT / "analysis/runs/reference-shadow-20260910v7_2",
        "validation_root": ROOT / "analysis/reports/three_reference_runtime_prepare_20260908_v1/short_causal_ranker_transition_h96",
        "comparison": ROOT / "analysis/runs/reference-shadow-20260910v7_2/artifacts/trades.parquet",
        "signal_start": SPLIT,
        "label": "transition",
    },
}


def _required_registration_dependencies(candidate_id: str) -> set[str]:
    """Return every fixed file read by the short raw-signal adapter.

    The short adapter has two model roots in addition to the raw/context
    frames: the historical-replay models used to generate the independent
    mask and the production artifacts used for a separate lineage check.
    Pinning only the three OHLCV files leaves those fixed paths mutable while
    preserving the same registration identity, so resolve the nested model
    references and require their hashes in the registration too.
    """

    if candidate_id not in SPECS:
        raise ValueError(f"unknown candidate: {candidate_id}")
    spec = SPECS[candidate_id]
    required_paths = {
        "analysis/strategy_factory/short_69k_independent_signal_validation.py",
        "analysis/strategy_factory/event_study_core.py",
        "analysis/strategy_factory/backtrader_reference_strategy.py",
        "analysis/strategy_factory/regime_mechanism_search.py",
        "analysis/strategy_factory/contextual_regime_research.py",
        "analysis/strategy_factory/research_experiment.py",
        "analysis/strategy_factory/regime_contract.py",
        "analysis/strategy_factory/recent_regime_edge_search.py",
        "analysis/pipeline_contracts.py",
    }

    def add(path: Path, label: str) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(ROOT.resolve()) or not resolved.is_file():
            raise ValueError(f"short registration dependency is unavailable: {label}")
        required_paths.add(_relative(resolved))
        return resolved

    for symbol in SYMBOLS:
        key = f"{symbol}USDT"
        add(ROOT / "data/historical" / f"{key}_1h.parquet", f"historical frame ({symbol})")
        add(ROOT / "data/microstructure" / f"{key}_aggtrades_1h.parquet", f"aggtrade frame ({symbol})")
        add(ROOT / "data/futures_context" / f"{key}_metrics_5m.parquet", f"metrics context ({symbol})")
        add(ROOT / "data/futures_context" / f"{key}_open_interest_1h.parquet", f"open-interest context ({symbol})")
        add(ROOT / "data/futures_context" / f"{key}_funding.parquet", f"funding context ({symbol})")

    bundle_root = Path(spec["bundle_root"])
    bundle_path = add(bundle_root / "shadow_bundle.json", "production shadow bundle")
    try:
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("short registration production shadow bundle is not readable") from exc
    model_artifacts = bundle.get("strategy_parameters", {}).get("model_artifacts", {})
    if not isinstance(model_artifacts, dict):
        raise ValueError("short registration production model declarations are missing")
    for symbol in SYMBOLS:
        declared = model_artifacts.get(symbol)
        if not isinstance(declared, dict):
            raise ValueError(f"short registration production model declaration is missing: {symbol}")
        meta_path = add(
            _resolve_model_path(bundle_root, declared.get("path"), label=f"production model metadata ({symbol})"),
            f"production model metadata ({symbol})",
        )
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"short registration production metadata is not readable: {symbol}") from exc
        artifact = metadata.get("model_artifact") if isinstance(metadata, dict) else None
        if not isinstance(artifact, dict):
            raise ValueError(f"short registration production model artifact is missing: {symbol}")
        add(
            _resolve_model_path(meta_path.parent, artifact.get("path"), label=f"production model artifact ({symbol})"),
            f"production model artifact ({symbol})",
        )

    validation_root = Path(spec["validation_root"])
    for symbol in SYMBOLS:
        meta_path = add(
            validation_root / f"{symbol}_historical_replay.json",
            f"historical replay metadata ({symbol})",
        )
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"short registration historical metadata is not readable: {symbol}") from exc
        artifact = metadata.get("model_artifact") if isinstance(metadata, dict) else None
        if not isinstance(artifact, dict):
            raise ValueError(f"short registration historical model artifact is missing: {symbol}")
        add(
            _resolve_model_path(meta_path.parent, artifact.get("path"), label=f"historical model artifact ({symbol})"),
            f"historical model artifact ({symbol})",
        )
    return required_paths


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _ref(path: Path) -> dict[str, str]:
    return {"path": _relative(path), "sha256": _sha256(path)}


def _ref_with_hash(path: Path, sha256: str) -> dict[str, str]:
    return {"path": _relative(path), "sha256": sha256}


def _reject_symlink_components(path: Path, anchor: Path, label: str) -> None:
    """Reject symlinked model roots and path components before any file read."""

    path = path.absolute()
    anchor = anchor.absolute()
    try:
        relative = path.relative_to(anchor)
    except ValueError:
        return
    current = anchor
    if current.is_symlink():
        raise ValueError(f"{label} uses a symlinked root")
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"{label} uses a symlink path")


def _resolve_model_path(root: Path, value: Any, *, label: str) -> Path:
    """Resolve a metadata path only after enforcing project/root containment."""

    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty relative path")
    try:
        relative = Path(value)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not a valid relative path") from exc
    if relative.is_absolute():
        raise ValueError(f"{label} must not be absolute")
    if any(part == ".." for part in relative.parts):
        raise ValueError(f"{label} contains traversal")

    try:
        project_root = Path(ROOT).resolve(strict=True)
        root_lexical = Path(root).absolute()
        root_resolved = root_lexical.resolve(strict=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} root cannot be resolved") from exc
    if not root_resolved.is_dir():
        raise ValueError(f"{label} root is not a directory")
    if not root_resolved.is_relative_to(project_root):
        raise ValueError(f"{label} root is outside the project")
    _reject_symlink_components(root_lexical, project_root, label)

    candidate_lexical = root_lexical / relative
    _reject_symlink_components(candidate_lexical, root_lexical, label)
    try:
        candidate = candidate_lexical.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{label} cannot be resolved") from exc
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"{label} escapes the model root")
    if not candidate.is_relative_to(project_root):
        raise ValueError(f"{label} is outside the project")
    if not candidate.is_file():
        raise ValueError(f"{label} is not a file")
    return candidate


def _validated_sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} requires a SHA-256 hash")
    return value.lower()


def _read_hashed_bytes(path: Path, expected: Any, *, label: str) -> tuple[bytes, str]:
    expected_hash = _validated_sha256(expected, label=label)
    raw = path.read_bytes()
    actual_hash = hashlib.sha256(raw).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError(f"{label} hash drift")
    return raw, actual_hash


def _read_model_metadata(reference: dict[str, Any], *, label: str) -> tuple[Path, dict[str, Any]]:
    """Read a previously verified metadata reference without widening its path."""

    if not isinstance(reference, dict):
        raise ValueError(f"{label} declaration is missing")
    path = _resolve_model_path(ROOT, reference.get("path"), label=label)
    raw, _ = _read_hashed_bytes(path, reference.get("sha256"), label=label)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return path, value


def _write_json(path: Path, value: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    return path


def _same_path(value: Any, target: Path) -> bool:
    try:
        return Path(value).resolve() == target.resolve()
    except (OSError, TypeError, ValueError):
        return False


@contextmanager
def _deny_comparison_reads(targets: Iterable[Path]):
    """Guard every ordinary read API while the raw signal is being built."""

    blocked = tuple(path.resolve() for path in targets)
    def is_blocked(value: Any) -> bool:
        return any(_same_path(value, path) for path in blocked)

    original_open = builtins.open
    original_read_parquet = pd.read_parquet
    original_read_csv = pd.read_csv
    original_path_open = Path.open
    original_read_text = Path.read_text
    original_read_bytes = Path.read_bytes

    def guarded_open(file, *args, **kwargs):
        if is_blocked(file):
            raise RuntimeError("canonical comparison ledger was accessed during raw generation")
        return original_open(file, *args, **kwargs)

    def guarded_read_parquet(path, *args, **kwargs):
        if is_blocked(path):
            raise RuntimeError("canonical comparison ledger was accessed during raw generation")
        return original_read_parquet(path, *args, **kwargs)

    def guarded_read_csv(path, *args, **kwargs):
        if is_blocked(path):
            raise RuntimeError("canonical comparison ledger was accessed during raw generation")
        return original_read_csv(path, *args, **kwargs)

    def guarded_path_open(self, *args, **kwargs):
        if is_blocked(self):
            raise RuntimeError("canonical comparison ledger was accessed during raw generation")
        return original_path_open(self, *args, **kwargs)

    def guarded_read_text(self, *args, **kwargs):
        if is_blocked(self):
            raise RuntimeError("canonical comparison ledger was accessed during raw generation")
        return original_read_text(self, *args, **kwargs)

    def guarded_read_bytes(self, *args, **kwargs):
        if is_blocked(self):
            raise RuntimeError("canonical comparison ledger was accessed during raw generation")
        return original_read_bytes(self, *args, **kwargs)

    builtins.open = guarded_open
    pd.read_parquet = guarded_read_parquet
    pd.read_csv = guarded_read_csv
    Path.open = guarded_path_open
    Path.read_text = guarded_read_text
    Path.read_bytes = guarded_read_bytes
    try:
        yield
    finally:
        builtins.open = original_open
        pd.read_parquet = original_read_parquet
        pd.read_csv = original_read_csv
        Path.open = original_path_open
        Path.read_text = original_read_text
        Path.read_bytes = original_read_bytes


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the published 25-column closed-bar feature surface."""

    out = pd.DataFrame(index=frame.index)
    for name in BASE_FEATURES:
        if name not in frame:
            raise ValueError(f"raw frame is missing feature: {name}")
        out[name] = pd.to_numeric(frame[name], errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    ema24 = pd.to_numeric(frame["ema24"], errors="coerce")
    ema96 = pd.to_numeric(frame["ema96"], errors="coerce")
    out["close_ema24_gap"] = close / ema24 - 1.0
    out["ema24_ema96_gap"] = ema24 / ema96 - 1.0
    out["range_ratio"] = out["range"] / out["range20_mean"].replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def _load_model_set(root: Path, candidate_id: str, purpose: str, *, declared_bundle: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and verify frozen artifacts without the live frozen-model helper."""

    try:
        import joblib
    except ImportError as exc:  # pragma: no cover - environment contract
        raise RuntimeError("joblib is required for direct frozen model validation") from exc

    root = Path(root)
    bundle = declared_bundle or {}
    params = bundle.get("strategy_parameters", {})
    if declared_bundle is not None:
        if bundle.get("candidate_id") != candidate_id or bundle.get("side") != "SHORT" or bundle.get("timeframe") != "1h":
            raise ValueError("bundle identity/side/timeframe mismatch")
        if params.get("feature_schema_hash") != FEATURE_SCHEMA_HASH:
            raise ValueError("bundle feature schema drift")
        if bundle.get("execution_profile", {}).get("horizon_bars") != HORIZON:
            raise ValueError("bundle horizon drift")

    models: dict[str, Any] = {}
    metadata: dict[str, Any] = {"purpose": purpose, "symbols": {}}
    for symbol in SYMBOLS:
        if declared_bundle is not None:
            declared = params.get("model_artifacts", {}).get(symbol)
            if not isinstance(declared, dict):
                raise ValueError(f"missing model metadata declaration: {symbol}")
            meta_path = _resolve_model_path(
                root,
                declared.get("path"),
                label=f"model metadata path ({symbol})",
            )
            meta_bytes, meta_hash = _read_hashed_bytes(
                meta_path,
                declared.get("sha256"),
                label=f"model metadata ({symbol})",
            )
        else:
            meta_path = _resolve_model_path(
                root,
                f"{symbol}_{purpose}.json",
                label=f"model metadata path ({symbol})",
            )
            meta_bytes = meta_path.read_bytes()
            meta_hash = hashlib.sha256(meta_bytes).hexdigest()
        meta = json.loads(meta_bytes)
        if not isinstance(meta, dict):
            raise ValueError(f"model metadata must be a JSON object: {symbol}")
        if meta.get("candidate_id") != candidate_id or meta.get("symbol") != symbol:
            raise ValueError(f"model identity mismatch: {symbol}")
        if meta.get("feature_schema_hash") != FEATURE_SCHEMA_HASH:
            raise ValueError(f"model feature schema mismatch: {symbol}")
        columns = tuple(meta.get("feature_columns", ()))
        if columns != FEATURE_COLUMNS:
            raise ValueError(f"model feature columns mismatch: {symbol}")
        if meta.get("model_purpose") != purpose or meta.get("live_execution_enabled") is not False:
            raise ValueError(f"model safety metadata mismatch: {symbol}")
        artifact = meta.get("model_artifact", {})
        if not isinstance(artifact, dict):
            raise ValueError(f"model artifact metadata missing: {symbol}")
        model_path = _resolve_model_path(
            meta_path.parent,
            artifact.get("path"),
            label=f"model artifact path ({symbol})",
        )
        model_bytes, model_hash = _read_hashed_bytes(
            model_path,
            artifact.get("sha256"),
            label=f"model artifact ({symbol})",
        )
        models[symbol] = joblib.load(io.BytesIO(model_bytes))
        metadata["symbols"][symbol] = {
            "metadata": _ref_with_hash(meta_path, meta_hash),
            "model_artifact": _ref_with_hash(model_path, model_hash),
            "candidate_version": meta.get("candidate_version"),
            "threshold": float(meta["threshold"]),
            "feature_schema_hash": meta["feature_schema_hash"],
        }
    return models, metadata


def _load_bundle_models(spec: dict[str, Any], candidate_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the production bundle separately from historical replay."""

    root = Path(spec["bundle_root"])
    bundle_path = _resolve_model_path(root, "shadow_bundle.json", label="shadow bundle path")
    bundle = json.loads(bundle_path.read_bytes())
    if not isinstance(bundle, dict):
        raise ValueError("shadow bundle must be a JSON object")
    models, metadata = _load_model_set(root, candidate_id, "production", declared_bundle=bundle)
    metadata["bundle_path"] = _ref(bundle_path)
    return models, metadata


def _predict_mask(frame: pd.DataFrame, model: Any, meta: dict[str, Any], regime: str) -> tuple[pd.Series, pd.Series]:
    if meta.get("feature_schema_hash") != FEATURE_SCHEMA_HASH or tuple(meta.get("feature_columns", ())) != FEATURE_COLUMNS:
        raise ValueError("model feature metadata mismatch")
    x = _features(frame)
    medians = pd.Series(meta.get("training_medians", {}), dtype=float)
    x = x.loc[:, list(FEATURE_COLUMNS)].fillna(medians.reindex(FEATURE_COLUMNS)).fillna(0.0)
    scores = pd.Series(model.predict(x), index=frame.index, dtype=float)
    regime_table = frame.attrs.get("_contract_regime_table")
    if not isinstance(regime_table, pd.DataFrame) or "regime_id" not in regime_table:
        raise ValueError("independent regime table missing")
    regime_mask = regime_table["regime_id"].reindex(frame.index).eq(regime).fillna(False)
    mask = (scores >= float(meta["threshold"])) & regime_mask
    return mask.fillna(False), scores


def _event_frame(frames: dict[str, pd.DataFrame], masks: dict[str, pd.Series], *, candidate_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    signal_start = pd.Timestamp(SPECS[candidate_id]["signal_start"])
    per_symbol: dict[str, Any] = {}
    engine_frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        frame = frames[symbol]
        scoped = masks[symbol].reindex(frame.index).fillna(False) & (frame.index >= signal_start) & (frame.index < END)
        raw_times = frame.index[scoped]
        signal_snapshot = _full_mask_snapshot(frame, scoped, start=signal_start, end=END)
        signal_hash = hashlib.sha256("\n".join(stamp.isoformat() for stamp in raw_times).encode()).hexdigest()
        per_symbol[symbol] = {
            "raw_signal_count": int(scoped.sum()),
            "raw_signal_mask_sha256": signal_hash,
            "raw_signal_mask_full_sha256": signal_snapshot["sha256"],
            "raw_signal_mask_rows": signal_snapshot["rows"],
        }
        engine_frame = frame[["open", "high", "low", "close", "volume"]].copy()
        engine_frame["setup"] = scoped.astype(float)
        engine_frame["oi6"] = 0.0
        engine_frame["shock"] = 0.0
        engine_frame.attrs = {}
        engine_frames[symbol] = engine_frame

    # This is a generic lifecycle/accounting engine.  It receives only the
    # independently generated setup mask; it never sees the comparison ledger.
    result = run_engine(engine_frames, side="SHORT", delay=0, horizon=HORIZON, exit_mode="next_open", cost_bps=20.0)
    rows: list[dict[str, Any]] = []
    for item in result["trades"]:
        symbol = str(item["symbol"]).upper()
        frame = frames[symbol]
        stamp = pd.Timestamp(item["signal_time"])
        signal_pos = int(frame.index.get_loc(stamp))
        entry_pos = int(frame.index.get_loc(pd.Timestamp(item["entry_time"])))
        exit_pos = int(frame.index.get_loc(pd.Timestamp(item["exit_time"])))
        rows.append({
            "candidate_id": candidate_id,
            "candidate_version": RUNTIME_VERSION,
            "regime": SPECS[candidate_id]["regime"],
            "timeframe": "1h", "side": "SHORT", "scenario_id": SCENARIO_ID, "engine": ENGINE, "symbol": symbol,
            "signal_time": stamp.isoformat(),
            "entry_time": pd.Timestamp(item["entry_time"]).isoformat(),
            "outcome_available_at": pd.Timestamp(item["outcome_available_at"]).isoformat(),
            "signal_index": signal_pos, "entry_index": entry_pos, "exit_index": exit_pos,
            "entry_price": float(item["entry_price"]), "exit_price": float(item["exit_price"]),
            "trade_id": f"{symbol}__{stamp.isoformat()}",
        })
    for symbol in SYMBOLS:
        accepted = [row["signal_time"] for row in rows if row["symbol"] == symbol]
        per_symbol[symbol]["accepted_event_count"] = len(accepted)
        per_symbol[symbol]["accepted_signal_times"] = accepted
    return pd.DataFrame(rows), per_symbol


def generate_raw_events(candidate_id: str) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Generate raw signals and events before any canonical comparison read."""

    spec = SPECS[candidate_id]
    with _deny_comparison_reads((spec["comparison"],)):
        frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
        # The historical replay model is the only frozen model set paired with
        # a full evaluation event artifact.  The production bundle is checked
        # separately for shadow lineage and is never retrofitted into that
        # historical baseline.
        models, model_meta = _load_model_set(Path(spec["validation_root"]), candidate_id, "historical_replay")
        production_models, production_meta = _load_bundle_models(spec, candidate_id)
        masks: dict[str, pd.Series] = {}
        production_masks: dict[str, pd.Series] = {}
        scores: dict[str, pd.Series] = {}
        for symbol in SYMBOLS:
            _, meta = _read_model_metadata(
                model_meta["symbols"][symbol]["metadata"],
                label=f"historical model metadata ({symbol})",
            )
            masks[symbol], scores[symbol] = _predict_mask(frames[symbol], models[symbol], meta, spec["regime"])
            _, production_metadata = _read_model_metadata(
                production_meta["symbols"][symbol]["metadata"],
                label=f"production model metadata ({symbol})",
            )
            production_masks[symbol], _ = _predict_mask(
                frames[symbol], production_models[symbol], production_metadata, spec["regime"]
            )
        events, signal_evidence = _event_frame(frames, masks, candidate_id=candidate_id)
        signal_evidence["signal_mask_comparison"] = compare_signal_masks(
            production_masks,
            masks,
            frames,
            start=pd.Timestamp(spec["signal_start"]),
            end=END,
        )
        signal_evidence["mask_scope"] = {
            "start": pd.Timestamp(spec["signal_start"]).isoformat(),
            "end": END.isoformat(),
            "symbols": list(SYMBOLS),
            "timeframe": "1h",
        }
    signal_evidence["model_metadata"] = model_meta
    signal_evidence["production_bundle_metadata"] = production_meta
    signal_evidence["score_ranges"] = {symbol: {"min": float(scores[symbol].min()), "max": float(scores[symbol].max())} for symbol in SYMBOLS}
    return events, signal_evidence, frames


def load_comparison_source(candidate_id: str) -> pd.DataFrame:
    source = pd.read_parquet(SPECS[candidate_id]["comparison"])
    required = {"trade_id", "candidate_id", "candidate_version", "regime", "timeframe", "side", "symbol", "signal_available_at", "entry_time", "entry_price", "exit_price", "net_return_bps", "scenario_id"}
    missing = sorted(required - set(source.columns))
    if "actual_exit_time" not in source.columns and "exit_time" not in source.columns:
        missing.append("actual_exit_time|exit_time")
    if missing:
        raise ValueError(f"comparison source missing columns: {missing}")
    source = source.copy()
    # Runtime preparation records both the closed signal candle and the later
    # availability timestamp.  Signal parity is keyed by the former; the
    # latter is an execution/ledger field.
    signal_column = "signal_time" if "signal_time" in source.columns else "signal_available_at"
    source["signal_time"] = pd.to_datetime(source[signal_column], utc=True)
    source["entry_time"] = pd.to_datetime(source["entry_time"], utc=True)
    exit_column = "actual_exit_time" if "actual_exit_time" in source.columns else "exit_time"
    source["outcome_available_at"] = pd.to_datetime(source[exit_column], utc=True)
    return source.sort_values(["symbol", "signal_time"], kind="stable").reset_index(drop=True)


def _key(row: pd.Series) -> tuple[str, str]:
    return str(row["symbol"]).upper(), pd.Timestamp(row["signal_time"]).isoformat()


def _duration_values(frame: pd.DataFrame, start: str, end: str) -> list[pd.Timedelta]:
    return sorted({pd.Timestamp(row[end]) - pd.Timestamp(row[start]) for _, row in frame.iterrows()})


def _duration_payload(values: list[pd.Timedelta]) -> dict[str, Any]:
    one_hour = timedelta(hours=1)
    bars: list[int | float] = []
    for value in values:
        ratio = float(value / one_hour)
        bars.append(int(ratio) if ratio.is_integer() else ratio)
    return {"bars": bars, "exact": [str(value) for value in values]}


def _duplicate_keys(frame: pd.DataFrame) -> list[dict[str, Any]]:
    counts = Counter(_key(row) for _, row in frame.iterrows())
    return [{"symbol": key[0], "signal_time": key[1], "count": count} for key, count in sorted(counts.items()) if count > 1]


def _full_mask_snapshot(
    frame: pd.DataFrame,
    mask: pd.Series,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, Any]:
    scope = (frame.index >= start) & (frame.index < end)
    scoped = mask.reindex(frame.index).fillna(False).astype(bool)
    decisions = [
        {"time": stamp.isoformat(), "signal": bool(value)}
        for stamp, value in zip(frame.index[scope], scoped[scope])
    ]
    lines = [f"{decision['time']}|{int(decision['signal'])}" for decision in decisions]
    return {
        "rows": int(len(lines)),
        "true_count": int(scoped[scope].sum()),
        "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
        "decisions": decisions,
        "scope_start": start.isoformat(),
        "scope_end": end.isoformat(),
        "timeframe": "1h",
    }


def compare_signal_masks(
    expected: dict[str, pd.Series],
    actual: dict[str, pd.Series],
    frames: dict[str, pd.DataFrame],
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, Any]:
    """Compare every scoped bar, including suppressed/false signal decisions."""

    mismatches: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for symbol in SYMBOLS:
        frame = frames.get(symbol)
        if frame is None or symbol not in expected or symbol not in actual:
            mismatches.append({"symbol": symbol, "reason": "missing_mask_or_frame"})
            continue
        expected_mask = expected[symbol].reindex(frame.index).fillna(False).astype(bool)
        actual_mask = actual[symbol].reindex(frame.index).fillna(False).astype(bool)
        scope = (frame.index >= start) & (frame.index < end)
        differing = np.flatnonzero((expected_mask.to_numpy() != actual_mask.to_numpy()) & scope)
        details[symbol] = {
            "expected": _full_mask_snapshot(frame, expected_mask, start=start, end=end),
            "actual": _full_mask_snapshot(frame, actual_mask, start=start, end=end),
            "mismatch_count": int(len(differing)),
        }
        mismatches.extend({"symbol": symbol, "index": int(index)} for index in differing[:100])
    return {
        "status": "PASS" if not mismatches and set(expected) == set(actual) == set(SYMBOLS) else "FAIL",
        "mismatch_count": int(len(mismatches)),
        "mismatches": mismatches,
        "by_symbol": details,
    }


def compare_events(
    source: pd.DataFrame,
    generated: pd.DataFrame,
    *,
    expected_identity: dict[str, Any],
) -> dict[str, Any]:
    identity_mismatches: list[dict[str, Any]] = []
    source_identity: dict[str, list[str]] = {}
    generated_identity: dict[str, list[str]] = {}
    for field, expected_value in expected_identity.items():
        expected_text = str(expected_value)
        for label, frame, observed in (
            ("source", source, source_identity),
            ("generated", generated, generated_identity),
        ):
            if field not in frame:
                observed[field] = []
                identity_mismatches.append({"side": label, "field": field, "expected": expected_text, "actual": None})
                continue
            values = sorted({str(value) for value in frame[field].dropna().tolist()})
            if frame[field].isna().any():
                values.append("<NULL>")
            observed[field] = values
            if values != [expected_text]:
                identity_mismatches.append({"side": label, "field": field, "expected": expected_text, "actual": values})

    source_duplicates = _duplicate_keys(source)
    generated_duplicates = _duplicate_keys(generated)
    expected = {_key(row): row for _, row in source.iterrows()}
    actual = {_key(row): row for _, row in generated.iterrows()}
    mismatches: list[dict[str, Any]] = []
    for key in sorted(set(expected) | set(actual)):
        left, right = expected.get(key), actual.get(key)
        if left is None or right is None:
            mismatches.append({"key": list(key), "field": "presence", "expected": left is not None, "actual": right is not None})
            continue
        for field in ("entry_time", "outcome_available_at", "entry_price", "exit_price"):
            if field not in left.index or field not in right.index:
                mismatches.append({"key": list(key), "field": field, "expected": left.get(field), "actual": right.get(field)})
                continue
            if field in {"entry_time", "outcome_available_at"}:
                equal = pd.Timestamp(left[field]) == pd.Timestamp(right[field])
                expected_value = pd.Timestamp(left[field]).isoformat()
                actual_value = pd.Timestamp(right[field]).isoformat()
            else:
                equal = (pd.isna(left[field]) and pd.isna(right[field])) or left[field] == right[field]
                expected_value = left[field]
                actual_value = right[field]
            if not equal:
                mismatches.append({"key": list(key), "field": field, "expected": expected_value, "actual": actual_value})
    source_delays = _duration_values(source, "signal_time", "entry_time")
    generated_delays = _duration_values(generated, "signal_time", "entry_time")
    holding_expected = _duration_values(source, "entry_time", "outcome_available_at")
    holding_actual = _duration_values(generated, "entry_time", "outcome_available_at")
    timing_status = source_delays == generated_delays == [timedelta(hours=1)]
    holding_status = holding_expected == holding_actual == [timedelta(hours=HORIZON)]
    expected_delay_payload = _duration_payload(source_delays)
    actual_delay_payload = _duration_payload(generated_delays)
    delay_payload = {"expected": expected_delay_payload["bars"], "actual": actual_delay_payload["bars"], "expected_exact": expected_delay_payload["exact"], "actual_exact": actual_delay_payload["exact"], "status": "PASS" if timing_status else "FAIL"}
    expected_holding_payload = _duration_payload(holding_expected)
    actual_holding_payload = _duration_payload(holding_actual)
    holding_payload = {"expected": expected_holding_payload["bars"], "actual": actual_holding_payload["bars"], "expected_exact": expected_holding_payload["exact"], "actual_exact": actual_holding_payload["exact"], "status": "PASS" if holding_status else "FAIL"}
    return {
        "status": "PASS" if not identity_mismatches and not source_duplicates and not generated_duplicates and not mismatches and len(source) == len(generated) and timing_status and holding_status else "FAIL",
        "identity": {"expected": {key: str(value) for key, value in expected_identity.items()}, "source": source_identity, "generated": generated_identity, "mismatches": identity_mismatches, "status": "PASS" if not identity_mismatches else "FAIL"},
        "duplicate_keys": {"source": source_duplicates, "generated": generated_duplicates, "status": "PASS" if not source_duplicates and not generated_duplicates else "FAIL"},
        "expected_count": int(len(source)),
        "actual_count": int(len(generated)),
        "mismatch_count": int(len(mismatches)),
        "mismatches": mismatches[:100],
        "entry_delay_bars": delay_payload,
        "holding_bars": holding_payload,
        "expected_signal_times_sha256": hashlib.sha256("\n".join(f"{k[0]}|{k[1]}" for k in sorted(expected)).encode()).hexdigest(),
        "actual_signal_times_sha256": hashlib.sha256("\n".join(f"{k[0]}|{k[1]}" for k in sorted(actual)).encode()).hexdigest(),
    }


def _source_metrics(source: pd.DataFrame) -> dict[str, dict[str, Any]]:
    signal_column = "signal_time" if "signal_time" in source else "signal_available_at"
    if signal_column not in source and len(source):
        raise ValueError("comparison source lacks signal availability timestamp")
    signal = (
        pd.to_datetime(source[signal_column], errors="coerce", utc=True)
        if signal_column in source
        else pd.Series(pd.NaT, index=source.index, dtype="datetime64[ns, UTC]")
    )
    outcome = _outcome_times(source)
    holdout_start = END - timedelta(days=54)
    recent_start = holdout_start - timedelta(days=120)
    scope = signal.notna() & outcome.notna() & signal.ge(START) & signal.lt(END)
    windows = {
        "train_diagnostic": (START, SPLIT),
        "evaluation": (SPLIT, holdout_start),
        "holdout": (holdout_start, END),
        "recent_120d": (recent_start, holdout_start),
    }
    out: dict[str, dict[str, Any]] = {}
    for name, (start, end) in windows.items():
        mask = scope & signal.ge(start) & signal.lt(end) & outcome.le(end)
        cohort = source.loc[mask]
        values = pd.to_numeric(cohort["net_return_bps"], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        positive, negative = values[values > 0], values[values < 0]
        by_time = cohort.assign(_outcome=outcome.loc[mask]).groupby("_outcome", sort=True)["net_return_bps"].sum().to_numpy(dtype=float)
        curve = np.r_[0.0, np.cumsum(by_time)]
        out[name] = {
            "return_basis": "unlevered_fixed_notional_bps",
            "trade_count": int(len(values)),
            "net_bps": float(values.sum()) if len(values) else 0.0,
            "gross_winner_bps": float(positive.sum()) if len(positive) else 0.0,
            "gross_loser_bps": float(negative.sum()) if len(negative) else 0.0,
            "max_dd_bps": float(np.max(np.maximum.accumulate(curve) - curve)) if len(curve) else 0.0,
        }
    return out


def _outcome_times(frame: pd.DataFrame) -> pd.Series:
    """Return the registered outcome-availability timestamp for each event."""

    for column in ("outcome_available_at", "actual_exit_time", "exit_time"):
        if column in frame:
            return pd.to_datetime(frame[column], errors="coerce", utc=True)
    if not len(frame):
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    raise ValueError("comparison source lacks outcome availability timestamp")


def _validate_registration(path: Path, candidate_id: str) -> dict[str, Any]:
    registration = research_governance.registration(ROOT, path)
    plan = registration["plan"]
    if plan["candidate_id"] != candidate_id or plan["candidate_version"] != RUNTIME_VERSION:
        raise ValueError("registration candidate identity drift")
    spec = SPECS[candidate_id]
    if plan["baseline"]["path"] != _relative(spec["comparison"]) or plan["baseline"]["sha256"] != _sha256(spec["comparison"]):
        raise ValueError("registration baseline is not the exact runtime event artifact")
    input_hashes = {str(item["path"]): str(item["sha256"]) for item in plan["inputs"]}
    required = _required_registration_dependencies(candidate_id)
    missing = sorted(required - input_hashes.keys())
    if missing:
        raise ValueError(f"registration omits independent signal dependencies: {missing}")
    for relative in sorted(required):
        declared = input_hashes[relative]
        path_obj = research_governance.resolve(ROOT, relative)
        if not path_obj.is_file() or _sha256(path_obj) != declared:
            raise ValueError(f"registered input drift: {relative}")
    return registration


def _markdown(details: dict[str, Any]) -> str:
    comparison = details["raw_reproduction"]["comparison"]
    lines = [
        f"# {details['candidate_id']} — independent raw signal validation",
        "",
        "The frozen historical-replay joblibs were evaluated directly from registered raw/context frames. The production shadow artifacts were lineage/schema checked separately. The runtime event artifact was opened only after raw masks and lifecycle events were generated.",
        "",
        f"- Raw implementation: **{details['independent_signal']['implementation']}**",
        f"- Independent signal: **{details['independent_signal']['status']}**",
        f"- Event parity: **{comparison['status']}**; mismatches `{comparison['mismatch_count']}`",
        f"- Raw events: `{comparison['actual_count']}`; canonical events: `{comparison['expected_count']}`",
        "",
        "| Window | Trades | Net bps | Max DD bps |",
        "|---|---:|---:|---:|",
    ]
    for name, value in details["metrics"].items():
        lines.append(f"| {name} | {value['trade_count']} | {value['net_bps']:.3f} | {value['max_dd_bps']:.3f} |")
    lines += ["", "This is provenance evidence, not scientific acceptance, shadow permission, or live promotion. Unresolved checks remain fail-closed.", ""]
    return "\n".join(lines)


def run(candidate_id: str, registration_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    if candidate_id not in SPECS:
        raise ValueError(f"unknown candidate: {candidate_id}")
    registration = _validate_registration(Path(registration_path), candidate_id)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    generated, evidence, frames = generate_raw_events(candidate_id)
    source = load_comparison_source(candidate_id)
    comparison = compare_events(source, generated, expected_identity={
        "candidate_id": candidate_id,
        "candidate_version": RUNTIME_VERSION,
        "regime": SPECS[candidate_id]["regime"],
        "timeframe": "1h",
        "side": "SHORT",
        "scenario_id": SCENARIO_ID,
        "engine": ENGINE,
    })
    mask_comparison = evidence.get("signal_mask_comparison") if isinstance(evidence.get("signal_mask_comparison"), dict) else {}
    independent_status = "PASS" if comparison["status"] == "PASS" and mask_comparison.get("status") == "PASS" else "FAIL"

    generated_path = generated.to_parquet(directory / "raw_generated_events.parquet", index=False) or directory / "raw_generated_events.parquet"
    source_path = source.to_parquet(directory / "canonical_s1_ledger.parquet", index=False) or directory / "canonical_s1_ledger.parquet"
    comparison_artifact = {
        **comparison,
        "check_id": "independent_signal",
        "method": "separate_signal_implementation",
        "candidate_id": candidate_id,
        "candidate_version": RUNTIME_VERSION,
        "registration_hash": registration["registration_hash"],
        "source_artifact": _ref(Path(SPECS[candidate_id]["comparison"])),
        "generated_artifact": _ref(generated_path),
    }
    comparison_path = _write_json(directory / "comparison.json", comparison_artifact)
    environment_path = _write_json(directory / "environment.json", {
        "schema_version": "short_69k_independent_signal_environment_v1",
        "check_id": "independent_signal", "method": "separate_signal_implementation", "status": independent_status,
        "candidate_id": candidate_id, "candidate_version": RUNTIME_VERSION,
        "experiment_id": registration["plan"]["experiment_id"], "registration_hash": registration["registration_hash"],
        "started_at": started, "python": sys.version, "platform": platform.platform(), "pandas": pd.__version__,
        "implementation": f"analysis.strategy_factory.{Path(__file__).stem}.direct_joblib_predict_and_regime_gate",
        "signal_implementation": f"analysis.strategy_factory.{Path(__file__).stem}.direct_joblib_predict_and_regime_gate",
        "implementation_source": _ref(Path(__file__)),
        "source_read_guard": "PASS", "generated_event_count": int(len(generated)),
        "comparison_read_order": "raw_generation_completed_before_canonical_parquet_open",
        "pinned_inputs": registration["plan"]["inputs"], "bundle": evidence["model_metadata"],
    })
    evidence_path = _write_json(directory / "independent_signal_evidence.json", {
        "check_id": "independent_signal", "method": "separate_signal_implementation", "status": independent_status,
        "candidate_id": candidate_id, "candidate_version": RUNTIME_VERSION,
        "registration_hash": registration["registration_hash"],
        "implementation": f"analysis.strategy_factory.{Path(__file__).stem}.direct_joblib_predict_and_regime_gate",
        "implementation_artifact": _ref(environment_path), "comparison_artifact": _ref(comparison_path),
        "inputs": "raw OHLCV + aggtrade/context-derived closed-bar features; canonical ledger read after generation",
        "source_read_guard": "PASS", "generated_event_count": int(len(generated)),
        "parity_comparison": comparison["status"], "event_parity": comparison,
        "signal_mask_comparison": mask_comparison, "per_symbol": evidence,
    })
    details = {
        "schema_version": VERSION, "report": "SHORT_69K_INDEPENDENT_SIGNAL_VALIDATION", "research_only": True,
        "candidate_id": candidate_id, "candidate_version": RUNTIME_VERSION,
        "registration": _ref(Path(registration_path)), "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
        "raw_reproduction": {"status": independent_status, "comparison": comparison, "signal_mask_comparison": mask_comparison},
        "independent_signal": {"status": independent_status, "implementation": f"analysis.strategy_factory.{Path(__file__).stem}.direct_joblib_predict_and_regime_gate", "reason": "direct historical-replay joblib inference from raw/context frames before comparison read; production bundle lineage checked separately"},
        "metrics": _source_metrics(source), "signal_evidence": evidence,
        "artifacts": {"generated_events": _ref(generated_path), "ledger": _ref(source_path), "comparison": _ref(comparison_path), "independent_signal_evidence": _ref(evidence_path), "environment": _ref(environment_path)},
    }
    report_path = _write_json(directory / "report.json", details)
    human_path = directory / "README.md"
    human_path.write_text(_markdown(details), encoding="utf-8")

    checks = {name: {"status": "NOT_VALIDATED", "reason": "This bounded run does not establish the scientific gate."} for name in research_governance.CHECKS}
    if independent_status == "PASS":
        checks["independent_signal"] = {"status": "PASS", "evidence": _ref(evidence_path)}
    else:
        checks["independent_signal"] = {"status": "FAIL", "reason": "Direct raw joblib/regime event parity failed; exact signal identity remains unresolved."}
    contract = {
        "schema_version": "research_report_v1", "experiment_id": registration["plan"]["experiment_id"],
        "candidate_id": candidate_id, "candidate_version": RUNTIME_VERSION, "registration": _ref(Path(registration_path)),
        "started_at": started, "finished_at": details["finished_at"], "training_pnl_included_in_headline": False,
        "ledger_dimensions": {"scenario_id": SCENARIO_ID, "engine": ENGINE}, "selected_trial_id": "short_independent_signal_trial_1",
        "trials": [{"trial_id": "short_independent_signal_trial_1", "status": "PASS" if independent_status == "PASS" else "FAIL", "artifact": _ref(report_path)}],
        "artifacts": {"ledger": _ref(source_path), "baseline_comparison": _ref(comparison_path), "environment": _ref(environment_path), "human_report": _ref(human_path)},
        "metrics": details["metrics"], "checks": checks,
        "conclusion": "Direct raw-data inference and canonical event parity are proven for this bounded run; scientific validation remains incomplete and live eligibility remains blocked." if independent_status == "PASS" else "Direct raw-data inference did not reproduce the canonical event stream; exact identity remains unresolved. No shadow or live permission is granted.",
    }
    contract_path = _write_json(directory / "research_report.json", contract)
    validation = research_governance.validate_report(contract, ROOT)
    _write_json(directory / "report_contract.json", validation)
    return {"report": details, "contract": contract, "validation": validation, "paths": {"report": report_path, "contract": contract_path, "human": human_path}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("sideways", "transition", "all"), required=True)
    parser.add_argument("--registration", required=True, help="canonical registration.json for this candidate")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    ids = [candidate for candidate, spec in SPECS.items() if args.candidate == "all" or spec["label"] == args.candidate]
    results = []
    for candidate_id in ids:
        target = Path(args.output_dir) / SPECS[candidate_id]["label"] if len(ids) > 1 else Path(args.output_dir)
        results.append(run(candidate_id, args.registration if len(ids) == 1 else str(Path(args.registration) / SPECS[candidate_id]["label"]), target))
    print(json.dumps({item["report"]["candidate_id"]: {"independent_signal": item["report"]["independent_signal"]["status"], "contract": item["validation"]["status"], "research_status": item["validation"]["research_status"]} for item in results}, ensure_ascii=False))
    return 0 if all(item["report"]["independent_signal"]["status"] == "PASS" for item in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
