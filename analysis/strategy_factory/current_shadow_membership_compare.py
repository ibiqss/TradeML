"""Compare a current frozen replay with the shadow worker's setup/entry events.

This is a read-only membership audit.  It deliberately compares the frozen
``candidate_id + symbol + signal_time`` identity before comparing fills.  A
paper quote fill is a separate observation from a bar replay and is never
treated as evidence of an exchange execution.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any
import zlib

import pandas as pd

from analysis.strategy_factory import research_governance as governance
from analysis.strategy_factory.regime_mechanism_search import _load_frames
import analysis.strategy_factory.three_reference_strategy_backtrader as replay
from live_trading.core.frozen_model import load_frozen_model, predict_frozen
from live_trading.strategies.three_reference import long_setup, short_features


ROOT = Path(__file__).resolve().parents[2]
SYMBOLS = ("BTC", "ETH", "SOL")
SYMBOL_KEYS = tuple(f"{name}USDT" for name in SYMBOLS)
CANDIDATES = replay.IDS


def _relpath(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def _iso(value: Any) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC").isoformat()


def _symbol(value: Any) -> str:
    value = str(value or "").upper().replace("/", "").replace(":USDT", "")
    if value in SYMBOLS:
        return value + "USDT"
    return value


def _key(candidate: Any, symbol: Any, signal_time: Any) -> tuple[str, str, str]:
    return str(candidate), _symbol(symbol), _iso(signal_time)


def _payload(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    # The durable event writer may wrap a direct event in {pending, open,
    # event}.  The event object is the only authoritative payload.
    if isinstance(value, dict) and isinstance(value.get("event"), dict):
        return value["event"]
    return value if isinstance(value, dict) else {}


def _read_runtime(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    """Read setup and paper-entry identities without writing to SQLite."""

    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    db.execute("PRAGMA query_only=ON")
    setup: set[tuple[str, str, str]] = set()
    setup_rows: list[dict[str, Any]] = []
    duplicate_ids: Counter[str] = Counter()
    entry: set[tuple[str, str, str]] = set()
    entry_rows: list[dict[str, Any]] = []
    event_counts: Counter[str] = Counter()
    try:
        rows = db.execute(
            "SELECT event_id,event_type,event_time,symbol,payload_json "
            "FROM runtime_events ORDER BY monotonic_sequence,event_time,event_id"
        ).fetchall()
        for event_id, event_type, event_time, symbol, raw in rows:
            event_counts[event_type] += 1
            payload = _payload(raw)
            candidate = payload.get("candidate_id")
            if candidate not in CANDIDATES:
                continue
            signal_value = payload.get("signal_time")
            if not signal_value:
                continue
            try:
                signal_stamp = pd.Timestamp(signal_value)
                if signal_stamp.tzinfo is None:
                    signal_stamp = signal_stamp.tz_localize("UTC")
                signal_stamp = signal_stamp.tz_convert("UTC")
            except (TypeError, ValueError):
                continue
            if not (start <= signal_stamp < end):
                continue
            item = _key(candidate, payload.get("symbol") or symbol, signal_stamp)
            if event_type == "reference_setup_decision":
                # Only a live, non-recovery accepted setup is a membership
                # decision.  Recovered hypothetical rows must not be counted
                # as a real-time signal.
                if payload.get("reason") != "frozen_reference_setup" or not payload.get("signal"):
                    continue
                if item in setup:
                    duplicate_ids[item[0] + ":" + item[1] + ":" + item[2]] += 1
                setup.add(item)
                setup_rows.append({
                    "event_id": event_id,
                    "event_time": event_time,
                    "candidate_id": item[0],
                    "symbol": item[1],
                    "signal_time": item[2],
                    "decision_available_at": payload.get("decision_available_at"),
                    "recovery_mode": payload.get("recovery_mode"),
                })
            elif event_type == "research_paper_entry":
                entry.add(item)
                entry_rows.append({
                    "event_id": event_id,
                    "event_time": event_time,
                    "candidate_id": item[0],
                    "symbol": item[1],
                    "signal_time": item[2],
                    "entry_time": payload.get("entry_time"),
                    "entry_price": payload.get("entry_price"),
                    "fill_quality": payload.get("fill_quality"),
                })
    finally:
        db.close()
    return {
        "setup": setup,
        "setup_rows": setup_rows,
        "entries": entry,
        "entry_rows": entry_rows,
        "event_counts": dict(event_counts),
        "duplicate_setup_keys": dict(duplicate_ids),
    }


def _replay_masks(
    *,
    data_dir: Path,
    micro_dir: Path,
    context_dir: Path,
    model_root: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    """Run the exact frozen signal adapters on the updated data window."""

    # The existing adapter functions use these module globals for their
    # closed-bar slice.  They are set only in this isolated read-only process.
    replay.END = end
    replay.SIGNAL_START = start
    raw = _load_frames(
        SYMBOLS, data_dir, micro_dir, context_dir, allow_derived_oi=True
    )
    recipes = replay.source_recipe()
    from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix
    long_recipe = dict(
        choices=governance.read(replay.LONG_SOURCE)["results"][0]["mechanism_research"]["choices"],
        gates=governance.read(replay.LONG_GATES)["results"][0]["gates"],
        extensions=_extension_mix("SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_h96"),
    )
    masks: dict[tuple[str, str, str], dict[str, Any]] = {}

    long_frames = replay.prepare_long(raw)
    for symbol, frame in long_frames.items():
        for stamp in frame.index[frame["setup"].astype(bool)]:
            item = _key(replay.IDS[0], symbol, stamp)
            masks[item] = {
                "candidate_id": replay.IDS[0],
                "symbol": item[1],
                "signal_time": item[2],
                "side": "LONG",
                "source": "frozen_long_setup",
            }

    for candidate in replay.IDS[1:]:
        frames, audit = replay.prepare_short_frozen(
            raw, recipes[candidate], candidate, model_root
        )
        for symbol, frame in frames.items():
            for stamp in frame.index[frame["setup"].astype(bool)]:
                item = _key(candidate, symbol, stamp)
                masks[item] = {
                    "candidate_id": candidate,
                    "symbol": item[1],
                    "signal_time": item[2],
                    "side": "SHORT",
                    "source": "frozen_production_model",
                }
    inventory: dict[str, Any] = {
        "data": [],
        "model": [],
    }
    for symbol in SYMBOLS:
        for path in (
            data_dir / f"{symbol}USDT_1h.parquet",
            micro_dir / f"{symbol}USDT_aggtrades_1h.parquet",
            context_dir / f"{symbol}USDT_open_interest_1h.parquet",
            context_dir / f"{symbol}USDT_metrics_5m.parquet",
            context_dir / f"{symbol}USDT_funding.parquet",
        ):
            if path.exists():
                inventory["data"].append({"path": _relpath(path), "sha256": governance.file_hash(path)})
        for candidate in replay.IDS[1:]:
            model_dir = model_root / candidate.lower()
            for suffix in ("production.json", "production.joblib"):
                path = model_dir / f"{symbol}_{suffix}"
                if path.exists():
                    inventory["model"].append({"path": _relpath(path), "sha256": governance.file_hash(path)})
    return masks, inventory


def _snapshot_replay_masks(
    *, runtime_db: Path, model_root: Path, start: pd.Timestamp, end: pd.Timestamp
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    """Re-run the frozen adapters on the exact feature snapshots captured live.

    This second view is intentionally separate from the local-data replay.  It
    answers whether the worker's decision path itself is deterministic even
    when the local retrospective OI/context archive has a different lineage.
    """

    recipes = replay.source_recipe()
    from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix
    long_recipe = dict(
        choices=governance.read(replay.LONG_SOURCE)["results"][0]["mechanism_research"]["choices"],
        gates=governance.read(replay.LONG_GATES)["results"][0]["gates"],
        extensions=_extension_mix("SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_h96"),
    )
    models: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}
    for candidate in replay.IDS[1:]:
        model_dir = model_root / candidate.lower()
        for symbol in SYMBOLS:
            metadata_path = model_dir / f"{symbol}_production.json"
            model_path = model_dir / f"{symbol}_production.joblib"
            metadata = governance.read(metadata_path)
            model, verified = load_frozen_model(
                model_dir,
                {"path": metadata_path.name, "sha256": governance.file_hash(metadata_path)},
                candidate_id=candidate,
                candidate_version=metadata["candidate_version"],
                symbol=symbol,
                feature_schema_hash=metadata["feature_schema_hash"],
                decision_at=end.isoformat(),
            )
            models[(candidate, symbol)] = (model, verified)

    masks: dict[tuple[str, str, str], dict[str, Any]] = {}
    recovery_skipped = 0
    db = sqlite3.connect(runtime_db.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    db.execute("PRAGMA query_only=ON")
    try:
        rows = db.execute(
            "SELECT symbol,candle_time,payload_json FROM candle_input_snapshots "
            "WHERE candle_time>=? AND candle_time<? ORDER BY candle_time,symbol",
            (start.isoformat(), end.isoformat()),
        ).fetchall()
        for symbol_key, candle_time, raw in rows:
            symbol = _symbol(symbol_key)
            short_symbol = symbol.removesuffix("USDT")
            envelope = _payload(raw)
            encoded = envelope.get("data")
            if not encoded:
                continue
            decoded = json.loads(zlib.decompress(base64.b64decode(encoded)))
            frame = pd.DataFrame(
                decoded["data"],
                columns=decoded["columns"],
                index=pd.to_datetime(decoded["index"], utc=True),
            )
            if frame.empty or frame.index[-1] != pd.Timestamp(candle_time):
                continue
            # Retrospective bootstrap rows are useful evidence of what the
            # adapter would have signalled, but they are explicitly not live
            # decisions.  Keep them out of the live membership denominator.
            if frame.iloc[-1].get("recovery_mode") not in (None, "", "nan"):
                recovery_skipped += 1
                continue
            stamp = _iso(candle_time)
            long_signal = bool(long_setup(frame, short_symbol, long_recipe).iloc[-1])
            if long_signal:
                item = _key(replay.IDS[0], symbol, stamp)
                masks[item] = {"candidate_id": replay.IDS[0], "symbol": symbol, "signal_time": stamp, "side": "LONG", "source": "server_feature_snapshot"}
            for candidate in replay.IDS[1:]:
                model, verified = models[(candidate, short_symbol)]
                accepted = bool(predict_frozen(model, verified, short_features(frame).iloc[-1:])[1][0])
                accepted = accepted and str(frame["regime_id"].iloc[-1]) == recipes[candidate]["regime"]
                if accepted:
                    item = _key(candidate, symbol, stamp)
                    masks[item] = {"candidate_id": candidate, "symbol": symbol, "signal_time": stamp, "side": "SHORT", "source": "server_feature_snapshot"}
    finally:
        db.close()
    return masks, {
        "runtime_snapshot_db": {"path": _relpath(runtime_db), "sha256": governance.file_hash(runtime_db)},
        "snapshot_rows": len(rows),
        "recovery_snapshot_rows_excluded": recovery_skipped,
    }


def _group(items: set[tuple[str, str, str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for candidate, symbol, stamp in sorted(items):
        out[f"{candidate}|{symbol}"].append(stamp)
    return dict(out)


def _comparison(
    replay_masks: dict[tuple[str, str, str], dict[str, Any]],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    expected = set(replay_masks)
    live = set(runtime["setup"])
    by_candidate: dict[str, Any] = {}
    for candidate in CANDIDATES:
        expected_c = {key for key in expected if key[0] == candidate}
        live_c = {key for key in live if key[0] == candidate}
        entry_c = {key for key in runtime["entries"] if key[0] == candidate}
        by_candidate[candidate] = {
            "status": "PASS" if expected_c == live_c else "MISMATCH",
            "backtest_setup_count": len(expected_c),
            "live_setup_count": len(live_c),
            "setup_overlap_count": len(expected_c & live_c),
            "setup_missing_from_live": _group(expected_c - live_c),
            "setup_extra_in_live": _group(live_c - expected_c),
            "backtest_setup_entered_by_shadow_count": len(expected_c & entry_c),
            "live_entry_count": len(entry_c),
            "backtest_setup_not_entered_count": len(expected_c - entry_c),
            "live_entry_not_in_backtest_setup": _group(entry_c - expected_c),
            "live_entry_keys": _group(entry_c),
        }
    return {
        "overall_setup_status": "PASS" if expected == live else "MISMATCH",
        "backtest_setup_count": len(expected),
        "live_setup_count": len(live),
        "setup_overlap_count": len(expected & live),
        "backtest_setup_not_live_count": len(expected - live),
        "live_setup_not_backtest_count": len(live - expected),
        "candidate": by_candidate,
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Current frozen backtest ↔ shadow membership audit",
        "",
        f"- Scope: `{report['scope']['start']}` → `{report['scope']['end']}` (end exclusive)",
        f"- Setup membership: **{report['comparison']['overall_setup_status']}**",
        f"- Exact server feature-snapshot replay: **{report['snapshot_comparison']['overall_setup_status']}**",
        "- Scientific/economic status: `NOT_VALIDATED` / `RESEARCH_MORE`.",
        "- This is the same frozen feature/model implementation on both sides; it is not independent signal validation.",
        "- Paper quote entries are listed separately from setup membership; an entry is not an exchange order.",
        "",
        "## Candidate results",
        "",
        "| Candidate | Replay setups | Shadow setups | Overlap | Shadow entries | Replay setups entered | Missing from shadow | Extra in shadow |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate, value in report["comparison"]["candidate"].items():
        lines.append(
            f"| `{candidate}` | {value['backtest_setup_count']} | {value['live_setup_count']} | "
            f"{value['setup_overlap_count']} | {value['live_entry_count']} | "
            f"{value['backtest_setup_entered_by_shadow_count']} | "
            f"{sum(map(len, value['setup_missing_from_live'].values()))} | "
            f"{sum(map(len, value['setup_extra_in_live'].values()))} |"
        )
    lines += [
        "",
        "## Exact server-snapshot replay",
        "",
        "The worker's compressed `candle_input_snapshots` were replayed with the same frozen adapters. This isolates model/adapter determinism from retrospective local OI/context lineage.",
        "",
        "| Candidate | Snapshot replay setups | Shadow setups | Overlap | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for candidate, value in report["snapshot_comparison"]["candidate"].items():
        lines.append(
            f"| `{candidate}` | {value['backtest_setup_count']} | {value['live_setup_count']} | "
            f"{value['setup_overlap_count']} | `{value['status']}` |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "`setup_missing_from_live` means the updated replay accepted a frozen setup that the exported worker snapshot did not record. `setup_extra_in_live` is the converse. These are the actionable parity differences; they must not be hidden by lifecycle admission or fill semantics.",
        "",
        "`backtest_setup_not_entered_count` is not automatically a bug: one-position, pause, recovery, readiness, or quote admission can prevent a setup from becoming a paper entry. The report keeps that lifecycle result separate.",
        "",
        "Source gaps and hashes are recorded in `evidence.json`; no server state was modified.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-db", default="analysis/input/server_runtime_20260919.sqlite3")
    parser.add_argument("--market-db", default="analysis/input/server_market_20260919.sqlite3")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="analysis/input/current_flow_replay_20260919")
    parser.add_argument("--context-dir", default="data/futures_context")
    parser.add_argument("--model-root", default="analysis/reports/three_reference_runtime_prepare_20260908_v1")
    parser.add_argument("--start", default="2026-09-08T17:00:00Z")
    parser.add_argument("--end", default="2026-09-19T12:00:00Z")
    parser.add_argument("--output-dir", default="analysis/reports/current_shadow_membership_compare_20260919_v1")
    args = parser.parse_args()
    start = pd.Timestamp(args.start).tz_convert("UTC")
    end = pd.Timestamp(args.end).tz_convert("UTC")
    if start >= end:
        raise ValueError("start must precede end")
    paths = {name: (ROOT / value).resolve() for name, value in {
        "runtime": args.runtime_db, "market": args.market_db, "data": args.data_dir,
        "micro": args.micro_dir, "context": args.context_dir, "models": args.model_root,
    }.items()}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"{name}: {path}")
    runtime = _read_runtime(paths["runtime"], start, end)
    masks, inventory = _replay_masks(
        data_dir=paths["data"], micro_dir=paths["micro"], context_dir=paths["context"],
        model_root=paths["models"], start=start, end=end,
    )
    comparison = _comparison(masks, runtime)
    snapshot_masks, snapshot_inventory = _snapshot_replay_masks(
        runtime_db=paths["runtime"], model_root=paths["models"], start=start, end=end
    )
    snapshot_comparison = _comparison(snapshot_masks, runtime)
    output = (ROOT / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    hashes = {
        "runtime_db": {"path": _relpath(paths["runtime"]), "sha256": governance.file_hash(paths["runtime"])},
        "market_db": {"path": _relpath(paths["market"]), "sha256": governance.file_hash(paths["market"])},
        "inventory": inventory,
    }
    manifest_path = paths["micro"] / "manifest.json"
    if manifest_path.exists():
        hashes["flow_manifest"] = {"path": _relpath(manifest_path), "sha256": governance.file_hash(manifest_path)}
    report = {
        "schema_version": "current_shadow_membership_compare_v1",
        "run_id": output.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": {"start": _iso(start), "end": _iso(end), "symbols": list(SYMBOL_KEYS), "timeframe": "1h"},
        "candidate_version": "three_reference_runtime_prepare_v1",
        "method": {
            "lineage": "parent candidate/version -> frozen feature replay -> reference_setup_decision -> paper entry",
            "identity": ["candidate_id", "symbol", "signal_time"],
            "recovery_rows_excluded": True,
            "authoritative_membership_comparison": "snapshot_comparison",
            "local_retrospective_replay_is_comparable": False,
            "independent_signal_validation": "NOT_VALIDATED",
            "live_execution_enabled": False,
        },
        "comparison": comparison,
        "snapshot_comparison": snapshot_comparison,
        "runtime_event_counts": runtime["event_counts"],
        "duplicate_setup_keys": runtime["duplicate_setup_keys"],
        "inputs": {**hashes, "snapshot_replay": snapshot_inventory},
        "status": {
            "contract_status": "PASS" if snapshot_comparison["overall_setup_status"] == "PASS" else "MISMATCH",
            "contract_basis": "exact_server_feature_snapshot_replay",
            "local_data_replay_status": comparison["overall_setup_status"],
            "scientific_status": "NOT_VALIDATED",
            "economic_status": "RESEARCH_MORE",
            "observation_eligibility": "UNCHANGED",
            "installation_status": "UNCHANGED",
        },
    }
    (output / "evidence.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    _write_markdown(output / "report.md", report)
    manifest = {
        "schema_version": "current_shadow_membership_compare_manifest_v1",
        "files": [
            {"path": _relpath(output / "evidence.json"), "sha256": governance.file_hash(output / "evidence.json")},
            {"path": _relpath(output / "report.md"), "sha256": governance.file_hash(output / "report.md")},
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": _relpath(output), "status": report["status"], "comparison": comparison}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
