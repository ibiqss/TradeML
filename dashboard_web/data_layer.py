"""Read-only research/runtime index for the dashboard.

The files under ``analysis/reports`` and ``logs/runtime`` remain the source of
truth.  This module builds a disposable SQLite read model so dashboard queries
stay fast as JSONL and report files grow.  Rebuilding is deterministic and
idempotent; no trading or research process is started from here.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "dashboard_read_model_v1"
REPORT_ROOT_NAME = "analysis/reports"
RUNTIME_ROOT_NAME = "logs/runtime"

_INDEX_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _json_load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _sha256(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _relative(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _report_files(root: Path) -> list[Path]:
    roots = [root / REPORT_ROOT_NAME, root / "analysis" / "runs"]
    files: list[Path] = []
    for report_root in roots:
        if not report_root.exists():
            continue
        files.extend(
            path
            for path in report_root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".json", ".md", ".parquet", ".csv"}
        )
    return sorted(set(files))


def _runtime_files(root: Path) -> list[Path]:
    runtime_root = root / RUNTIME_ROOT_NAME
    if not runtime_root.exists():
        return []
    files: list[Path] = []
    for path in runtime_root.rglob("*"):
        if not path.is_file():
            continue
        if path.name in {
            "decision_ledger.jsonl",
            "metrics.json",
            "position_state.json",
            "research_paper_state.json",
            "bot_state.json",
            "slippage_stats.json",
            "heartbeat.json",
            "runtime.sqlite3",
            "pause_marker.json",
        }:
            files.append(path)
    return sorted(files)


def _source_files(root: Path) -> list[Path]:
    return _report_files(root) + _runtime_files(root) + [
        root / "config" / "live_approval.json",
        root / "config" / "pipeline_freeze.json",
    ]


def _source_signature(root: Path) -> list[tuple[str, int, int, str | None]]:
    rows: list[tuple[str, int, int, str | None]] = []
    for path in _source_files(root):
        try:
            stat = path.stat()
        except OSError:
            continue
        # mtime/size is sufficient for immutable reports.  Mutable ledgers,
        # parquet/csv trade artifacts and runtime state additionally carry a
        # digest so an in-place rewrite cannot leave a stale parity/read model.
        mutable = path.suffix.lower() in {".parquet", ".csv"} or path.name.endswith(".jsonl") or path.name in {
            "shadow_paper_candidate_registry.json",
            "pipeline_freeze.json",
            "research_paper_state.json",
            "position_state.json",
            "metrics.json",
        }
        digest = _sha256(path) if mutable else ""
        rows.append((_relative(root, path), stat.st_size, stat.st_mtime_ns, digest or ""))
    return rows


def _declared_evidence_paths(candidate: dict[str, Any]) -> set[str]:
    """Normalize registry evidence declarations without filename inference."""

    declared: set[str] = set()
    bundle = candidate.get("evidence_bundle")
    values: list[Any] = []
    if isinstance(bundle, dict):
        for key in ("path", "manifest", "paths", "reports", "files"):
            value = bundle.get(key)
            values.extend(value if isinstance(value, list) else [value] if value else [])
    elif bundle:
        values.append(bundle)
    values.extend(candidate.get("evidence_files") or [])
    values.extend(candidate.get("evidence_reports") or [])
    for key in ("shadow_bundle", "bundle_path"):
        value = candidate.get(key)
        if value:
            values.append(value)
    for value in values:
        if isinstance(value, dict):
            value = value.get("path") or value.get("source_path")
        if value:
            declared.add(str(value).replace("\\", "/"))
    return declared


def _walk_dicts(value: Any, path: tuple[str, ...] = ()) -> Iterable[tuple[tuple[str, ...], dict[str, Any]]]:
    if isinstance(value, dict):
        yield path, value
        for key, child in value.items():
            yield from _walk_dicts(child, path + (str(key),))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_dicts(child, path + (str(index),))


def _walk_lists(value: Any, path: tuple[str, ...] = ()) -> Iterable[tuple[tuple[str, ...], list[Any]]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _walk_lists(child, path + (str(key),))
    elif isinstance(value, list):
        yield path, value
        for index, child in enumerate(value):
            yield from _walk_lists(child, path + (str(index),))


def _ledger_visual_trades(root: Path, paths: Iterable[str], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Read only registry-declared ledgers; never infer a ledger by filename."""

    try:
        import pandas as pd
    except ImportError:
        return []
    candidate_id = str(candidate.get("candidate_id") or "")
    candidate_version = str(candidate.get("candidate_version") or "")
    component = str(candidate.get("component") or candidate.get("paper_component") or "")
    result: list[dict[str, Any]] = []
    for relative in paths:
        path = (root / str(relative)).resolve()
        if path.suffix.lower() not in {".parquet", ".csv"} or not path.exists():
            continue
        try:
            frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
        except Exception:
            continue
        if frame.empty:
            continue
        for column, expected in (("candidate_id", candidate_id), ("candidate_version", candidate_version), ("component", component), ("paper_component", component)):
            if expected and column in frame.columns:
                frame = frame[frame[column].astype(str) == expected]
                if frame.empty:
                    break
        for _, row in frame.iterrows():
            item = row.to_dict()
            pnl = item.get("pnl_pct")
            if pnl is None:
                pnl = float(item.get("net_return_bps", item.get("pnl_bps", 0.0)) or 0.0) / 100.0
            result.append({
                "time": item.get("entry_time") or item.get("signal_time") or item.get("exit_time"),
                "return_pct": round(float(pnl or 0.0), 6),
                "symbol": item.get("symbol"),
                "side": item.get("side"),
                "exit_reason": item.get("exit_reason"),
                "mfe_pct": item.get("mfe_pct"),
                "mae_pct": item.get("mae_pct"),
                "scenario": item.get("scenario") or item.get("scenario_id"),
                "engine": item.get("engine"),
                "run_id": item.get("run_id"),
                "execution_profile_id": item.get("execution_profile_id"),
                "source": str(relative),
                "unit": "%",
            })
    return result


def _candidate_visuals(payloads: Iterable[Any], candidate: dict[str, Any], ledger_trades: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    component = str(candidate.get("component") or candidate.get("paper_component") or "")
    candidate_id = str(candidate.get("candidate_id") or "")
    trades: list[dict[str, Any]] = []
    engines: list[dict[str, Any]] = []
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        top_candidate = str(payload.get("candidate_id") or "")
        top_matches = top_candidate == candidate_id if top_candidate else False
        # Walk dictionaries instead of only lists: evidence bundles commonly
        # store engine results under ``vectorbt_base``/``backtrader_base`` and
        # trade ledgers under nested ``paper_lifecycle.trades`` arrays.
        for path, row in _walk_dicts(payload):
            row_component = str(row.get("component") or row.get("paper_component") or "")
            is_trade = any(row.get(key) is not None for key in ("pnl_pct", "net_return_bps", "pnl_bps")) and any(
                row.get(key) for key in ("entry_time", "signal_time", "exit_time")
            )
            if is_trade:
                if row_component and component and not row_component.startswith(component):
                    continue
                if not top_matches and not row_component:
                    continue
                pnl = row.get("pnl_pct")
                if pnl is None and row.get("net_return_bps") is not None:
                    pnl = float(row.get("net_return_bps") or 0.0) / 100.0
                if pnl is None and row.get("pnl_bps") is not None:
                    pnl = float(row.get("pnl_bps") or 0.0) / 100.0
                trades.append({
                    "time": row.get("entry_time") or row.get("signal_time") or row.get("exit_time"),
                    "return_pct": round(float(pnl), 6),
                    "symbol": row.get("symbol"),
                    "side": row.get("side"),
                    "exit_reason": row.get("exit_reason"),
                    "mfe_pct": row.get("mfe_pct"),
                    "mae_pct": row.get("mae_pct"),
                    "unit": "%",
                })
            path_text = ".".join(path).lower()
            if any(token in path_text for token in ("vectorbt", "backtrader")) and any(
                key in row for key in ("total_pnl_bps", "profit_factor", "max_drawdown_bps", "total_pnl_pct")
            ):
                engines.append({
                    "engine": ".".join(path),
                    "metrics": {key: row.get(key) for key in ("status", "total_pnl_bps", "total_pnl_pct", "profit_factor", "max_drawdown_bps", "trades") if key in row},
                })
    explicit_ledger = list(ledger_trades)
    if explicit_ledger:
        # The declared immutable ledger is the performance source of truth;
        # nested report summaries are retained for evidence, not double-counted.
        trades = explicit_ledger
    unique_trades: dict[tuple[Any, Any, Any, Any, Any, Any], dict[str, Any]] = {}
    for trade in sorted(trades, key=lambda item: str(item.get("time") or "")):
        unique_trades.setdefault((trade.get("time"), trade.get("symbol"), trade.get("side"), trade.get("scenario"), trade.get("engine"), trade.get("run_id")), trade)
    ordered = list(unique_trades.values())[-500:]
    equity: list[dict[str, Any]] = []
    capital = 100.0
    peak = capital
    drawdown: list[dict[str, Any]] = []
    for trade in ordered:
        capital *= 1.0 + float(trade.get("return_pct") or 0.0) / 100.0
        peak = max(peak, capital)
        equity.append({"time": trade.get("time"), "value": round(capital, 6)})
        drawdown.append({"time": trade.get("time"), "value": round((capital - peak) / peak * 100.0, 6)})
    periods: dict[str, float] = {}
    for trade in ordered:
        stamp = str(trade.get("time") or "")[:7] or "unknown"
        periods[stamp] = periods.get(stamp, 0.0) + float(trade.get("return_pct") or 0.0)
    return {
        "trade_count": len(ordered),
        "equity": equity,
        "drawdown": drawdown,
        "returns": [trade.get("return_pct") for trade in ordered],
        "trades": ordered,
        "periods": [{"period": key, "return_pct": round(value, 6)} for key, value in sorted(periods.items())],
        "engine_comparison": engines[:40],
    }


METRIC_KEYS = {
    "trades",
    "closed_trades",
    "filled_trades",
    "total_pnl_pct",
    "total_pnl_bps",
    "capital_return_pct",
    "profit_factor",
    "win_rate",
    "max_drawdown",
    "max_drawdown_pct",
    "max_drawdown_bps",
    "avg_pnl_bps",
    "pnl_pct",
    "stress_pnl_pct",
    "holdout_pnl_pct",
    "recent_120d_pnl_pct",
}


def _metric_rows(payload: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path, value in _walk_dicts(payload):
        if any(part in {"trades", "sample_replay", "samples", "market_context", "research_flow"} for part in path):
            continue
        present = {key for key in value if key in METRIC_KEYS}
        if not present:
            continue
        metrics: dict[str, Any] = {}
        for key in sorted(present):
            item = value.get(key)
            if isinstance(item, (str, int, float, bool)) or item is None:
                metrics[key] = item
            elif isinstance(item, list):
                metrics[f"{key}_count"] = len(item)
            elif isinstance(item, dict):
                metrics[f"{key}_keys"] = len(item)
        if not metrics:
            continue
        scope = ".".join(path) or "root"
        path_tokens = {str(part).lower() for part in path}
        if path_tokens & {"shifted", "shifted_review", "random", "random_timing", "timing_controls"}:
            control_type = "shifted_random_control"
        elif path_tokens & {"monte_carlo", "montecarlo", "bootstrap"}:
            control_type = "monte_carlo"
        elif path_tokens & {"walk_forward", "walkforward", "wf"}:
            control_type = "walk_forward"
        else:
            control_type = "base"
        window = value.get("window") or value.get("sample") or value.get("scope_window")
        if not window:
            for token in path_tokens:
                if token in {"full", "holdout", "recent_120d", "recent120", "recent_180d", "recent180"}:
                    window = token
                    break
        scenario = value.get("scenario") or value.get("scenario_id")
        if not scenario:
            scenario = "stress" if "stress" in path_tokens else "base"
        engine = value.get("engine") or value.get("backend")
        if not engine:
            engine = next((token for token in ("vectorbt", "backtrader", "canonical") if token in path_tokens), None)
        rows.append(
            {
                "scope": scope,
                "symbol": value.get("symbol") or value.get("asset"),
                "window": window,
                "scenario": scenario,
                "engine": engine,
                "cost_model": value.get("cost_model") or value.get("execution_profile_id"),
                "control_type": control_type,
                "is_comparable_base": control_type == "base" and scenario == "base",
                "metrics": metrics,
            }
        )
    return rows


def _human_gate(name: str) -> str:
    return re.sub(r"[_-]+", " ", str(name)).strip().title()


def _gate_rows(payload: Any, source_path: str) -> list[dict[str, Any]]:
    allowed_keys = {
        "min_closed_trades",
        "min_profit_factor",
        "recent_120d_positive",
        "holdout_positive",
        "stress_positive",
        "shifted_random_control_lift",
        "backtest_ledger_audit_pass",
        "stress_backtest_ledger_audit_pass",
        "walk_forward_pass",
        "monte_carlo_pass",
        "scenario_stress_pass",
        "shadow_signal_parity",
        "monte_carlo_pass",
        "execution_controls_pass",
        "data_coverage_pass",
        "context_freshness_pass",
        "execution_profile_pass",
        "contract_pass",
        "safety_pass",
    }
    rows: list[dict[str, Any]] = []
    for path, value in _walk_dicts(payload):
        if any(part in {"trades", "sample_replay", "samples", "market_context", "research_flow"} for part in path):
            continue
        for key, item in value.items():
            if isinstance(item, bool) and str(key) in allowed_keys:
                rows.append(
                    {
                        "name": _human_gate(key),
                        "key": str(key),
                        "status": "PASS" if item else "FAIL",
                        "value": item,
                        "scope": ".".join(path) or "root",
                        "source_path": source_path,
                        "window": value.get("window") or value.get("sample") or value.get("scope_window"),
                        "scenario": value.get("scenario") or value.get("scenario_id"),
                        "engine": value.get("engine") or value.get("backend"),
                    }
                )
        failed = value.get("failed_gates")
        if isinstance(failed, list):
            for gate in failed:
                key = str(gate)
                rows.append(
                    {
                        "name": _human_gate(key),
                        "key": key,
                        "status": "FAIL",
                        "value": False,
                        "scope": ".".join(path) or "root",
                        "source_path": source_path,
                        "window": value.get("window") or value.get("sample") or value.get("scope_window"),
                        "scenario": value.get("scenario") or value.get("scenario_id"),
                        "engine": value.get("engine") or value.get("backend"),
                    }
                )
    # Stable de-duplication: the closest/top-level occurrence wins.
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        identity = (row["key"], row["source_path"])
        existing = unique.get(identity)
        if existing is None or len(str(row["scope"])) < len(str(existing["scope"])):
            unique[identity] = row
    return list(unique.values())


def _freshness(paths: Iterable[Path], now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    timestamps: dict[str, str | None] = {}
    ages: list[float] = []
    for path in paths:
        stamp = None
        try:
            stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        except OSError:
            pass
        timestamps[str(path)] = stamp.isoformat() if stamp else None
        if stamp:
            ages.append(max(0.0, (now - stamp).total_seconds()))
    age = max(ages) if ages else None
    status = "missing" if not ages else "fresh" if age is not None and age <= 180 else "stale"
    return {"status": status, "max_age_seconds": int(age) if age is not None else None, "source_timestamps": timestamps}


class DashboardIndex:
    """SQLite projection over immutable reports and append-only runtime logs."""

    def __init__(self, root: str | Path, db_path: str | Path | None = None):
        self.root = Path(root).resolve()
        self.db_path = Path(db_path) if db_path else self.root / "logs" / "dashboard_index.sqlite"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._last_check = 0.0
        self._last_result: dict[str, Any] | None = None
        self._health_cache: tuple[float, dict[str, Any]] | None = None

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _init(self, connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS source_manifest (
                path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
                digest TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS artifacts (
                path TEXT PRIMARY KEY, kind TEXT NOT NULL, schema_version TEXT,
                sha256 TEXT, mtime TEXT, size INTEGER NOT NULL, readable INTEGER NOT NULL,
                raw_json TEXT
            );
            CREATE TABLE IF NOT EXISTS candidates (
                candidate_id TEXT PRIMARY KEY, sleeve TEXT, side TEXT, timeframe TEXT,
                status TEXT, component TEXT, raw_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS candidate_evidence (
                candidate_id TEXT NOT NULL, path TEXT NOT NULL, relation TEXT NOT NULL,
                PRIMARY KEY (candidate_id, path)
            );
            CREATE TABLE IF NOT EXISTS candidate_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT NOT NULL,
                source_path TEXT NOT NULL, scope TEXT NOT NULL, symbol TEXT,
                window TEXT, scenario TEXT, engine TEXT, cost_model TEXT,
                control_type TEXT NOT NULL DEFAULT 'base', is_comparable_base INTEGER NOT NULL DEFAULT 0,
                metrics_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS candidate_gates (
                id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT NOT NULL,
                source_path TEXT NOT NULL, scope TEXT NOT NULL, name TEXT NOT NULL,
                gate_key TEXT NOT NULL, status TEXT NOT NULL, window TEXT,
                scenario TEXT, engine TEXT, value_json TEXT
            );
            CREATE TABLE IF NOT EXISTS runtime_events (
                event_id TEXT PRIMARY KEY, runtime TEXT NOT NULL, ts TEXT, event_type TEXT,
                symbol TEXT, side TEXT, decision_state TEXT, reason TEXT, payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_runtime_events_ts ON runtime_events(ts);
            CREATE INDEX IF NOT EXISTS idx_runtime_events_type ON runtime_events(event_type);
            CREATE INDEX IF NOT EXISTS idx_candidate_metrics_candidate ON candidate_metrics(candidate_id);
            CREATE INDEX IF NOT EXISTS idx_candidate_gates_candidate ON candidate_gates(candidate_id);
            """
        )
        for table, column, definition in (
            ("source_manifest", "digest", "TEXT NOT NULL DEFAULT ''"),
            ("candidate_metrics", "window", "TEXT"),
            ("candidate_metrics", "scenario", "TEXT"),
            ("candidate_metrics", "engine", "TEXT"),
            ("candidate_metrics", "cost_model", "TEXT"),
            ("candidate_metrics", "control_type", "TEXT NOT NULL DEFAULT 'base'"),
            ("candidate_metrics", "is_comparable_base", "INTEGER NOT NULL DEFAULT 0"),
            ("candidate_gates", "window", "TEXT"),
            ("candidate_gates", "scenario", "TEXT"),
            ("candidate_gates", "engine", "TEXT"),
        ):
            try:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
            except sqlite3.OperationalError:
                pass

    def _needs_rebuild(self, connection: sqlite3.Connection) -> bool:
        old = [tuple(row) for row in connection.execute("SELECT path,size,mtime_ns,digest FROM source_manifest ORDER BY path")]
        return old != _source_signature(self.root)

    def ensure_index(self, force: bool = False) -> dict[str, Any]:
        with _INDEX_LOCK:
            if not force and self._last_result is not None and time.monotonic() - self._last_check < 3.0:
                return {**self._last_result, "rebuilt": False}
            connection = self._connect()
            try:
                self._init(connection)
                if not force and not self._needs_rebuild(connection):
                    count = connection.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
                    self._last_result = {"rebuilt": False, "candidates": int(count), "db": str(self.db_path)}
                    self._last_check = time.monotonic()
                    return self._last_result
                self._rebuild(connection)
                count = connection.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
                self._last_result = {"rebuilt": True, "candidates": int(count), "db": str(self.db_path)}
                self._last_check = time.monotonic()
                return self._last_result
            finally:
                connection.close()

    def _rebuild(self, connection: sqlite3.Connection) -> None:
        registry_path = self.root / REPORT_ROOT_NAME / "shadow_paper_candidate_registry.json"
        registry = _json_load(registry_path) or {}
        candidates = registry.get("candidates", []) if isinstance(registry, dict) else []
        reports = _report_files(self.root)
        artifacts: list[tuple[Any, ...]] = []
        report_payloads: dict[str, Any] = {}
        for path in reports:
            relative = _relative(self.root, path)
            payload = _json_load(path) if path.suffix.lower() == ".json" else None
            report_payloads[relative] = payload
            try:
                stat = path.stat()
                mtime = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
                size = stat.st_size
            except OSError:
                mtime, size = None, 0
            readable = 1 if payload is not None or path.suffix.lower() in {".md", ".parquet", ".csv"} else 0
            artifacts.append((relative, "report", (payload or {}).get("schema_version") if isinstance(payload, dict) else None, _sha256(path), mtime, size, readable, _json_dump(payload) if payload is not None else None))

        source_rows = _source_signature(self.root)
        connection.execute("BEGIN")
        for table in ("source_manifest", "artifacts", "candidates", "candidate_evidence", "candidate_metrics", "candidate_gates", "runtime_events"):
            connection.execute(f"DELETE FROM {table}")
        connection.executemany("INSERT INTO source_manifest(path,size,mtime_ns,digest) VALUES(?,?,?,?)", source_rows)
        connection.executemany("INSERT INTO artifacts(path,kind,schema_version,sha256,mtime,size,readable,raw_json) VALUES(?,?,?,?,?,?,?,?)", artifacts)

        for candidate in candidates:
            if not isinstance(candidate, dict) or not candidate.get("candidate_id"):
                continue
            candidate_id = str(candidate["candidate_id"])
            component = str(candidate.get("paper_component") or candidate.get("component") or "")
            connection.execute(
                "INSERT INTO candidates(candidate_id,sleeve,side,timeframe,status,component,raw_json) VALUES(?,?,?,?,?,?,?)",
                (candidate_id, candidate.get("sleeve"), candidate.get("side"), candidate.get("timeframe"), candidate.get("status"), component, _json_dump(candidate)),
            )
            declared = _declared_evidence_paths(candidate)
            for relative, payload in report_payloads.items():
                if relative in declared:
                    relation = "declared_bundle"
                    connection.execute("INSERT OR IGNORE INTO candidate_evidence(candidate_id,path,relation) VALUES(?,?,?)", (candidate_id, relative, relation))
                    if isinstance(payload, dict):
                        for metric in _metric_rows(payload):
                            connection.execute("INSERT INTO candidate_metrics(candidate_id,source_path,scope,symbol,window,scenario,engine,cost_model,control_type,is_comparable_base,metrics_json) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (candidate_id, relative, metric["scope"], metric.get("symbol"), metric.get("window"), metric.get("scenario"), metric.get("engine"), metric.get("cost_model"), metric.get("control_type", "base"), int(bool(metric.get("is_comparable_base", False))), _json_dump(metric["metrics"])))
                        for gate in _gate_rows(payload, relative):
                            connection.execute("INSERT INTO candidate_gates(candidate_id,source_path,scope,name,gate_key,status,window,scenario,engine,value_json) VALUES(?,?,?,?,?,?,?,?,?,?)", (candidate_id, relative, gate["scope"], gate["name"], gate["key"], gate["status"], gate.get("window"), gate.get("scenario"), gate.get("engine"), _json_dump(gate["value"])))

        for path in _runtime_files(self.root):
            if path.name == "runtime.sqlite3":
                parts = _relative(self.root, path).split("/")
                runtime = parts[2] if len(parts) > 3 else "primary"
                source = None
                try:
                    source = sqlite3.connect(path)
                    source.row_factory = sqlite3.Row
                    sqlite_rows = source.execute("SELECT * FROM runtime_events ORDER BY monotonic_sequence").fetchall()
                except Exception:
                    sqlite_rows = []
                finally:
                    try:
                        source.close()
                    except Exception:
                        pass
                for item in sqlite_rows:
                    payload = _json_dump(json.loads(item["payload_json"] or "{}"))
                    event_id = str(item["event_id"])
                    body = json.loads(payload)
                    shadow = body.get("shadow_decision") or {}
                    primary = body.get("primary_decision") or {}
                    connection.execute(
                        "INSERT OR REPLACE INTO runtime_events(event_id,runtime,ts,event_type,symbol,side,decision_state,reason,payload_json) VALUES(?,?,?,?,?,?,?,?,?)",
                        (event_id, runtime, item["ingested_at"], item["event_type"], item["symbol"], shadow.get("signal") or primary.get("signal") or body.get("side"), body.get("decision_state"), shadow.get("reason") or primary.get("reason") or body.get("reason"), payload),
                    )
                continue
            if path.name != "decision_ledger.jsonl":
                continue
            parts = _relative(self.root, path).split("/")
            runtime = parts[2] if len(parts) > 3 else "primary"
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line_number, line in enumerate(lines):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                payload = _json_dump(event)
                event_id = hashlib.sha256(f"{runtime}:{line_number}:{payload}".encode("utf-8")).hexdigest()
                shadow = event.get("shadow_decision") or {}
                primary = event.get("primary_decision") or {}
                connection.execute(
                    "INSERT OR REPLACE INTO runtime_events(event_id,runtime,ts,event_type,symbol,side,decision_state,reason,payload_json) VALUES(?,?,?,?,?,?,?,?,?)",
                    (event_id, runtime, event.get("ts"), event.get("event_type"), event.get("symbol"), shadow.get("signal") or primary.get("signal") or event.get("side"), event.get("decision_state"), shadow.get("reason") or primary.get("reason") or event.get("reason"), payload),
                )
        connection.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version',?)", (SCHEMA_VERSION,))
        connection.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('indexed_at',?)", (_now(),))
        connection.commit()

    def overview(self) -> dict[str, Any]:
        self.ensure_index()
        connection = self._connect()
        try:
            candidates = [dict(row) for row in connection.execute("SELECT candidate_id,sleeve,side,timeframe,status,component FROM candidates ORDER BY sleeve,candidate_id")]
            artifacts = [dict(row) for row in connection.execute("SELECT path,schema_version,sha256,mtime,size,readable FROM artifacts ORDER BY path")]
            runtime_count = connection.execute("SELECT COUNT(*) FROM runtime_events").fetchone()[0]
            return {"schema_version": SCHEMA_VERSION, "generated_at": _now(), "freshness": _freshness([self.root / REPORT_ROOT_NAME / "shadow_paper_candidate_registry.json", self.root / RUNTIME_ROOT_NAME / "position_state.json"]), "warnings": [], "data": {"candidate_count": len(candidates), "runtime_event_count": int(runtime_count), "candidates": candidates, "artifact_count": len(artifacts)}}
        finally:
            connection.close()

    def candidates(self, filters: dict[str, Any] | None = None) -> dict[str, Any]:
        filters = filters or {}
        self.ensure_index()
        connection = self._connect()
        try:
            where: list[str] = []
            params: list[Any] = []
            for key in ("sleeve", "side", "timeframe", "status"):
                if filters.get(key):
                    where.append(f"{key} = ?")
                    params.append(str(filters[key]))
            if filters.get("q"):
                where.append("(candidate_id LIKE ? OR component LIKE ?)")
                params.extend([f"%{filters['q']}%", f"%{filters['q']}%"])
            query = "SELECT candidate_id,sleeve,side,timeframe,status,component,raw_json FROM candidates"
            if where:
                query += " WHERE " + " AND ".join(where)
            query += " ORDER BY sleeve,candidate_id"
            rows = []
            for row in connection.execute(query, params):
                item = dict(row)
                raw = json.loads(item.pop("raw_json"))
                item.update(raw)
                item["evidence_count"] = connection.execute("SELECT COUNT(*) FROM candidate_evidence WHERE candidate_id = ?", (item["candidate_id"],)).fetchone()[0]
                rows.append(item)
            return {"schema_version": SCHEMA_VERSION, "generated_at": _now(), "freshness": _freshness([self.root / REPORT_ROOT_NAME / "shadow_paper_candidate_registry.json"]), "warnings": [], "data": {"items": rows, "count": len(rows)}}
        finally:
            connection.close()

    def candidate(self, candidate_id: str) -> dict[str, Any] | None:
        self.ensure_index()
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
            if row is None:
                return None
            candidate_item = dict(row)
            raw = json.loads(candidate_item.pop("raw_json"))
            candidate_item.update(raw)
            evidence_rows = [dict(row) for row in connection.execute("SELECT e.path,e.relation,a.schema_version,a.sha256,a.mtime,a.size,a.readable,a.raw_json FROM candidate_evidence e LEFT JOIN artifacts a ON a.path=e.path WHERE e.candidate_id=? ORDER BY e.relation,e.path", (candidate_id,))]
            payloads = []
            evidence = []
            for evidence_item in evidence_rows:
                raw = evidence_item.pop("raw_json", None)
                if raw:
                    try:
                        payloads.append(json.loads(raw))
                    except json.JSONDecodeError:
                        pass
                evidence.append(evidence_item)
            metrics = []
            for metric in connection.execute("SELECT source_path,scope,symbol,window,scenario,engine,cost_model,control_type,is_comparable_base,metrics_json FROM candidate_metrics WHERE candidate_id=? ORDER BY source_path,scope", (candidate_id,)):
                value = dict(metric)
                value["metrics"] = json.loads(value.pop("metrics_json"))
                metrics.append(value)
            gates = []
            for gate in connection.execute("SELECT source_path,scope,name,gate_key,status,window,scenario,engine,value_json FROM candidate_gates WHERE candidate_id=? ORDER BY status DESC,name", (candidate_id,)):
                value = dict(gate)
                value["value"] = json.loads(value.pop("value_json"))
                gates.append(value)
            declared_ledger_paths = [
                item["path"]
                for item in evidence
                if str(item.get("path") or "").lower().endswith((".parquet", ".csv"))
            ]
            visuals = _candidate_visuals(payloads, candidate_item, _ledger_visual_trades(self.root, declared_ledger_paths, candidate_item))
            declared = _declared_evidence_paths(candidate_item)
            resolved = {str(item.get("path") or "") for item in evidence}
            warnings = []
            if str(candidate_item.get("status") or "") == "NON_COMPARABLE":
                warnings.append("NON_COMPARABLE:bundle_contract_or_lineage_blocked")
            for payload in payloads:
                if isinstance(payload, dict):
                    warnings.extend(str(item) for item in (payload.get("lineage_warnings") or []))
            if not declared:
                warnings.append("LEGACY_UNRESOLVED:no_declared_evidence_bundle")
            for missing in sorted(declared - resolved):
                warnings.append(f"missing_declared_evidence:{missing}")
            evidence_paths = [
                self.root / path
                for path in sorted(declared)
                if (self.root / path).exists()
            ]
            evidence_freshness = _freshness(evidence_paths)
            if evidence_freshness.get("status") != "fresh":
                warnings.append("candidate_evidence_stale_or_missing")
            return {"schema_version": SCHEMA_VERSION, "generated_at": _now(), "freshness": {"registry": _freshness([self.root / REPORT_ROOT_NAME / "shadow_paper_candidate_registry.json"]), "evidence": evidence_freshness}, "warnings": sorted(set(warnings)), "data": {"candidate": candidate_item, "evidence": evidence, "metrics": metrics, "gates": gates, "visuals": visuals}}
        finally:
            connection.close()

    def audit_events(self, filters: dict[str, Any] | None = None) -> dict[str, Any]:
        filters = filters or {}
        self.ensure_index()
        connection = self._connect()
        try:
            where: list[str] = []
            params: list[Any] = []
            if filters.get("runtime"):
                where.append("runtime = ?")
                params.append(filters["runtime"])
            if filters.get("event_type"):
                where.append("event_type = ?")
                params.append(filters["event_type"])
            query = "SELECT runtime,ts,event_type,symbol,side,decision_state,reason,payload_json FROM runtime_events"
            if where:
                query += " WHERE " + " AND ".join(where)
            query += " ORDER BY ts DESC LIMIT ? OFFSET ?"
            try:
                limit = min(max(int(filters.get("limit", 100)), 1), 1000)
            except (TypeError, ValueError):
                limit = 100
            try:
                offset = max(int(filters.get("offset", 0)), 0)
            except (TypeError, ValueError):
                offset = 0
            params.extend([limit, offset])
            count_query = "SELECT COUNT(*) FROM runtime_events"
            count_params: list[Any] = []
            if where:
                count_query += " WHERE " + " AND ".join(where)
                count_params = params[:-2]
            total = int(connection.execute(count_query, count_params).fetchone()[0])
            events = []
            for row in connection.execute(query, params):
                item = dict(row)
                item["payload"] = json.loads(item.pop("payload_json"))
                events.append(item)
            return {"schema_version": SCHEMA_VERSION, "generated_at": _now(), "freshness": _freshness(_runtime_files(self.root)), "warnings": [], "data": {"items": events, "count": len(events), "total": total, "limit": limit, "offset": offset}}
        finally:
            connection.close()

    def data_health(self) -> dict[str, Any]:
        if self._health_cache and time.monotonic() - self._health_cache[0] < 10.0:
            return self._health_cache[1]
        self.ensure_index()
        connection = self._connect()
        try:
            rows = [dict(row) for row in connection.execute("SELECT path,kind,schema_version,sha256,mtime,size,readable FROM artifacts ORDER BY path")]
            runtime_rows: list[dict[str, Any]] = []
            runtime_warnings: list[str] = []
            for path in _runtime_files(self.root):
                relative = _relative(self.root, path)
                try:
                    stat = path.stat()
                    mtime = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
                    size = stat.st_size
                except OSError:
                    mtime, size = None, 0
                readable = True
                event_count = None
                if path.name == "decision_ledger.jsonl":
                    # Runtime JSONL is indexed once into SQLite during the
                    # projection rebuild.  Do not rescan megabytes of ledger
                    # text on every health request; source-signature changes
                    # trigger a rebuild and corrupt lines are reported there.
                    parts = relative.split("/")
                    runtime_name = parts[2] if len(parts) > 3 else "primary"
                    try:
                        event_count = int(connection.execute(
                            "SELECT COUNT(*) FROM runtime_events WHERE runtime = ?", (runtime_name,)
                        ).fetchone()[0])
                    except sqlite3.Error:
                        readable = False
                        runtime_warnings.append(f"runtime_index_unavailable:{relative}")
                elif path.suffix.lower() == ".sqlite3":
                    try:
                        source = sqlite3.connect(path)
                        source.execute("PRAGMA quick_check")
                        event_count = int(source.execute("SELECT COUNT(*) FROM runtime_events").fetchone()[0])
                        source.close()
                    except Exception:
                        readable = False
                        runtime_warnings.append(f"corrupt_sqlite:{relative}")
                else:
                    payload = _json_load(path)
                    readable = payload is not None
                    if not readable:
                        runtime_warnings.append(f"corrupt_json:{relative}")
                runtime_rows.append({"path": relative, "kind": "runtime", "mtime": mtime, "size": size, "readable": readable, "event_count": event_count})
            required = [
                self.root / REPORT_ROOT_NAME / "shadow_paper_candidate_registry.json",
                self.root / "config" / "live_approval.json",
            ]
            shadow_dirs = [self.root / RUNTIME_ROOT_NAME / "shadow_paper_1h", self.root / RUNTIME_ROOT_NAME / "shadow_paper_5m"]
            existing_shadow_dirs = [path for path in shadow_dirs if path.exists()]
            if existing_shadow_dirs:
                for runtime_dir in existing_shadow_dirs:
                    required.extend(
                        runtime_dir / name
                        for name in ("decision_ledger.jsonl", "metrics.json", "position_state.json", "research_paper_state.json")
                    )
            else:
                required.extend(
                    self.root / RUNTIME_ROOT_NAME / name
                    for name in ("decision_ledger.jsonl", "metrics.json", "position_state.json")
                )
            missing = [str(path) for path in required if not path.exists()]
            warnings = [f"missing:{path}" for path in missing] + runtime_warnings
            research_paths = _report_files(self.root)
            runtime_paths = _runtime_files(self.root)
            ledger_paths = [path for path in _source_files(self.root) if path.suffix.lower() in {".parquet", ".csv", ".jsonl", ".sqlite3"}]
            freeze = _json_load(self.root / "config" / "pipeline_freeze.json") or {}
            if str(freeze.get("status", "")).startswith("FROZEN_"):
                warnings.append(f"pipeline_frozen:{freeze.get('status')}")
            result = {
                "schema_version": SCHEMA_VERSION,
                "generated_at": _now(),
                "freshness": _freshness(_source_files(self.root)),
                "warnings": warnings,
                "data": {
                    "artifacts": rows,
                    "runtime_files": runtime_rows,
                    "missing": missing,
                    "index_db": str(self.db_path),
                    "report_freshness": _freshness(research_paths),
                    "runtime_freshness": _freshness(runtime_paths),
                    "source_freshness": {
                        "research": _freshness(research_paths),
                        "validation": _freshness([path for path in research_paths if "validation" in path.name.lower()]),
                        "ledger": _freshness(ledger_paths),
                        "shadow_runtime": _freshness([path for path in runtime_paths if "shadow_paper" in str(path)]),
                        "live_runtime": _freshness([path for path in runtime_paths if "shadow_paper" not in str(path)]),
                    },
                    "pipeline_freeze": freeze,
                },
            }
            self._health_cache = (time.monotonic(), result)
            return result
        finally:
            connection.close()


def get_index(root: str | Path) -> DashboardIndex:
    return DashboardIndex(root)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rebuild the TradeBOTU dashboard read model")
    parser.add_argument("--root", default=".")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    index = DashboardIndex(args.root)
    print(json.dumps(index.ensure_index(force=args.force), ensure_ascii=False, indent=2))
