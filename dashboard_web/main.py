from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from datetime import datetime, timezone
import json
import urllib.request
from typing import Any
import uvicorn

try:
    from dashboard_web.data_layer import DashboardIndex
except ImportError:  # pragma: no cover - direct ``python main.py`` compatibility
    from data_layer import DashboardIndex
try:
    from live_trading.core.shadow_parity import ShadowParityIndex
except ImportError:  # pragma: no cover - direct ``python main.py`` compatibility
    from core.shadow_parity import ShadowParityIndex
try:
    from live_trading.core.runtime_store import RuntimeStore
except ImportError:  # pragma: no cover - direct ``python main.py`` compatibility
    from core.runtime_store import RuntimeStore

app = FastAPI(title="TradeBOTU Premium Dashboard")

BASE_DIR = Path(__file__).resolve().parent

# Mount static files
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Setup templates
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
PROJECT_ROOT = BASE_DIR.parent
READ_MODEL = DashboardIndex(PROJECT_ROOT)
LIVE_RUNTIME = PROJECT_ROOT / "logs" / "runtime"
LIVE_APPROVAL_PATH = PROJECT_ROOT / "config" / "live_approval.json"
RUNTIME_DIRS = {
    "1h": PROJECT_ROOT / "logs" / "runtime" / "shadow_paper_1h",
    "5m": PROJECT_ROOT / "logs" / "runtime" / "shadow_paper_5m",
}
PARITY_INDEX = ShadowParityIndex()


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
    except (OSError, json.JSONDecodeError):
        return default


def _read_events(runtime: Path) -> list[dict]:
    # SQLite is the durable/read-model source.  JSONL remains a fallback for
    # legacy runtimes and manual exports.
    sqlite_path = runtime / "runtime.sqlite3"
    if sqlite_path.exists():
        try:
            rows = RuntimeStore(runtime).recent_events(limit=10000)
            events = []
            for row in reversed(rows):
                payload = json.loads(row.get("payload_json") or "{}")
                if not isinstance(payload, dict):
                    payload = {"payload": payload}
                payload.setdefault("event_id", row.get("event_id"))
                payload.setdefault("event_type", row.get("event_type"))
                payload.setdefault("ts", row.get("ingested_at"))
                payload.setdefault("event_time", row.get("event_time"))
                events.append(payload)
            if events:
                return events
        except Exception:
            pass
    path = runtime / "decision_ledger.jsonl"
    if not path.exists():
        return []
    rows: list[dict] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return rows


def _event_time(event: dict) -> str:
    return str(event.get("ts") or event.get("signal_time") or "")


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _activity_series(events: list[dict], limit: int = 18) -> list[dict]:
    """Build compact hourly activity buckets for dashboard charts."""
    buckets: dict[str, dict] = {}
    for event in events:
        stamp = _parse_time(_event_time(event))
        if stamp is None:
            continue
        bucket = stamp.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        key = bucket.isoformat()
        row = buckets.setdefault(
            key,
            {"bucket": key, "label": bucket.strftime("%d %H:%M"), "checks": 0, "positive": 0, "heartbeat": 0, "queued": 0, "ignored": 0},
        )
        event_type = str(event.get("event_type") or "")
        if event_type == "signal_decision":
            row["checks"] += 1
        if event_type == "research_paper_runtime_heartbeat":
            row["heartbeat"] += 1
        if event_type == "research_paper_signal_queued":
            row["queued"] += 1
        if event_type == "research_paper_signal_ignored":
            row["ignored"] += 1
        if event.get("shadow_signal") or event.get("primary_signal"):
            row["positive"] += 1
        shadow = event.get("shadow_decision") or {}
        primary = event.get("primary_decision") or {}
        if shadow.get("signal") or primary.get("signal"):
            row["positive"] += 1 if not (event.get("shadow_signal") or event.get("primary_signal")) else 0
    return sorted(buckets.values(), key=lambda row: row["bucket"])[-limit:]


def _file_timestamp(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        return None


def _sleeve_name(component: str) -> str:
    component = str(component or "")
    if component.startswith("sideways_long"):
        return "Yatay LONG"
    if component.startswith("high_vol_long"):
        return "High-vol LONG"
    if component.startswith("high_vol_short"):
        return "High-vol SHORT"
    if component.startswith("sideways_short"):
        return "Yatay SHORT"
    return "Diğer / bloklu"


def _paper_performance(
    state: dict[str, Any],
    *,
    mark_price: float | None = None,
    mark_time: str | None = None,
    parity_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize durable research-paper state into dashboard PnL fields.

    The primary ``metrics.json`` belongs to the no-trade runtime and must not
    be used as the shadow result.  This projection is deliberately derived
    from ``research_paper_state.json`` and remains compatible with legacy
    state files that predate the portfolio block.
    """

    state = state if isinstance(state, dict) else {}
    trades = state.get("trades") if isinstance(state.get("trades"), list) else []
    portfolio = state.get("portfolio") if isinstance(state.get("portfolio"), dict) else {}
    try:
        initial = float(portfolio.get("initial_balance_usdt", 100.0) or 100.0)
    except (TypeError, ValueError):
        initial = 100.0
    if initial <= 0:
        initial = 100.0
    realized_pct = sum(float(trade.get("pnl_pct", 0.0) or 0.0) for trade in trades)
    realized_usdt = sum(
        float(
            trade.get(
                "pnl_usdt",
                initial * float(trade.get("pnl_pct", 0.0) or 0.0) / 100.0,
            )
            or 0.0
        )
        for trade in trades
    )
    open_position = state.get("open") if isinstance(state.get("open"), dict) else None
    open_positions: list[dict[str, Any]] = []
    seen_open: set[tuple[str, str]] = set()
    for item in [open_position, *[(value or {}).get("open") for value in (state.get("lifecycles") or {}).values()]]:
        if not isinstance(item, dict):
            continue
        identity = (str(item.get("symbol") or ""), str(item.get("component") or ""))
        if identity in seen_open:
            continue
        seen_open.add(identity)
        open_positions.append(item)
    if len(open_positions) == 1:
        open_position = open_positions[0]
    elif not open_positions:
        open_position = None
    marked_positions = [item for item in open_positions if item.get("unrealized_pnl_pct") is not None and item.get("unrealized_pnl_usdt") is not None]
    unrealized_pct = sum(float(item.get("unrealized_pnl_pct", 0.0) or 0.0) for item in marked_positions) if open_positions and len(marked_positions) == len(open_positions) else None
    unrealized_usdt = sum(float(item.get("unrealized_pnl_usdt", 0.0) or 0.0) for item in marked_positions) if open_positions and len(marked_positions) == len(open_positions) else None
    # A running process may have a current candle mark before the next closed
    # bar is processed.  Use it for the read-only dashboard projection while
    # keeping the durable lifecycle state closed-bar based.
    if open_position and (unrealized_pct is None or unrealized_usdt is None) and mark_price:
        try:
            entry = float(open_position.get("entry_price", 0.0) or 0.0)
            if entry > 0:
                side_mult = 1.0 if str(open_position.get("side", "")).upper() == "LONG" else -1.0
                slip = float(open_position.get("slippage_bps_per_side", 0.0) or 0.0) / 10000.0
                exit_mark = float(mark_price) * (1.0 - slip if side_mult > 0 else 1.0 + slip)
                gross = (exit_mark / entry - 1.0) * side_mult
                net = gross - (
                    float(open_position.get("fee_bps_round_trip", 0.0) or 0.0)
                    + float(open_position.get("execution_stress_bps", 0.0) or 0.0)
                ) / 10000.0
                multiple = float(open_position.get("notional_multiple", open_position.get("effective_leverage", 1.0)) or 1.0)
                unrealized_pct = net * multiple * 100.0
                unrealized_usdt = initial * unrealized_pct / 100.0
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    marked = unrealized_pct is not None and unrealized_usdt is not None
    unrealized_pct = float(unrealized_pct or 0.0) if marked else None
    unrealized_usdt = float(unrealized_usdt or 0.0) if marked else None
    total_usdt = realized_usdt + (unrealized_usdt or 0.0)
    reference = parity_reference or (open_position or {}).get("backtest_reference")
    parity_comparisons = [
        trade.get("parity_comparison")
        for trade in trades
        if isinstance(trade.get("parity_comparison"), dict)
    ]
    reference_status = str((reference or {}).get("status") or "MISSING_REFERENCE")
    parity = {
        "status": reference_status if open_position else ("CLOSED" if parity_comparisons else "NO_TRADES"),
        "reference_match_count": int((reference or {}).get("match_count", 0) or 0),
        "reference_reason": (reference or {}).get("reason"),
        "source": (reference or {}).get("source"),
        "variant": (reference or {}).get("variant"),
        "historical": (reference or {}).get("historical"),
        "closed_comparisons": len(parity_comparisons),
        "sign_agreement_rate": (
            sum(1 for row in parity_comparisons if row.get("sign_agreement") is True) / len(parity_comparisons)
            if parity_comparisons and any(row.get("sign_agreement") is not None for row in parity_comparisons)
            else None
        ),
        "avg_entry_delta_bps": (
            sum(float(row["entry_delta_bps"]) for row in parity_comparisons if row.get("entry_delta_bps") is not None)
            / sum(1 for row in parity_comparisons if row.get("entry_delta_bps") is not None)
            if any(row.get("entry_delta_bps") is not None for row in parity_comparisons)
            else None
        ),
        "avg_exit_delta_bps": (
            sum(float(row["exit_delta_bps"]) for row in parity_comparisons if row.get("exit_delta_bps") is not None)
            / sum(1 for row in parity_comparisons if row.get("exit_delta_bps") is not None)
            if any(row.get("exit_delta_bps") is not None for row in parity_comparisons)
            else None
        ),
        "avg_pnl_delta_bps": (
            sum(float(row["pnl_delta_bps"]) for row in parity_comparisons if row.get("pnl_delta_bps") is not None)
            / sum(1 for row in parity_comparisons if row.get("pnl_delta_bps") is not None)
            if any(row.get("pnl_delta_bps") is not None for row in parity_comparisons)
            else None
        ),
    }
    return {
        "initial_balance_usdt": round(initial, 8),
        "realized_pnl_pct": round(realized_pct, 8),
        "realized_pnl_usdt": round(realized_usdt, 8),
        "unrealized_pnl_pct": round(unrealized_pct, 8) if marked else None,
        "unrealized_pnl_usdt": round(unrealized_usdt, 8) if marked else None,
        "total_pnl_pct": round(total_usdt / initial * 100.0, 8),
        "total_pnl_usdt": round(total_usdt, 8),
        "equity_usdt": round(initial + total_usdt, 8),
        "closed_trades": len(trades),
        "wins": sum(1 for trade in trades if float(trade.get("pnl_pct", 0.0) or 0.0) > 0),
        "losses": sum(1 for trade in trades if float(trade.get("pnl_pct", 0.0) or 0.0) <= 0),
        "open_positions": len(open_positions),
        "open_position_details": open_positions,
        "mark_status": "MARKED" if marked else ("OPEN_UNMARKED" if open_position else "FLAT"),
        "mark_price": (open_position.get("mark_price") if open_position else None) or (mark_price if open_position else None),
        "mark_time": (open_position.get("mark_time") if open_position else None) or (mark_time if open_position else None),
        "parity": parity,
    }


def _open_parity_reference(state: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Recover a reference for legacy open positions created before parity fields."""

    position = state.get("open") if isinstance(state.get("open"), dict) else None
    if not position:
        return None
    reference = position.get("backtest_reference")
    if isinstance(reference, dict) and reference.get("status"):
        return reference
    signal_time = _parse_time(position.get("signal_time"))
    variant = position.get("variant")
    if signal_time is None or not variant:
        for event in events:
            if event.get("event_type") != "signal_decision":
                continue
            if str(event.get("symbol")) != str(position.get("symbol")):
                continue
            candidate_time = _parse_time(event.get("candle_time"))
            shadow = event.get("shadow_decision") or {}
            if candidate_time == signal_time and shadow.get("signal") == position.get("side"):
                variant = (shadow.get("metadata") or {}).get("variant")
                break
    if not variant:
        return None
    return PARITY_INDEX.reference_for(
        candidate_id=str(position.get("candidate_id") or ""),
        symbol=str(position.get("symbol") or ""),
        side=str(position.get("side") or ""),
        variant=variant,
        signal_time=position.get("signal_time"),
        exit_bars=position.get("exit_bars"),
    )


def _health(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.8) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return {"ok": True, **payload}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:100]}


def _build_summary() -> dict:
    now = datetime.now(timezone.utc).isoformat()
    runtimes: dict[str, dict] = {}
    all_events: list[dict] = []
    sleeve_rows: dict[str, dict] = {
        key: {"name": name, "checks": 0, "positive": 0, "queued": 0, "ignored": 0, "last_signal": None, "last_reason": "-"}
        for key, name in {
            "sideways_long": "Yatay LONG",
            "high_vol_long": "High-vol LONG",
            "high_vol_short": "High-vol SHORT",
            "sideways_short": "Yatay SHORT",
        }.items()
    }
    unique_positive: dict[str, dict] = {}

    for timeframe, runtime in RUNTIME_DIRS.items():
        events = _read_events(runtime)
        for event in events:
            shadow = event.get("shadow_decision") or {}
            shadow_metadata = shadow.get("metadata") or {}
            all_events.append({
                **event,
                "timeframe": timeframe,
                "shadow_signal": shadow.get("signal"),
                "reason": shadow.get("reason") or event.get("reason"),
                "component": shadow.get("component") or shadow_metadata.get("component") or event.get("component"),
            })
        signals = [event for event in events if event.get("event_type") == "signal_decision"]
        heartbeats = [event for event in events if event.get("event_type") == "research_paper_runtime_heartbeat"]
        heartbeat = heartbeats[-1] if heartbeats else {}
        data_status = heartbeat.get("data_status") or {}
        state = _read_json(runtime / "research_paper_state.json", {}) or {}
        pause_marker = _read_json(runtime / "pause_marker.json", {}) or {}
        metrics = _read_json(runtime / "metrics.json", {}) or {}
        runtime_health = None
        runtime_lifecycles = []
        try:
            store = RuntimeStore(runtime)
            runtime_health = store.get_health()
            runtime_lifecycles = store.lifecycle_rows()
        except Exception:
            pass
        open_symbol = (state.get("open") or {}).get("symbol") if isinstance(state.get("open"), dict) else None
        symbol_status = data_status.get(open_symbol) if open_symbol else None
        open_reference = _open_parity_reference(state, events)
        paper_performance = _paper_performance(
            state,
            mark_price=(symbol_status or {}).get("last_price") if isinstance(symbol_status, dict) else None,
            mark_time=heartbeat.get("ts"),
            parity_reference=open_reference,
        )
        positives = []
        for event in signals:
            shadow = event.get("shadow_decision") or {}
            shadow_metadata = shadow.get("metadata") or {}
            component = str(
                shadow.get("component")
                or shadow_metadata.get("component")
                or event.get("component")
                or ""
            )
            sleeve_key = next((key for key in sleeve_rows if component.startswith(key)), None)
            if sleeve_key:
                sleeve_rows[sleeve_key]["checks"] += 1
                sleeve_rows[sleeve_key]["last_reason"] = shadow.get("reason") or event.get("decision_state") or "-"
            signal = shadow.get("signal")
            if signal:
                row = {
                    "timeframe": timeframe,
                    "symbol": event.get("symbol"),
                    "side": signal,
                    "component": component,
                    "sleeve": _sleeve_name(component),
                    "candle_time": event.get("candle_time"),
                    "recorded_at": event.get("ts"),
                    "reason": shadow.get("reason"),
                    "confidence": shadow.get("confidence"),
                    "atr": shadow.get("atr"),
                    "candidate_id": shadow_metadata.get("candidate_id"),
                    "variant": shadow_metadata.get("variant"),
                }
                key = "|".join(str(row.get(value) or "") for value in ("timeframe", "symbol", "candle_time", "component", "side"))
                unique_positive[key] = row
                positives.append(row)
                if sleeve_key:
                    sleeve_rows[sleeve_key]["positive"] += 1
                    sleeve_rows[sleeve_key]["last_signal"] = row
        for event in events:
            event_type = str(event.get("event_type") or "")
            component = str(event.get("component") or "")
            sleeve_key = next((key for key in sleeve_rows if component.startswith(key)), None)
            if sleeve_key and event_type == "research_paper_signal_queued":
                sleeve_rows[sleeve_key]["queued"] += 1
            if sleeve_key and event_type == "research_paper_signal_ignored":
                sleeve_rows[sleeve_key]["ignored"] += 1
        runtimes[timeframe] = {
            "timeframe": timeframe,
            "events": len(events),
            "checks": len(signals),
            "last_event": _event_time(events[-1]) if events else None,
            "heartbeat_at": heartbeat.get("ts"),
            "health": _health(8787 if timeframe == "1h" else 8788),
            "data_status": data_status,
            "state": state,
            "metrics": metrics,
            "runtime_health": runtime_health,
            "runtime_lifecycles": runtime_lifecycles,
            "pause_marker": pause_marker,
            "reconciliation": {
                "status": "RECONCILIATION_REQUIRED" if pause_marker.get("open_position_requires_reconciliation") else "NOT_REQUIRED",
                "pause_status": pause_marker.get("status"),
                "paused_at": pause_marker.get("paused_at"),
            },
            "paper_performance": paper_performance,
            "positive_count": len(positives),
            "paper_trades": len(state.get("trades") or []),
        }

    all_events.sort(key=_event_time, reverse=True)
    performance = {
        "initial_balance_usdt": sum(item["paper_performance"]["initial_balance_usdt"] for item in runtimes.values()),
        "wallet_count": len(runtimes),
        "realized_pnl_pct": sum(item["paper_performance"]["realized_pnl_pct"] for item in runtimes.values()),
        "realized_pnl_usdt": sum(item["paper_performance"]["realized_pnl_usdt"] for item in runtimes.values()),
        "unrealized_pnl_pct": sum(
            item["paper_performance"]["unrealized_pnl_pct"] or 0.0 for item in runtimes.values()
        ),
        "unrealized_pnl_usdt": sum(
            item["paper_performance"]["unrealized_pnl_usdt"] or 0.0 for item in runtimes.values()
        ),
        "closed_trades": sum(item["paper_performance"]["closed_trades"] for item in runtimes.values()),
        "wins": sum(item["paper_performance"]["wins"] for item in runtimes.values()),
        "losses": sum(item["paper_performance"]["losses"] for item in runtimes.values()),
        "open_positions": sum(item["paper_performance"]["open_positions"] for item in runtimes.values()),
    }
    performance["total_pnl_usdt"] = round(
        performance["realized_pnl_usdt"] + performance["unrealized_pnl_usdt"], 8
    )
    performance["total_pnl_pct"] = round(performance["total_pnl_usdt"] / max(performance["initial_balance_usdt"], 1e-9) * 100.0, 8)
    performance["equity_usdt"] = round(
        performance["initial_balance_usdt"] + performance["total_pnl_usdt"], 8
    )
    performance["mark_status"] = "MARKED" if any(
        item["paper_performance"]["mark_status"] == "MARKED" for item in runtimes.values()
    ) else "OPEN_UNMARKED" if performance["open_positions"] else "FLAT"
    parity_rows = [item["paper_performance"].get("parity") or {} for item in runtimes.values()]
    performance["parity"] = {
        "status": "EXACT_MATCH" if any(row.get("status") == "EXACT_MATCH" for row in parity_rows) else "DISTRIBUTION_ONLY" if any(row.get("status") == "DISTRIBUTION_ONLY" for row in parity_rows) else "MISSING_REFERENCE" if any(row.get("status") == "MISSING_REFERENCE" for row in parity_rows) else "NO_TRADES",
        "exact_matches": sum(1 for row in parity_rows if row.get("status") == "EXACT_MATCH"),
        "distribution_only": sum(1 for row in parity_rows if row.get("status") == "DISTRIBUTION_ONLY"),
        "missing_reference": sum(1 for row in parity_rows if row.get("status") == "MISSING_REFERENCE"),
        "closed_comparisons": sum(int(row.get("closed_comparisons", 0) or 0) for row in parity_rows),
        "avg_pnl_delta_bps": next((row.get("avg_pnl_delta_bps") for row in parity_rows if row.get("avg_pnl_delta_bps") is not None), None),
    }
    return {
        "generated_at": now,
        "execution": {"mode": "SHADOW / PAPER", "live_orders_enabled": False},
        "runtimes": runtimes,
        "performance": performance,
        "sleeves": list(sleeve_rows.values()),
        "positive_signals": sorted(unique_positive.values(), key=lambda row: str(row.get("recorded_at") or ""), reverse=True),
        "events": all_events[:80],
        "activity": _activity_series(all_events),
        "totals": {
            "checks": sum(item["checks"] for item in runtimes.values()),
            "positive_unique": len(unique_positive),
            "paper_trades": sum(item["paper_trades"] for item in runtimes.values()),
            "queued": sum(item["queued"] for item in sleeve_rows.values()),
            "ignored": sum(item["ignored"] for item in sleeve_rows.values()),
            "realized_pnl_usdt": performance["realized_pnl_usdt"],
            "unrealized_pnl_usdt": performance["unrealized_pnl_usdt"],
            "total_pnl_usdt": performance["total_pnl_usdt"],
            "total_pnl_pct": performance["total_pnl_pct"],
            "open_positions": performance["open_positions"],
        },
    }


def _build_live_summary() -> dict:
    """Read-only primary runtime view; never enables or controls execution."""
    now = datetime.now(timezone.utc)
    events = _read_events(LIVE_RUNTIME)
    metrics = _read_json(LIVE_RUNTIME / "metrics.json", {}) or {}
    bot_state = _read_json(LIVE_RUNTIME / "bot_state.json", {}) or {}
    position_state = _read_json(LIVE_RUNTIME / "position_state.json", {}) or {}
    slippage = _read_json(LIVE_RUNTIME / "slippage_stats.json", {}) or {}
    approval = _read_json(LIVE_APPROVAL_PATH, {}) or {}
    config = metrics.get("config") or {}
    stats = position_state.get("stats") or metrics.get("stats") or {}
    risk = metrics.get("risk") or {
        "daily_pnl": bot_state.get("daily_pnl", 0.0),
        "daily_trades": bot_state.get("daily_trades", 0),
        "consecutive_losses": bot_state.get("consecutive_losses", 0),
        "highest_balance": bot_state.get("highest_balance", metrics.get("balance", 0.0)),
        "paused": bool(bot_state.get("pause_until")),
        "pause_until": bot_state.get("pause_until"),
        "open_positions": bot_state.get("open_positions", 0),
        "open_exposure": bot_state.get("open_exposure", {}),
    }
    primary_position = metrics.get("position")
    positions = position_state.get("positions") or {}
    position = primary_position or (next(iter(positions.values())) if positions else None)
    metrics_time = metrics.get("updated_at") or _file_timestamp(LIVE_RUNTIME / "metrics.json")
    state_time = position_state.get("updated_at") or _file_timestamp(LIVE_RUNTIME / "position_state.json")
    latest_time = max((stamp for stamp in (metrics_time, state_time, _event_time(events[-1]) if events else None) if _parse_time(stamp)), key=lambda stamp: _parse_time(stamp) or datetime.min.replace(tzinfo=timezone.utc), default=None)
    latest_dt = _parse_time(latest_time)
    age_seconds = int(max(0, (now - latest_dt).total_seconds())) if latest_dt else None
    approval_status = str(approval.get("status") or "DISABLED").upper()
    live_orders_enabled = approval_status == "APPROVED_FOR_LIVE" and not bool(config.get("dry_run", True))
    gate_reasons = []
    if approval_status != "APPROVED_FOR_LIVE":
        gate_reasons.append("live_approval.json = DISABLED")
    if bool(config.get("dry_run", True)):
        gate_reasons.append("dry_run açık")
    if str(config.get("strategy_mode") or "no_trade") == "no_trade":
        gate_reasons.append("primary strategy no_trade")
    enriched_events = []
    for event in events:
        primary = event.get("primary_decision") or {}
        enriched_events.append({
            **event,
            "primary_signal": primary.get("signal"),
            "reason": primary.get("reason") or event.get("reason"),
        })
    event_counts: dict[str, int] = {}
    for event in events:
        event_type = str(event.get("event_type") or "unknown")
        event_counts[event_type] = event_counts.get(event_type, 0) + 1
    return {
        "generated_at": now.isoformat(),
        "execution": {
            "mode": "PRIMARY RUNTIME",
            "live_orders_enabled": live_orders_enabled,
            "approval_status": approval_status,
            "gate_reasons": gate_reasons,
        },
        "approval": approval,
        "config": {
            "symbol": config.get("symbol", "SOL/USDT"),
            "timeframe": config.get("timeframe", "1h"),
            "leverage": config.get("leverage"),
            "dry_run": bool(config.get("dry_run", True)),
            "primary": (metrics.get("strategy") or {}).get("primary", config.get("strategy_mode", "no_trade")),
            "shadow": (metrics.get("strategy") or {}).get("shadow"),
        },
        "freshness": {
            "latest_at": latest_time,
            "age_seconds": age_seconds,
            "status": "fresh" if age_seconds is not None and age_seconds <= 180 else "stale" if age_seconds is not None else "missing",
            "metrics_at": metrics_time,
            "position_state_at": state_time,
        },
        "metrics": metrics,
        "stats": stats,
        "risk": risk,
        "position": position,
        "data_pipeline": metrics.get("data_pipeline") or {},
        "slippage": slippage,
        "events": sorted(enriched_events, key=_event_time, reverse=True)[:80],
        "event_counts": event_counts,
        "activity": _activity_series(enriched_events),
        "totals": {
            "checks": int(stats.get("signal_checks", 0) or 0),
            "signals": int(stats.get("signals_generated", 0) or 0),
            "trades": int(stats.get("trades", 0) or 0),
            "wins": int(stats.get("wins", 0) or 0),
            "losses": int(stats.get("losses", 0) or 0),
            "pnl": float(stats.get("total_pnl", 0.0) or 0.0),
        },
    }


def _api_envelope(data: dict[str, Any], *, warnings: list[str] | None = None, legacy_top_level: bool = False) -> dict[str, Any]:
    """Return the shared dashboard API contract while keeping legacy top-level keys."""
    health = READ_MODEL.data_health()
    generated = datetime.now(timezone.utc).isoformat()
    envelope = {
        "schema_version": "dashboard_api_v1",
        "generated_at": generated,
        # Top-level freshness describes this read, not the oldest historical
        # artifact.  Each source domain is authoritative below.
        "freshness": {"status": "fresh", "max_age_seconds": 0, "source_timestamps": {"read_model": generated}},
        "source_freshness": (health.get("data") or {}).get("source_freshness", {}),
        "warnings": list(warnings or []) + list(health.get("warnings", [])),
        "data": data,
    }
    if legacy_top_level:
        envelope.update(data)
    return envelope


def _query_filters(request: Request) -> dict[str, Any]:
    return {key: value for key, value in request.query_params.items() if value not in (None, "")}

@app.get("/")
async def live_trading(request: Request):
    return templates.TemplateResponse(request, "live.html", {"active": "live"})


@app.get("/api/shadow/summary")
async def shadow_summary():
    return _api_envelope(_build_summary(), legacy_top_level=True)


@app.get("/live")
async def primary_live(request: Request):
    return templates.TemplateResponse(request, "live_runtime.html", {"active": "live_runtime"})


@app.get("/api/live/summary")
async def primary_live_summary():
    return _api_envelope(_build_live_summary(), legacy_top_level=True)


@app.get("/api/dashboard/overview")
async def dashboard_overview():
    index = READ_MODEL.overview()
    return _api_envelope({
        "index": index.get("data", {}),
        "shadow": _build_summary(),
        "live": _build_live_summary(),
    })


@app.get("/api/research/candidates")
async def research_candidates(request: Request):
    result = READ_MODEL.candidates(_query_filters(request))
    return _api_envelope(result.get("data", {}), warnings=result.get("warnings", []))


@app.get("/api/research/candidates/{candidate_id}")
async def research_candidate(candidate_id: str):
    result = READ_MODEL.candidate(candidate_id)
    if result is None:
        return _api_envelope({"candidate": None}, warnings=["candidate_not_found"])
    return _api_envelope(result.get("data", {}), warnings=result.get("warnings", []))


@app.get("/api/research/candidates/{candidate_id}/evidence")
async def research_candidate_evidence(candidate_id: str):
    result = READ_MODEL.candidate(candidate_id)
    if result is None:
        return _api_envelope({"candidate_id": candidate_id, "items": []}, warnings=["candidate_not_found"])
    data = result.get("data", {})
    return _api_envelope({"candidate_id": candidate_id, "items": data.get("evidence", [])}, warnings=result.get("warnings", []))


@app.get("/api/research/artifact")
async def research_artifact(request: Request):
    relative = str(request.query_params.get("path") or "")
    allowed_roots = [
        (PROJECT_ROOT / "analysis" / "reports").resolve(),
        (PROJECT_ROOT / "analysis" / "runs").resolve(),
    ]
    target = (PROJECT_ROOT / relative).resolve()
    if not any(root == target or root in target.parents for root in allowed_roots) or not target.is_file():
        return _api_envelope({"path": relative, "available": False}, warnings=["artifact_not_found"])
    media_type = "text/plain; charset=utf-8" if target.suffix.lower() in {".md", ".txt", ".json"} else None
    return FileResponse(target, media_type=media_type, filename=target.name)


@app.get("/api/audit/events")
async def audit_events(request: Request):
    result = READ_MODEL.audit_events(_query_filters(request))
    return _api_envelope(result.get("data", {}), warnings=result.get("warnings", []))


@app.get("/api/data-health")
async def data_health():
    result = READ_MODEL.data_health()
    return _api_envelope(result.get("data", {}), warnings=result.get("warnings", []))

@app.get("/backtest")
async def backtest(request: Request):
    return templates.TemplateResponse(request, "research.html", {"active": "research"})


@app.get("/research")
async def research(request: Request):
    return templates.TemplateResponse(request, "research.html", {"active": "research"})


@app.get("/research/candidates/{candidate_id}")
async def candidate_detail(request: Request, candidate_id: str):
    return templates.TemplateResponse(request, "candidate.html", {"active": "research", "candidate_id": candidate_id})

@app.get("/analysis")
async def analysis(request: Request):
    return templates.TemplateResponse(request, "audit.html", {"active": "audit"})


@app.get("/audit")
async def audit(request: Request):
    return templates.TemplateResponse(request, "audit.html", {"active": "audit"})

if __name__ == "__main__":
    # Local-first default: the dashboard is an observation surface and should
    # not be exposed on the network unless a deployment explicitly configures
    # a reverse proxy/authenticated bind.
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
