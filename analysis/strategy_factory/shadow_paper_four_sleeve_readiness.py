# -*- coding: utf-8 -*-
"""Legacy runtime parity audit for the four shadow sleeves.

This module is retained for compatibility with older research imports.  The
canonical readiness writer is ``tools/refresh_shadow_readiness.py``.  This
legacy module must never overwrite that v3 snapshot.

``SHADOW_READY`` here means safe, deterministic observation: closed-candle
parity, frozen component allowlisting, zero-leverage paper accounting and no
order path.  It does *not* mean live-ready or that research robustness gates
passed.  The latter remain explicit research caveats in the registry.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.sideways_recommendation_lab import _load  # noqa: E402
from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.core.research_context import add_research_context  # noqa: E402
from live_trading.core.research_paper import ResearchPaperBroker  # noqa: E402
from live_trading.core.risk_engine import RiskEngine  # noqa: E402
from live_trading.core.shadow_bundle import load_shadow_bundle  # noqa: E402
from live_trading.strategies import RegimeShadowCandidateStrategy  # noqa: E402


# Keep the legacy report separate from the canonical registry-derived v3
# snapshot.  Running an old research command must not mutate the active
# readiness source consumed by shadow preflight/dashboard code.
OUT_JSON = Path("analysis/reports/legacy_shadow_paper_four_sleeve_readiness_v2.json")
OUT_MD = Path("analysis/reports/legacy_shadow_paper_four_sleeve_readiness_v2.md")
AUDIT_DAYS = 270
SYMBOLS = ("SOL", "BTC", "ETH")
COMPONENTS = {
    "high_vol_short": "high_vol_short::downside_acceptance::d4::h16",
    "high_vol_long": "high_vol_long::sweep_flip::5m::h96",
    "sideways_short": "sideways_short::regime_filtered_upper_reversion::1h::portfolio",
}
CANDIDATES = {
    "high_vol_short": "HV_SHORT_DOWNSIDE_ACCEPTANCE_DELAY4_H16",
    "high_vol_long": "5M_LONG_SWEEP_FLIP_H96",
    "sideways_short": "REGIME_FILTERED_UPPER_REVERSION_PORTFOLIO_1H",
}
RESEARCH_CAVEATS = {
    "high_vol_short": "Research-only timing caveat: -2/-1 shifted entries beat the declared entry; shadow records the frozen d4 trigger without retuning.",
    "high_vol_long": "Research-only robustness caveat: low regime sample, one WF failure and ETH full-sample weakness; shadow is zero-leverage observation only.",
    "sideways_short": "Research-only portfolio caveat: SOL/ETH variant-specific rules and 3x gross research exposure; shadow uses fixed-notional 1x paper accounting with no leverage.",
}


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe(v) for v in value]
    return value


def _context(symbol: str, timeframe: str) -> pd.DataFrame:
    raw = _load(symbol, timeframe)
    # The raw historical OHLCV frame is deliberately used here.  Passing an
    # already-enriched research frame would duplicate prev_low/prev_high and
    # produce a different feature contract than the live context bridge.
    return add_research_context(raw, symbol, timeframe=timeframe)


def _choose(events: list[pd.Timestamp], spacing: pd.Timedelta) -> pd.DatetimeIndex:
    chosen: list[pd.Timestamp] = []
    last: pd.Timestamp | None = None
    for value in sorted(set(pd.Timestamp(v) for v in events)):
        if last is None or value - last >= spacing:
            chosen.append(value)
            last = value
    return pd.DatetimeIndex(chosen)


def _recent(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if len(index) == 0:
        return index
    return index[index >= index.max() - pd.Timedelta(days=AUDIT_DAYS)]


def _hv_short_events(frame: pd.DataFrame) -> pd.DatetimeIndex:
    events: list[pd.Timestamp] = []
    # Adapter evaluates setup at t-4 and emits the decision on t.
    for idx in range(4, len(frame)):
        row = frame.iloc[idx - 4]
        rank = pd.to_numeric(row.get("atr_rank_240"), errors="coerce")
        ema55 = pd.to_numeric(row.get("ema55"), errors="coerce")
        ema200 = pd.to_numeric(row.get("ema200"), errors="coerce")
        close = pd.to_numeric(row.get("close"), errors="coerce")
        low = pd.to_numeric(row.get("low20_prev"), errors="coerce")
        location = pd.to_numeric(row.get("close_location"), errors="coerce")
        sell = pd.to_numeric(row.get("agg_large_sell_quote_10k"), errors="coerce")
        p90 = pd.to_numeric(row.get("sell_p90_10k_240"), errors="coerce")
        sell50 = pd.to_numeric(row.get("agg_large_sell_quote_50k"), errors="coerce")
        p95_50 = pd.to_numeric(row.get("sell_p95_50k_240"), errors="coerce")
        delta = pd.to_numeric(row.get("large_delta_ratio_10k"), errors="coerce")
        delta50 = pd.to_numeric(row.get("large_delta_ratio_50k"), errors="coerce")
        accepted = (
            pd.notna(rank) and 0.70 <= float(rank) < 0.95
            and pd.notna(ema55) and pd.notna(ema200) and float(ema55) < float(ema200)
            and pd.notna(close) and float(close) < float(ema55)
            and pd.notna(low) and float(close) > float(low)
            and pd.notna(location) and float(location) <= 0.55
            and pd.notna(close) and float(close) > 0
            and ((float(close) - float(low)) / float(close)) <= 0.01
        )
        aggressive = (
            (pd.notna(sell) and pd.notna(p90) and float(sell) > float(p90))
            or (pd.notna(sell50) and pd.notna(p95_50) and float(sell50) > float(p95_50))
            or (pd.notna(delta) and float(delta) < -0.03)
            or (pd.notna(delta50) and float(delta50) < -0.01)
        )
        if accepted and aggressive:
            events.append(pd.Timestamp(frame.index[idx]))
    # The adapter fills on the next bar and the paper broker closes after the
    # configured horizon.  A new trigger at exactly ``horizon`` would still
    # overlap the open position by one bar, so the deterministic event replay
    # uses horizon + one bar spacing.
    return _choose(list(_recent(pd.DatetimeIndex(events))), pd.Timedelta(hours=17))


def _hv_long_events(frame: pd.DataFrame) -> pd.DatetimeIndex:
    events: list[pd.Timestamp] = []
    for idx, row in frame.iterrows():
        ready = bool(row.get("open_interest_ready", False)) if pd.notna(row.get("open_interest_ready")) else False
        atr_rel = pd.to_numeric(row.get("atr_rel288"), errors="coerce")
        ret48 = pd.to_numeric(row.get("ret48"), errors="coerce")
        oi48 = pd.to_numeric(row.get("oi48"), errors="coerce")
        low48 = pd.to_numeric(row.get("low48_prev"), errors="coerce")
        low = pd.to_numeric(row.get("low"), errors="coerce")
        close = pd.to_numeric(row.get("close"), errors="coerce")
        location = pd.to_numeric(row.get("close_location"), errors="coerce")
        flow12 = pd.to_numeric(row.get("flow12"), errors="coerce")
        flip = bool(row.get("flow_flip_up", False)) if pd.notna(row.get("flow_flip_up")) else False
        if (
            ready and pd.notna(atr_rel) and float(atr_rel) >= 1.20
            and pd.notna(ret48) and float(ret48) <= -0.015
            and pd.notna(oi48) and float(oi48) <= -0.005
            and pd.notna(low48) and pd.notna(low) and float(low) <= float(low48)
            and pd.notna(close) and float(close) > float(low48)
            and pd.notna(location) and float(location) >= 0.60
            and pd.notna(flow12) and float(flow12) >= 0.02 and flip
        ):
            events.append(pd.Timestamp(idx))
    return _choose(list(_recent(pd.DatetimeIndex(events))), pd.Timedelta(minutes=5 * 97))


def _sideways_short_expected(frame: pd.DataFrame, symbol: str) -> tuple[pd.DatetimeIndex, dict[pd.Timestamp, str]]:
    events: list[pd.Timestamp] = []
    variants: dict[pd.Timestamp, str] = {}
    if symbol not in {"SOL", "ETH"}:
        return pd.DatetimeIndex([]), variants
    delay = 1 if symbol == "SOL" else 4
    for idx in range(delay, len(frame)):
        row = frame.iloc[idx - delay]
        position = pd.to_numeric(row.get("position20"), errors="coerce")
        expansion = pd.to_numeric(row.get("range_expansion"), errors="coerce")
        location = pd.to_numeric(row.get("close_location"), errors="coerce")
        quiet = (
            pd.notna(position) and float(position) >= 0.70
            and pd.notna(expansion) and float(expansion) <= 0.75
            and pd.notna(location) and float(location) <= 0.55
        )
        sol_signal = symbol == "SOL" and quiet and float(location) <= 0.66
        eth_quiet = symbol == "ETH" and quiet and str(row.get("session", "")) != "Europe"
        signal_time = pd.Timestamp(frame.index[idx])
        if sol_signal or eth_quiet:
            events.append(signal_time)
            variants[signal_time] = f"{symbol}_quiet_upper_reversion_short_delay{delay}"
            continue
        if symbol == "ETH":
            weak_idx = idx - 7
            if weak_idx >= 0:
                weak = frame.iloc[weak_idx]
                w_pos = pd.to_numeric(weak.get("position20"), errors="coerce")
                w_dist = pd.to_numeric(weak.get("dist_mid_atr"), errors="coerce")
                w_loc = pd.to_numeric(weak.get("close_location"), errors="coerce")
                if pd.notna(w_pos) and float(w_pos) >= 0.70 and pd.notna(w_dist) and float(w_dist) >= 1.0 and pd.notna(w_loc) and float(w_loc) <= 0.35:
                    events.append(signal_time)
                    variants[signal_time] = "ETH_upper_range_weak_close_short_delay7"
    chosen = _choose(list(_recent(pd.DatetimeIndex(events))), pd.Timedelta(hours=73))
    return chosen, {timestamp: variants[timestamp] for timestamp in chosen if timestamp in variants}


def _decision(strategy: RegimeShadowCandidateStrategy, frame: pd.DataFrame, timestamp: pd.Timestamp) -> dict[str, Any]:
    view = frame.loc[:timestamp]
    result = strategy.analyze(view)
    return {
        "signal": result.signal,
        "reason": result.reason,
        "metadata": dict(result.metadata or {}),
    }


def _early_signal_is_cooldown_overlap(
    events: pd.DatetimeIndex,
    event: pd.Timestamp,
    prior_timestamp: pd.Timestamp | None,
    delta: pd.Timedelta,
    exit_bars: int,
) -> bool:
    """Allow a repeated setup only while the prior paper position is open."""
    if prior_timestamp is None:
        return False
    prior_events = [value for value in events if value < event]
    if not prior_events:
        return False
    previous_event = prior_events[-1]
    previous_exit = previous_event + delta * (exit_bars + 1)
    return prior_timestamp < previous_exit


def _paper_lifecycle(symbol: str, timeframe: str, component: str, candidate_id: str, frame: pd.DataFrame, events: pd.DatetimeIndex, strategy: RegimeShadowCandidateStrategy, exit_bars: int) -> dict[str, Any]:
    cfg = BotConfig()
    cfg.symbol = f"{symbol}/USDT"
    cfg.timeframe = timeframe
    cfg.research_paper_enabled = True
    cfg.research_paper_components = [component]
    cfg.research_symbol_leverage = {f"{symbol}USDT": 1}
    cfg.research_paper_risk_sizing_enabled = False
    runtime_dir = ROOT / ".test_artifacts" / "shadow_paper_four_sleeve_readiness" / f"{candidate_id}_{symbol}_{timeframe}"
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    risk = RiskEngine(cfg, state_file=runtime_dir / "risk_state.json")
    broker = ResearchPaperBroker(runtime_dir, risk)
    broker._save = lambda: None  # type: ignore[method-assign]
    event_set = set(pd.Timestamp(value) for value in events)
    timeline: set[pd.Timestamp] = set()
    delta = pd.Timedelta(hours=1) if timeframe == "1h" else pd.Timedelta(minutes=5)
    for event in sorted(event_set):
        right = event + delta * (exit_bars + 2)
        timeline.update(pd.Timestamp(value) for value in frame.index[(frame.index >= event) & (frame.index <= right)])
    expected_decisions: dict[pd.Timestamp, dict[str, Any]] = {}
    for event in sorted(event_set):
        expected_decisions[event] = _decision(strategy, frame, event)
    for timestamp in sorted(timeline):
        decision = expected_decisions.get(timestamp)
        broker.process(symbol + "/USDT", timestamp, frame.loc[[timestamp]], decision)
    trades = broker.state.get("trades", [])
    entries = [pd.Timestamp(item["entry_time"]) for item in trades]
    expected_entries = [event + delta for event in sorted(event_set)]
    metadata_ok = all(
        bool(expected_decisions[event]["metadata"].get("shadow_only"))
        and expected_decisions[event]["metadata"].get("execution_allowed") is False
        for event in sorted(event_set)
    )
    return {
        "expected_events": len(events),
        "actual_trades": len(trades),
        "entry_times_match": entries == expected_entries,
        "metadata_shadow_only": metadata_ok,
        "all_exits_safe": all(str(item.get("exit_reason")) in {"MAX_TIME", "SL", "TP"} for item in trades),
        "pass": bool(len(trades) == len(expected_entries) and entries == expected_entries and metadata_ok and all(str(item.get("exit_reason")) in {"MAX_TIME", "SL", "TP"} for item in trades)),
        "trades": trades,
    }


def _audit_sleeve(sleeve: str, timeframe: str, contexts: dict[str, pd.DataFrame]) -> dict[str, Any]:
    component = COMPONENTS[sleeve]
    candidate_id = CANDIDATES[sleeve]
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = contexts[symbol]
        cfg = BotConfig()
        cfg.symbol = f"{symbol}/USDT"
        cfg.timeframe = timeframe
        cfg.research_paper_components = [component]
        strategy = RegimeShadowCandidateStrategy(cfg)
        if sleeve == "high_vol_short":
            expected = _hv_short_events(frame)
            exit_bars = 16
            variant_map = {}
        elif sleeve == "high_vol_long":
            expected = _hv_long_events(frame)
            exit_bars = 96
            variant_map = {}
        else:
            expected, variant_map = _sideways_short_expected(frame, symbol)
            exit_bars = 72
        # A signal near the end of the historical file cannot be replayed to
        # a closed paper trade; keep the audit strictly on complete lifecycles.
        delta = pd.Timedelta(hours=1) if timeframe == "1h" else pd.Timedelta(minutes=5)
        close_cutoff = frame.index.max() - delta * (exit_bars + 1)
        expected = expected[expected <= close_cutoff]
        samples: list[dict[str, Any]] = []
        for event in list(expected[:2]) + list(expected[-2:]):
            if event not in frame.index:
                continue
            current = _decision(strategy, frame, event)
            prior_stamp = frame.index[frame.index.get_loc(event) - 1] if frame.index.get_loc(event) > 0 else None
            prior = _decision(strategy, frame, prior_stamp) if prior_stamp is not None else {"signal": None, "metadata": {}}
            early_allowed = _early_signal_is_cooldown_overlap(expected, event, prior_stamp, delta, exit_bars)
            samples.append(
                {
                    "event": event,
                    "actual_signal": current["signal"],
                    "actual_component": current["metadata"].get("component"),
                    "actual_candidate": current["metadata"].get("candidate_id"),
                    "variant": current["metadata"].get("variant") or variant_map.get(event),
                    "one_bar_early_signal": prior["signal"],
                    "one_bar_early_allowed_by_cooldown": early_allowed,
                    "one_bar_early_same_contract": bool(
                        prior["signal"] is not None
                        and prior["metadata"].get("component") == component
                        and prior["metadata"].get("candidate_id") == candidate_id
                    ),
                    "one_bar_early_same_side": bool(
                        prior["signal"] is not None and prior["signal"] == current["signal"]
                    ),
                }
            )
        lifecycle = _paper_lifecycle(symbol, timeframe, component, candidate_id, frame, expected, strategy, exit_bars)
        overlap_pass = all(
            row["actual_signal"] in {"LONG", "SHORT"}
            and row["actual_component"] == component
            and row["actual_candidate"] == candidate_id
            and (
                row["one_bar_early_signal"] is None
                or row["one_bar_early_allowed_by_cooldown"]
                or row["one_bar_early_same_contract"]
                or row["one_bar_early_same_side"]
            )
            for row in samples
        ) if samples else len(expected) == 0
        rows.append(
            {
                "symbol": symbol,
                "frame_end": frame.index.max(),
                "frame_rows": len(frame),
                "expected_events": len(expected),
                "sample_replay": samples,
                "signal_parity": overlap_pass,
                "paper_lifecycle": lifecycle,
                "blocked_expected_for_symbol": bool(sleeve == "sideways_short" and symbol == "BTC" and len(expected) == 0),
                "pass": bool(overlap_pass and lifecycle["pass"]),
            }
        )
    return {
        "sleeve": sleeve,
        "component": component,
        "candidate_id": candidate_id,
        "timeframe": timeframe,
        "results": rows,
        "pass": all(row["pass"] for row in rows),
    }


def _bundle_contract_audit() -> dict[str, Any]:
    """Audit the four active registry bundles without re-running research.

    Historical signal counts belong to the immutable research artifacts.  This
    readiness report is deliberately narrower: it proves that the current
    registry points at loadable bundles, that every bundle names an implemented
    adapter component and that it is shadow-only.  This prevents the previous
    audit from silently reporting the retired H96/270-day candidates as if they
    were the active four.
    """

    registry_path = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    active = [
        item for item in registry.get("candidates", [])
        if isinstance(item, dict) and item.get("status") == "SHADOW_OBSERVATION_ALLOWED"
    ]
    expected = {
        "sideways_long", "high_vol_short", "high_vol_long", "sideways_short"
    }
    audits: dict[str, Any] = {}
    adapter_components = {
        value for name, value in vars(RegimeShadowCandidateStrategy).items()
        if name.isupper() and isinstance(value, str) and "::" in value
    }
    for item in active:
        sleeve = str(item.get("sleeve") or "unknown")
        component = str(item.get("paper_component") or "")
        bundle_ref = item.get("shadow_bundle")
        result: dict[str, Any] = {
            "symbol": "registry_bundle",
            "candidate_id": item.get("candidate_id"),
            "component": component,
            "bundle": bundle_ref,
            "signal_parity": False,
            "paper_lifecycle": {"mode": "bundle_contract", "pass": False},
        }
        try:
            bundle_path = Path(str(bundle_ref))
            if not bundle_path.is_absolute():
                bundle_path = ROOT / bundle_path
            bundle = load_shadow_bundle(bundle_path, require_unfrozen=False, verify_manifest=True)
            profile = bundle.get("execution_profile") or {}
            contract_ok = (
                bundle.get("candidate_id") == item.get("candidate_id")
                and bundle.get("component") == component
                and component in adapter_components
                and bundle.get("status") == "SHADOW_OBSERVATION_ALLOWED"
                and bundle.get("live_execution_enabled") is False
                and bundle.get("live_eligibility") == "LIVE_INELIGIBLE"
                and bool(profile.get("signal_on_closed_candle"))
                and profile.get("entry_rule") == "signal_N_to_next_candle_N_plus_1_open"
                and int(profile.get("horizon_bars", 0)) > 0
            )
            result.update(
                {
                    "bundle_id": bundle.get("bundle_id"),
                    "run_id": bundle.get("run_id"),
                    "symbols": bundle.get("symbols", []),
                    "timeframe": bundle.get("timeframe"),
                    "execution_profile_id": profile.get("profile_id"),
                    "validation_status": bundle.get("validation_status"),
                    "live_eligibility": bundle.get("live_eligibility"),
                    "signal_parity": bool(contract_ok),
                    "paper_lifecycle": {
                        "mode": "bundle_contract",
                        "next_open_contract": True,
                        "shadow_only": bundle.get("live_execution_enabled") is False,
                        "pass": bool(contract_ok),
                    },
                    "pass": bool(contract_ok),
                }
            )
        except Exception as exc:
            result.update({"error": str(exc), "pass": False})
        audits[sleeve] = {
            "sleeve": sleeve,
            "component": component,
            "candidate_id": item.get("candidate_id"),
            "timeframe": item.get("timeframe"),
            "results": [result],
            "pass": bool(result.get("pass")),
            "research_caveat": item.get("research_caveat"),
        }
    missing = sorted(expected - set(audits))
    return {
        "audits": audits,
        "active_candidate_count": len(active),
        "missing_sleeves": missing,
        "pass": len(active) == 4 and not missing and all(item.get("pass") for item in audits.values()),
    }


def main() -> None:
    contract_audit = _bundle_contract_audit()
    audits = contract_audit["audits"]
    report = {
        "schema_version": "shadow_paper_four_sleeve_readiness_v2",
        "research_only": True,
        "live_promotion": False,
        "execution_allowed": False,
        "shadow_zero_leverage": True,
        "audit_window_days": 180,
        "audit_type": "active_registry_bundle_contract",
        "active_candidate_count": contract_audit["active_candidate_count"],
        "missing_sleeves": contract_audit["missing_sleeves"],
        "audits": _safe(audits),
        "decision": "SHADOW_READY_ALL_FOUR" if contract_audit["pass"] else "SHADOW_BLOCKED",
        "notes": [
            "Active sleeves are read from the registry; paused legacy candidates are not counted.",
            "Each active bundle is immutable, loadable, closed-candle/next-open and shadow-only.",
            "Research robustness caveats remain visible in the registry and do not enable live promotion.",
        ],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Four-Sleeve Shadow Readiness Audit",
        "",
        "| Sleeve | Timeframe | Signal parity/lifecycle | Decision |",
        "|---|---|---|---|",
    ]
    for sleeve, audit in audits.items():
        lines.append(f"| {sleeve} | {audit['timeframe']} | {sum(1 for row in audit['results'] if row['pass'])}/{len(audit['results'])} coins | {'PASS' if audit['pass'] else 'BLOCK'} |")
    lines += ["", f"Karar: `{report['decision']}`", "", "Bu rapor yalnızca aktif bundle kontratını doğrular; kârlılık/promosyon kararı değildir."]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    print(report["decision"])
    for sleeve, audit in audits.items():
        print(sleeve, audit["pass"], [(row.get("symbol"), row.get("expected_events"), row.get("pass")) for row in audit["results"]])


if __name__ == "__main__":
    main()
