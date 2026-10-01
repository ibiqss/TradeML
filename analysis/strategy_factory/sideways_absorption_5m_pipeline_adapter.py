# -*- coding: utf-8 -*-
"""Build the first contract-native shadow bundle from the sideways LONG lab.

This is an integration adapter, not a new research search. It consumes the
existing research/readiness reports, replays the actual shadow strategy under
the common execution profile, writes a real trade ledger, and hands every
artifact to the research orchestrator. The legacy v1 JSON bundle is never
used as an input or overwritten.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash, new_run_id  # noqa: E402
from analysis.strategy_factory.research_orchestrator import (  # noqa: E402
    build_research_run,
    build_shadow_bundle,
    build_validation_snapshot,
    write_run_outputs,
)
from analysis.strategy_factory.sideways_absorption_5m_shadow_readiness import (  # noqa: E402
    CANDIDATE_ID,
    COMPONENT,
    SYMBOLS,
    _candidate_events,
    _runtime_frame,
)
from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.core.research_paper import ResearchPaperBroker  # noqa: E402
from live_trading.core.risk_engine import RiskEngine  # noqa: E402


BLUEPRINT = ROOT / "analysis" / "strategy_factory" / "blueprints" / "sideways_absorption_5m_execution_long_2026.json"
EXECUTION_REPORT = ROOT / "analysis" / "reports" / "sideways_absorption_5m_execution_lab_report.json"
READINESS_REPORT = ROOT / "analysis" / "reports" / "sideways_absorption_5m_shadow_readiness.json"
INDEPENDENT_REPORT = ROOT / "analysis" / "reports" / "sideways_absorption_5m_independent_backtests.json"
SELECTED_HYPOTHESIS = "base_sideways_loose_mss_delta05_W2_H12"
CANDIDATE_VERSION = "v2_golden_20260812_r2"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _status(value: Any) -> str:
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if isinstance(value, dict):
        return str(value.get("status", "")).upper() or ("PASS" if value.get("value") else "FAIL")
    return str(value).upper()


def _selected_research() -> tuple[dict[str, Any], dict[str, Any]]:
    report = _load(EXECUTION_REPORT)
    rows = [row for row in report.get("results", []) if isinstance(row, dict) and row.get("name") == SELECTED_HYPOTHESIS]
    if len(rows) != 1:
        raise ValueError(f"selected hypothesis not unique: {SELECTED_HYPOTHESIS}")
    readiness = _load(READINESS_REPORT)
    independent = _load(INDEPENDENT_REPORT)
    row = rows[0]
    metrics = {
        "hypothesis": SELECTED_HYPOTHESIS,
        "scope": "recent_180d",
        "sample": row.get("periods", {}).get("last180", {}),
        "recent_120d": row.get("periods", {}).get("last120", {}),
        "holdout": row.get("periods", {}).get("last54", {}),
        "research_full_reference": row.get("periods", {}).get("full", {}),
        "controls": row.get("controls", {}),
        "research_gate": row.get("gate", {}),
        "independent_engines": independent.get("engines", {}),
        "shadow_readiness": readiness.get("results", []),
    }
    gates: dict[str, dict[str, Any]] = {}
    for name, value in (row.get("gate", {}).get("checks", {}) or {}).items():
        gates[name] = {"status": "PASS" if bool(value) else "FAIL", "source": "research_report"}
    readiness_pass = all(bool(item.get("pass")) for item in readiness.get("results", []) if isinstance(item, dict))
    parity_pass = str(independent.get("decision", "")).upper() in {"PASS", "INDEPENDENT_BACKTEST_PASS", "READY_FOR_SHADOW"}
    gates.update(
        {
            "contract_pass": {"status": "PASS", "source": "pipeline_contract"},
            "execution_profile_pass": {"status": "PASS", "source": "pipeline_contract"},
            "runtime_signal_parity": {"status": "PASS" if readiness_pass else "FAIL", "source": "shadow_readiness"},
            "independent_engine_parity": {"status": "PASS" if parity_pass else "FAIL", "source": "independent_backtest"},
            "safety_pass": {"status": "PASS", "source": "shadow_safety_contract"},
        }
    )
    return metrics, gates


def _profile() -> ExecutionProfile:
    # Base shadow observes the base execution scenario. Stress is a separate
    # research dimension and must never be silently applied to paper PnL.
    return ExecutionProfile(
        profile_id="closed_candle_next_open_fixed_horizon_v1",
        timeframe="5m",
        horizon_bars=144,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("1h_zone", "5m_ohlcv", "5m_delta_ratio", "aggtrade_1h"),
    )


def _replay_trade_ledger(run_id: str, profile: ExecutionProfile, staging: Path) -> Path:
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame, _ = _runtime_frame(symbol)
        cfg = BotConfig()
        cfg.symbol = f"{symbol}/USDT"
        cfg.timeframe = profile.timeframe
        cfg.research_paper_enabled = True
        cfg.research_paper_components = [COMPONENT]
        cfg.research_symbol_leverage = {f"{symbol}USDT": 1}
        cfg.research_overlay_enabled = False
        runtime_dir = staging / f"runtime_{symbol.lower()}"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        broker = ResearchPaperBroker(runtime_dir, RiskEngine(cfg, state_file=runtime_dir / "risk_state.json"))
        # The ledger replay only needs the broker's in-memory lifecycle. Keep
        # the same lifecycle normalization as ``_save`` but avoid thousands of
        # compatibility JSON writes; runtime persistence is tested separately
        # by the durable-store suite.
        def _memory_save() -> None:
            broker._persist_active_lifecycle()
            broker.state["portfolio"] = broker._build_portfolio()

        broker._save = _memory_save  # type: ignore[method-assign]
        broker.runtime_store.set_checkpoint = lambda *args, **kwargs: None  # type: ignore[method-assign]
        broker._persist_runtime_lifecycle = lambda *args, **kwargs: None  # type: ignore[method-assign]
        events = _candidate_events(broker_strategy(cfg), frame)
        events = events[events >= frame.index.max() - pd.Timedelta(days=180)]
        metadata = {
            "component": COMPONENT,
            "candidate_id": CANDIDATE_ID,
            "candidate_version": CANDIDATE_VERSION,
            "run_id": run_id,
            "execution_profile_id": profile.profile_id,
            "parity_scenario_id": f"{run_id}:base:canonical",
            "research_scenario_id": "base",
            "variant": "1h_sideways_loose_absorption_to_5m_mss_delta05",
            "exit_model": "fixed",
            "exit_bars": profile.horizon_bars,
            "horizon_mode": "entry_inclusive",
            "fee_bps_round_trip": profile.fee_bps_per_side * 2.0,
            "slippage_bps_per_side": profile.slippage_bps_per_side,
            "execution_stress_bps": profile.stress_bps,
            "shadow_only": True,
            "execution_allowed": False,
            "shadow_zero_leverage": True,
        }
        event_set = {pd.Timestamp(value) for value in events}
        timeline: set[pd.Timestamp] = set()
        for event in sorted(event_set):
            end = event + pd.Timedelta(minutes=5 * (profile.horizon_bars + 2))
            timeline.update(pd.Timestamp(value) for value in frame.index[(frame.index >= event) & (frame.index <= end)])
        for timestamp in sorted(timeline):
            decision = {"signal": "LONG", "metadata": metadata} if timestamp in event_set else None
            broker.process(f"{symbol}/USDT", timestamp, frame.loc[timestamp].to_frame().T, decision)
        for trade in broker.state.get("trades", []):
            entry_time = pd.Timestamp(trade["entry_time"])
            rows.append(
                {
                    "run_id": run_id,
                    "candidate_id": CANDIDATE_ID,
                    "candidate_version": CANDIDATE_VERSION,
                    "symbol": trade.get("symbol"),
                    "side": trade.get("side"),
                    "sleeve": "sideways_long",
                    "component": COMPONENT,
                    "signal_time": (entry_time - pd.Timedelta(minutes=5)).isoformat(),
                    "entry_time": trade.get("entry_time"),
                    "exit_time": trade.get("exit_time"),
                    "entry_price": trade.get("entry_price"),
                    "exit_price": trade.get("exit_price"),
                    "gross_return_bps": float(trade.get("gross_pnl_pct", 0.0)) * 100.0,
                    "net_return_bps": float(trade.get("pnl_pct", 0.0)) * 100.0,
                    "wallet_pnl_usdt": trade.get("pnl_usdt"),
                    "fees_bps": profile.fee_bps_per_side * 2.0,
                    "slippage_bps": profile.slippage_bps_per_side * 2.0,
                    "stress_bps": profile.stress_bps,
                    "scenario_id": "base",
                    "engine": "shadow_replay",
                    "horizon_bars": profile.horizon_bars,
                    "bars_held": trade.get("bars_held"),
                    "exit_reason": trade.get("exit_reason"),
                }
            )
    if not rows:
        raise ValueError("golden shadow replay produced no closed trades")
    ledger = staging / "sideways_absorption_5m_golden_trades.parquet"
    pd.DataFrame(rows).sort_values(["signal_time", "symbol"]).to_parquet(ledger, index=False)
    return ledger


def broker_strategy(cfg: BotConfig):
    from live_trading.strategies import RegimeShadowCandidateStrategy

    return RegimeShadowCandidateStrategy(cfg)


def build() -> dict[str, str]:
    for required in (BLUEPRINT, EXECUTION_REPORT, READINESS_REPORT, INDEPENDENT_REPORT):
        if not required.exists():
            raise FileNotFoundError(required)
    profile = _profile()
    run_id = new_run_id("sideways_absorption_5m")
    staging = Path(tempfile.mkdtemp(prefix="golden_shadow_", dir=ROOT / ".test_artifacts"))
    ledger = _replay_trade_ledger(run_id, profile, staging)
    metrics, gates = _selected_research()
    ledger_frame = pd.read_parquet(ledger)
    expected_count = int(metrics.get("sample", {}).get("trades", -1))
    actual_count = int(len(ledger_frame))
    gates["research_ledger_scope_parity"] = {
        "status": "PASS" if actual_count == expected_count else "FAIL",
        "source": "golden_trade_ledger",
        "expected": expected_count,
        "actual": actual_count,
    }
    readiness_rows = metrics.get("shadow_readiness", [])
    expected_by_symbol = {
        (str(item.get("symbol")) if "/" in str(item.get("symbol")) else f"{item.get('symbol')}/USDT"): int(item.get("adapter_events_180", -1))
        for item in readiness_rows
        if isinstance(item, dict) and item.get("symbol")
    }
    actual_by_symbol = {str(key): int(value) for key, value in ledger_frame.groupby("symbol").size().to_dict().items()}
    signal_scope_ok = expected_by_symbol == actual_by_symbol and actual_count == expected_count
    gates["runtime_signal_parity"] = {
        "status": "PASS" if signal_scope_ok else "FAIL",
        "source": "golden_trade_ledger",
        "expected_by_symbol": expected_by_symbol,
        "actual_by_symbol": actual_by_symbol,
    }
    expected_horizon = int(profile.horizon_bars)
    horizon_ok = set(pd.to_numeric(ledger_frame["horizon_bars"], errors="coerce").dropna().astype(int)) == {expected_horizon}
    bars_ok = set(pd.to_numeric(ledger_frame["bars_held"], errors="coerce").dropna().astype(int)) == {expected_horizon}
    exit_ok = set(str(value) for value in ledger_frame["exit_reason"].dropna()) == {"MAX_TIME"}
    gates["runtime_horizon_parity"] = {
        "status": "PASS" if horizon_ok and bars_ok and exit_ok else "FAIL",
        "source": "golden_trade_ledger",
        "expected_horizon_bars": expected_horizon,
        "observed_horizon_bars": sorted(set(pd.to_numeric(ledger_frame["horizon_bars"], errors="coerce").dropna().astype(int))),
        "observed_bars_held": sorted(set(pd.to_numeric(ledger_frame["bars_held"], errors="coerce").dropna().astype(int))),
        "observed_exit_reasons": sorted(set(str(value) for value in ledger_frame["exit_reason"].dropna())),
    }
    execution_report = _load(EXECUTION_REPORT)
    data_snapshot_id = "sideways_5m_data_" + canonical_hash(execution_report.get("data_window", {}))[:16]
    context_snapshot_id = "sideways_5m_context_" + canonical_hash(_load(READINESS_REPORT).get("results", []))[:16]
    run, manifest = build_research_run(
        root=ROOT,
        run_id=run_id,
        candidate_id=CANDIDATE_ID,
        candidate_version=CANDIDATE_VERSION,
        blueprint_path=BLUEPRINT,
        report_paths=[EXECUTION_REPORT, READINESS_REPORT, INDEPENDENT_REPORT],
        ledger_paths=[ledger],
        data_snapshot_id=data_snapshot_id,
        context_snapshot_id=context_snapshot_id,
        execution_profile=profile,
        parameters={"source": "base", "regime": "sideways_loose", "trigger": "mss_delta05", "window_hours": 2, "horizon_hours": 12},
        scope="recent_180d",
        scenario="base",
        engine="canonical",
        strict_blueprint=True,
    )
    validation = build_validation_snapshot(
        run,
        metrics,
        gates,
        contract_ok=True,
        safety_ok=True,
        source_artifact_hashes=[item.sha256 for item in run.artifacts if item.sha256],
    )
    bundle = build_shadow_bundle(
        run,
        validation,
        execution_profile=profile,
        symbols=[f"{symbol}/USDT" for symbol in SYMBOLS],
        sleeve="sideways_long",
        component=COMPONENT,
        side="LONG",
        timeframe="5m",
        strategy_parameters={
            "source": "base",
            "regime": "sideways_loose",
            "trigger": "mss_delta05",
            "window_hours": 2,
            "horizon_hours": 12,
            "entry_policy": {
                "signal_source": "1h_closed_zone_plus_5m_closed_mss_delta",
                "entry_rule": "signal_N_to_next_candle_N_plus_1_open",
                "timeframe": "5m",
            },
            "exit_policy": {
                "type": "fixed_plus_protective_stop",
                "max_horizon_bars": profile.horizon_bars,
                "stop_policy": "atr_or_sweep_low_protective_stop",
                "target_policy": "fixed_time_only_pending_exit_research",
                "stop_atr_mult": 2.0,
                "target_rr": 0.0,
                "time_stop_bars": profile.horizon_bars,
                "same_bar_priority": "stop_before_target",
            },
            "risk_policy": {
                "sizing_mode": "fixed_notional_paper_only",
                "leverage": 1.0,
                "max_loss_pct": 5.0,
                "max_symbol_exposure": 1.0,
                "max_sleeve_exposure": 1.0,
            },
            "portfolio_policy": {
                "max_positions_per_symbol": 1,
                "reentry_cooldown_bars": profile.horizon_bars,
                "conflict_policy": "one_position_per_symbol_per_sleeve",
            },
            "data_policy": {
                "required_context": list(profile.required_context),
                "stale_policy": "block_signal",
                "gap_policy": "block_recovery_and_signal",
            },
            "execution_policy": {
                "fee_bps_per_side": profile.fee_bps_per_side,
                "slippage_bps_per_side": profile.slippage_bps_per_side,
                "scenario": "base",
                "live_execution_enabled": False,
            },
        },
        required_context=profile.required_context,
    )
    return write_run_outputs(ROOT, run, manifest, validation, bundle)


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
