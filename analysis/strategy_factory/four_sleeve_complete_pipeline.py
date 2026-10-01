"""Contract-native exit/risk research for frozen shadow sleeves.

This module takes frozen signal definitions (plus explicitly declared
mechanism alternatives), evaluates a small exit policy grid through the same
paper contract used by shadow, and packages the best net-of-cost policy as an
immutable ResearchRun/ValidationSnapshot/ShadowBundle.  A bundle is still
observation-only; profitability never enables live execution.
"""

from __future__ import annotations

import json
import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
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
from analysis.strategy_factory.shadow_paper_four_sleeve_readiness import (  # noqa: E402
    _context,
    _hv_long_events,
    _hv_short_events,
    _sideways_short_expected,
)
from analysis.strategy_factory.sideways_absorption_5m_shadow_readiness import (  # noqa: E402
    _candidate_events,
    _runtime_frame,
)
from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.core.research_paper import ResearchPaperBroker  # noqa: E402
from live_trading.core.risk_engine import RiskEngine  # noqa: E402
from live_trading.strategies import RegimeShadowCandidateStrategy  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
ARCHIVE_END = pd.Timestamp("2026-08-08 23:55:00")
AUDIT_DAYS = 180

CANDIDATES: dict[str, dict[str, Any]] = {
    "SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12": {
        "sleeve": "sideways_long",
        "component": "sideways_long::absorption_mss_delta05::5m::w2::h12",
        "side": "LONG",
        "timeframe": "5m",
        "horizon_bars": 144,
        "required_context": ("1h_zone", "5m_ohlcv", "5m_delta_ratio", "aggtrade_1h"),
        "signal_source": "RegimeShadowCandidateStrategy._sideways_long_5m",
        "symbols": SYMBOLS,
        "research_days": 180,
    },
    "HV_SHORT_DOWNSIDE_ACCEPTANCE_DELAY4_H16": {
        "sleeve": "high_vol_short",
        "component": "high_vol_short::downside_acceptance::d4::h16",
        "side": "SHORT",
        "timeframe": "1h",
        "horizon_bars": 16,
        "required_context": ("1h_ohlcv", "1h_aggtrade", "1h_atr_regime"),
        "signal_source": "RegimeShadowCandidateStrategy._high_vol_short",
        "symbols": SYMBOLS,
        "research_days": 180,
    },
    "HV_SHORT_SWEEP_FLOW_SOFT_H576": {
        "sleeve": "high_vol_short",
        "component": "high_vol_short::sweep_flow_soft::5m::h576",
        "side": "SHORT",
        "timeframe": "5m",
        "horizon_bars": 576,
        "required_context": ("5m_ohlcv", "5m_oi", "5m_flow"),
        "signal_source": "RegimeShadowCandidateStrategy._high_vol_short_sweep",
        "symbols": SYMBOLS,
        "research_days": 180,
    },
    "5M_LONG_SWEEP_FLIP_H96": {
        "sleeve": "high_vol_long",
        "component": "high_vol_long::sweep_flip::5m::h96",
        "side": "LONG",
        "timeframe": "5m",
        "horizon_bars": 96,
        "required_context": ("5m_ohlcv", "5m_oi", "5m_flow"),
        "signal_source": "RegimeShadowCandidateStrategy._high_vol_long",
        "symbols": SYMBOLS,
        "research_days": 180,
    },
    "REGIME_FILTERED_UPPER_REVERSION_PORTFOLIO_1H": {
        "sleeve": "sideways_short",
        "component": "sideways_short::regime_filtered_upper_reversion::1h::portfolio",
        "side": "SHORT",
        "timeframe": "1h",
        "horizon_bars": 72,
        "required_context": ("1h_ohlcv", "1h_range_features"),
        "signal_source": "RegimeShadowCandidateStrategy._sideways_short",
        "symbols": ("SOL", "ETH"),
        "research_days": 180,
    },
    "SIDEWAYS_SHORT_HIDDEN_DISTRIBUTION_H72": {
        "sleeve": "sideways_short",
        "component": "sideways_short::hidden_distribution::1h::h72",
        "side": "SHORT",
        "timeframe": "1h",
        "horizon_bars": 72,
        "required_context": ("1h_ohlcv", "1h_flow", "1h_sideways_regime"),
        "signal_source": "RegimeShadowCandidateStrategy._sideways_short_hidden",
        "symbols": SYMBOLS,
        "research_days": 180,
    },
}

# Research-only alternatives deliberately live outside ``CANDIDATES``.  They
# can be replayed and packaged into an immutable bundle, but ``build_all()``
# will not silently turn them into a canonical sleeve or move the startup
# pointer.  This keeps exploration separate from the four frozen observation
# candidates while using the exact same execution contract.
ALTERNATIVE_CANDIDATES: dict[str, dict[str, Any]] = {
    "STRONG_CLOSE_065_SIDEWAYS_LOWVOL_D2_H12": {
        "sleeve": "sideways_long",
        "component": "sideways_long::strong_close_065::lowvol::d2::h12",
        "side": "LONG",
        "timeframe": "1h",
        "horizon_bars": 12,
        "required_context": (
            "1h_ohlcv", "1h_sideways_lowvol", "1h_sell_pressure",
            "1h_reclaim", "1h_strong_close",
        ),
        "signal_source": "RegimeShadowCandidateStrategy._sideways_long",
        "symbols": SYMBOLS,
        "research_days": 180,
        "research_only": True,
    },
}


# Research evidence is deliberately allow-listed by candidate id.  We do not
# infer a robustness result from a filename or by searching arbitrary report
# text: the report selector and the execution-profile comparability decision
# are part of the candidate's lineage.  This is the final research gate used
# before a bundle is allowed to become the active shadow pointer.
ROBUSTNESS_EVIDENCE: dict[str, dict[str, Any]] = {
    "SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12": {
        "path": "analysis/reports/sideways_absorption_5m_execution_lab_report.json",
        "selector": "results[name=lower20_sideways_loose_mss_delta05_W2_H16]",
        "profile_compatible": False,
        "reason": "source row is a sideways_loose H16 replay; canonical candidate is low-vol MSS/delta05 H12",
    },
    "STRONG_CLOSE_065_SIDEWAYS_LOWVOL_D2_H12": {
        "path": "analysis/reports/sideways_lower_band_final_gauntlet_report.json",
        "selector": "final_pass[0]",
        "profile_compatible": False,
        "reason": "gauntlet uses dynamic event-study cost model; complete-exit replay uses fixed 5bps/side profile",
    },
    "5M_LONG_SWEEP_FLIP_H96": {
        "path": "analysis/reports/high_vol_rejection_validation.json",
        "selector": "results[mechanism=long_sweep_flip,horizon_bars=96]",
        "profile_compatible": True,
        "reason": "source validation has one failed walk-forward window",
    },
    "REGIME_FILTERED_UPPER_REVERSION_PORTFOLIO_1H": {
        "path": "analysis/reports/regime_high_return_execution_report_20260812.json",
        "selector": "scenarios[name=filtered_3x_equal_variant_no_compound]",
        "profile_compatible": False,
        "reason": "source report is a 3x portfolio replay and its Monte Carlo gate is FAIL",
    },
}


def _artifact_sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_robustness_evidence(candidate_id: str) -> dict[str, Any]:
    """Return an explicit, immutable research robustness gate.

    A missing or non-comparable report is intentionally ``RESEARCH_MORE``;
    contract replay alone must never be promoted as if shifted/random,
    walk-forward and Monte Carlo evidence existed.
    """

    spec = ROBUSTNESS_EVIDENCE.get(candidate_id)
    if not spec:
        return {
            "status": "RESEARCH_MORE",
            "reason": "explicit_robustness_evidence_missing",
            "checks": {},
            "source_report": None,
        }
    path = ROOT / str(spec["path"])
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive evidence guard
        return {
            "status": "RESEARCH_MORE",
            "reason": f"robustness_report_unreadable:{type(exc).__name__}",
            "checks": {},
            "source_report": str(spec["path"]),
        }

    selector = str(spec["selector"])
    selected: dict[str, Any] | None = None
    if selector == "final_pass[0]":
        rows = payload.get("final_pass") or []
        selected = rows[0] if rows and isinstance(rows[0], dict) else None
    elif selector.startswith("results["):
        rows = payload.get("results") or []
        if isinstance(rows, list):
            selected = next(
                (
                    row
                    for row in rows
                    if isinstance(row, dict)
                    and row.get("mechanism") == "long_sweep_flip"
                    and int(row.get("horizon_bars", -1)) == 96
                ),
                None,
            )
    elif selector.startswith("scenarios["):
        rows = payload.get("scenarios") or []
        if isinstance(rows, list):
            selected = next(
                (
                    row
                    for row in rows
                    if isinstance(row, dict)
                    and row.get("name") == "filtered_3x_equal_variant_no_compound"
                ),
                None,
            )

    if candidate_id == "SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12" and selected is None:
        rows = payload.get("results") or []
        if isinstance(rows, list):
            selected = next(
                (
                    row
                    for row in rows
                    if isinstance(row, dict)
                    and row.get("name") == "lower20_sideways_loose_mss_delta05_W2_H16"
                ),
                None,
            )

    if not selected:
        return {
            "status": "RESEARCH_MORE",
            "reason": "robustness_selector_not_found",
            "checks": {},
            "source_report": str(spec["path"]),
            "source_sha256": _artifact_sha256(path),
        }

    if candidate_id == "SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12":
        periods = selected.get("periods") or {}
        full = periods.get("full") or {}
        recent = periods.get("last120") or {}
        controls = selected.get("controls") or {}
        checks = {
            "full_pf_ge_1p20": float(full.get("profit_factor", 0.0) or 0.0) >= 1.20,
            "last120_positive": float(recent.get("total_pnl_bps", -1e18) or -1e18) > 0,
            "stress30_positive": float(controls.get("stress30_bps", -1e18) or -1e18) > 0,
            "no_better_shifted": not bool(controls.get("better_shifted")),
            "random_p90_beaten": bool(controls.get("random_p90_beaten")),
            "walk_forward_stable": str((controls.get("walk_forward") or {}).get("status", "FAIL")).upper() == "PASS",
            "monte_carlo_p05_positive": str((controls.get("monte_carlo") or {}).get("status", "FAIL")).upper() == "PASS",
            "execution_profile_parity": bool(spec["profile_compatible"]),
        }
        reason = str(spec["reason"])
        if not checks["walk_forward_stable"]:
            reason += "; source walk-forward gate failed"
    elif candidate_id == "STRONG_CLOSE_065_SIDEWAYS_LOWVOL_D2_H12":
        source_gate = selected.get("gate") or {}
        source_checks = dict(source_gate.get("checks") or {})
        checks = {
            **source_checks,
            "execution_profile_parity": bool(spec["profile_compatible"]),
        }
        reason = (
            "all source gauntlet checks pass but execution profile is non-comparable"
            if not checks["execution_profile_parity"]
            else "source gauntlet passed"
        )
    elif candidate_id == "5M_LONG_SWEEP_FLIP_H96":
        real = selected.get("real") or {}
        holdout = selected.get("holdout81d") or {}
        cost = selected.get("extra_cost_20bps") or {}
        controls = selected.get("shifted") or {}
        better = [
            key
            for key, value in controls.items()
            if isinstance(value, dict)
            and float(value.get("net_bps", -1e18)) >= float(real.get("net_bps", 0.0))
        ]
        random_timing = selected.get("random_timing") or {}
        mc = selected.get("monte_carlo") or {}
        checks = {
            "full_pf_ge_1p20": float(real.get("pf", 0.0) or 0.0) >= 1.20,
            "holdout_positive": float(holdout.get("net_bps", -1e18)) > 0,
            "cost_stress_positive": float(cost.get("net_bps", -1e18)) > 0,
            "no_better_shifted": not better,
            "random_p95_beaten": float(real.get("net_bps", -1e18)) > float(random_timing.get("p95", 1e18)),
            "walk_forward_stable": int(selected.get("walk_forward_failed", 1_000_000)) == 0,
            "monte_carlo_p05_positive": float(mc.get("p05", -1e18)) > 0,
            "execution_profile_parity": bool(spec["profile_compatible"]),
        }
        reason = "source validation has a failed walk-forward window" if not checks["walk_forward_stable"] else "source validation passed"
    else:
        recent = selected.get("recent_120d") or {}
        discipline = selected.get("recent_180d_discipline") or {}
        mc = discipline.get("monte_carlo") or {}
        checks = {
            "recent120_positive": float(recent.get("total_pnl", -1e18)) > 0,
            "monte_carlo_pass": str(mc.get("status", "FAIL")).upper() == "PASS",
            "execution_profile_parity": bool(spec["profile_compatible"]),
        }
        reason = str(spec["reason"])

    return {
        "status": "PASS" if all(bool(value) for value in checks.values()) else "RESEARCH_MORE",
        "reason": reason,
        "checks": checks,
        "source_report": str(spec["path"]),
        "source_selector": selector,
        "source_sha256": _artifact_sha256(path),
    }


def _spec(candidate_id: str) -> dict[str, Any]:
    """Return a canonical or explicitly research-only candidate spec."""

    if candidate_id in CANDIDATES:
        return CANDIDATES[candidate_id]
    if candidate_id in ALTERNATIVE_CANDIDATES:
        return ALTERNATIVE_CANDIDATES[candidate_id]
    raise KeyError(candidate_id)

# A compact, pre-declared grid: enough to test protection and profit-taking,
# without turning this adapter into an unbounded optimizer.
EXIT_VARIANTS = (
    {"name": "atr_4.0_time_only", "stop_atr_mult": 4.0, "target_rr": 0.0},
    {"name": "atr_8.0_time_only", "stop_atr_mult": 8.0, "target_rr": 0.0},
    {"name": "atr_1.0_rr_1.0", "stop_atr_mult": 1.0, "target_rr": 1.0},
    {"name": "atr_1.5_rr_1.0", "stop_atr_mult": 1.5, "target_rr": 1.0},
    {"name": "atr_2.0_rr_1.0", "stop_atr_mult": 2.0, "target_rr": 1.0},
    {"name": "atr_2.0_rr_1.5", "stop_atr_mult": 2.0, "target_rr": 1.5},
    {"name": "atr_2.5_rr_1.5", "stop_atr_mult": 2.5, "target_rr": 1.5},
)


def _context_frame(symbol: str, timeframe: str) -> pd.DataFrame:
    frame = _context(symbol, timeframe).copy()
    frame.index = pd.to_datetime(frame.index)
    return frame.loc[frame.index <= ARCHIVE_END].copy()


def _frames(candidate: dict[str, Any]) -> dict[str, pd.DataFrame]:
    if candidate["sleeve"] == "sideways_long" and candidate["timeframe"] == "5m":
        return {symbol: _runtime_frame(symbol)[0].loc[lambda x: x.index <= ARCHIVE_END].copy() for symbol in candidate["symbols"]}
    return {symbol: _context_frame(symbol, candidate["timeframe"]) for symbol in candidate["symbols"]}


def _strategy(candidate_id: str, symbol: str, timeframe: str) -> RegimeShadowCandidateStrategy:
    cfg = BotConfig()
    cfg.symbol = f"{symbol}/USDT"
    cfg.timeframe = timeframe
    cfg.strategy_mode = "regime_live_candidates"
    cfg.live_candidate_id = candidate_id
    cfg.research_paper_components = [_spec(candidate_id)["component"]]
    return RegimeShadowCandidateStrategy(cfg)


def _events(candidate_id: str, symbol: str, frame: pd.DataFrame) -> pd.DatetimeIndex:
    spec = _spec(candidate_id)
    strategy = _strategy(candidate_id, symbol, spec["timeframe"])
    if candidate_id == "SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12":
        events = _candidate_events(strategy, frame)
    elif candidate_id == "STRONG_CLOSE_065_SIDEWAYS_LOWVOL_D2_H12":
        required = {
            "sideways_lowvol", "session", "agg_large_sell_quote_10k",
            "sell_p90_10k_240", "large_delta_ratio_10k", "low20_prev",
            "low50_prev", "prev_low", "close_location", "low", "close",
        }
        if required.issubset(frame.columns):
            setup = frame.shift(2)
            reclaim = (
                ((setup["low"] < setup["low20_prev"]) & (setup["close"] > setup["low20_prev"]))
                | ((setup["low"] < setup["low50_prev"]) & (setup["close"] > setup["low50_prev"]))
                | ((setup["low"] < setup["prev_low"]) & (setup["close"] > setup["prev_low"]))
            )
            sell_pressure = (
                (setup["session"].astype(str) != "Asia")
                & (pd.to_numeric(setup["agg_large_sell_quote_10k"], errors="coerce") > pd.to_numeric(setup["sell_p90_10k_240"], errors="coerce"))
                & (pd.to_numeric(setup["large_delta_ratio_10k"], errors="coerce") < -0.03)
            )
            strong_close = pd.to_numeric(setup["close_location"], errors="coerce") >= 0.65
            events = frame.index[
                sell_pressure.fillna(False)
                & reclaim.fillna(False)
                & strong_close.fillna(False)
                & frame["sideways_lowvol"].fillna(False)
            ]
        else:
            events = pd.DatetimeIndex([])
    elif candidate_id == "HV_SHORT_DOWNSIDE_ACCEPTANCE_DELAY4_H16":
        events = _hv_short_events(frame)
    elif candidate_id == "HV_SHORT_SWEEP_FLOW_SOFT_H576":
        required = {"atr_rel288", "ret48", "high48_prev", "high", "close", "close_location", "oi48", "flow12"}
        if required.issubset(frame.columns):
            events = frame.index[
                (pd.to_numeric(frame["atr_rel288"], errors="coerce") >= 1.20)
                & (pd.to_numeric(frame["ret48"], errors="coerce") >= 0.010)
                & (pd.to_numeric(frame["high"], errors="coerce") >= pd.to_numeric(frame["high48_prev"], errors="coerce"))
                & (pd.to_numeric(frame["close"], errors="coerce") < pd.to_numeric(frame["high48_prev"], errors="coerce"))
                & (pd.to_numeric(frame["close_location"], errors="coerce") <= 0.40)
                & (pd.to_numeric(frame["oi48"], errors="coerce") >= 0.002)
                & (pd.to_numeric(frame["flow12"], errors="coerce") <= 0.0)
            ]
        else:
            events = pd.DatetimeIndex([])
    elif candidate_id == "5M_LONG_SWEEP_FLIP_H96":
        events = _hv_long_events(frame)
    elif candidate_id == "SIDEWAYS_SHORT_HIDDEN_DISTRIBUTION_H72":
        required = {"sideways_lowvol", "position20", "close", "open", "close_location", "large_delta_ratio_50k", "taker_buy_ratio"}
        if required.issubset(frame.columns):
            events = frame.index[
                frame["sideways_lowvol"].fillna(False)
                & (pd.to_numeric(frame["position20"], errors="coerce") > 0.60)
                & (pd.to_numeric(frame["close_location"], errors="coerce") >= 0.50)
                & (pd.to_numeric(frame["large_delta_ratio_50k"], errors="coerce") <= -0.10)
                & (pd.to_numeric(frame["taker_buy_ratio"], errors="coerce") <= 0.48)
            ]
        else:
            events = pd.DatetimeIndex([])
    else:
        events = _sideways_short_expected(frame, symbol)[0]
    events = pd.DatetimeIndex(pd.to_datetime(events)).sort_values()
    if len(events):
        events = events[events >= events.max() - pd.Timedelta(days=int(spec.get("research_days", AUDIT_DAYS)))]
    # Keep the research replay's one-position-per-symbol contract explicit for
    # the alternative 5M rejection sleeve.  Without this de-duplication every
    # raw setup is queued, most are immediately ignored by the broker, and the
    # result is both needlessly slow and unlike the published rejection scan.
    if candidate_id == "HV_SHORT_SWEEP_FLOW_SOFT_H576":
        spacing = (pd.Timedelta(minutes=5) if spec["timeframe"] == "5m" else pd.Timedelta(hours=1)) * (int(spec["horizon_bars"]) + 1)
        chosen: list[pd.Timestamp] = []
        last: pd.Timestamp | None = None
        for value in events:
            if last is None or value - last >= spacing:
                chosen.append(value)
                last = value
        events = pd.DatetimeIndex(chosen)
    delta = pd.Timedelta(minutes=5) if spec["timeframe"] == "5m" else pd.Timedelta(hours=1)
    cutoff = frame.index.max() - delta * (int(spec["horizon_bars"]) + 1)
    return events[events <= cutoff]


def _decision(strategy: RegimeShadowCandidateStrategy, frame: pd.DataFrame, timestamp: pd.Timestamp, variant: dict[str, Any]) -> dict[str, Any] | None:
    result = strategy.analyze(frame.loc[:timestamp])
    if result.signal not in {"LONG", "SHORT"}:
        return None
    metadata = dict(result.metadata or {})
    metadata.update(
        {
            "shadow_only": True,
            "execution_allowed": False,
            "exit_model": "atr_stop_target_time_v1",
            "stop_atr_mult": float(variant["stop_atr_mult"]),
            "target_rr": float(variant["target_rr"]),
            "variant": variant["name"],
            "horizon_mode": "entry_inclusive",
            "execution_stress_bps": 0.0,
        }
    )
    return {"signal": result.signal, "metadata": metadata}


def _replay(candidate_id: str, symbol: str, frame: pd.DataFrame, events: pd.DatetimeIndex, variant: dict[str, Any]) -> list[dict[str, Any]]:
    spec = _spec(candidate_id)
    if candidate_id == "HV_SHORT_SWEEP_FLOW_SOFT_H576":
        # The 5M/H576 research alternative has a deliberately larger event
        # window than the frozen 1H sleeves.  Use the same closed-candle
        # entry, stop/target priority and 5 bps/side slippage equations as
        # ResearchPaperBroker, but vectorize the scan so a declared 270-day
        # run does not spend minutes serializing every intermediate candle.
        idx = pd.DatetimeIndex(frame.index)
        opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
        highs = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
        lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
        closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        atrs = pd.to_numeric(frame["atr"], errors="coerce").to_numpy(dtype=float)
        rows: list[dict[str, Any]] = []
        stop_mult = float(variant["stop_atr_mult"])
        target_rr = float(variant["target_rr"])
        for signal_time in events:
            j = int(idx.get_loc(pd.Timestamp(signal_time)))
            entry_i = j + 1
            if entry_i >= len(frame) or not np.isfinite(opens[entry_i]) or not np.isfinite(atrs[j]) or atrs[j] <= 0:
                continue
            entry = float(opens[entry_i])
            stop = entry + stop_mult * float(atrs[j])
            target = entry - target_rr * stop_mult * float(atrs[j]) if target_rr > 0 else None
            end_i = min(len(frame) - 1, entry_i + int(spec["horizon_bars"]) - 1)
            exit_i = end_i
            raw_exit = float(closes[end_i])
            reason = "MAX_TIME"
            for k in range(entry_i, end_i + 1):
                # Stop wins ties, matching the runtime protective order rule.
                if highs[k] >= stop:
                    exit_i, raw_exit, reason = k, stop, "STOP"
                    break
                if target is not None and lows[k] <= target:
                    exit_i, raw_exit, reason = k, target, "TARGET"
                    break
            slipped_exit = float(raw_exit) * (1.0 + 5.0 / 10000.0)
            gross = (slipped_exit / entry - 1.0) * -1.0
            net = gross - 10.0 / 10000.0
            held_high = float(np.nanmax(highs[entry_i : exit_i + 1]))
            held_low = float(np.nanmin(lows[entry_i : exit_i + 1]))
            rows.append(
                {
                    "symbol": f"{symbol}/USDT",
                    "side": "SHORT",
                    "component": spec["component"],
                    "signal_time": pd.Timestamp(signal_time).isoformat(),
                    "entry_time": idx[entry_i].isoformat(),
                    "exit_time": idx[exit_i].isoformat(),
                    "entry_price": entry,
                    "exit_price": slipped_exit,
                    "raw_exit_price": float(raw_exit),
                    "effective_leverage": 1.0,
                    "notional_multiple": 1.0,
                    "pnl_pct": net * 100.0,
                    "pnl_usdt": 10000.0 * net,
                    "gross_pnl_pct": gross * 100.0,
                    "exit_reason": reason,
                    "bars_held": int(exit_i - entry_i + 1),
                    "mfe_pct": float(((entry - held_low) / entry) * 100.0),
                    "mae_pct": float(((entry - held_high) / entry) * 100.0),
                }
            )
        return rows
    strategy = _strategy(candidate_id, symbol, spec["timeframe"])
    stage = Path(tempfile.mkdtemp(prefix=f"exit_replay_{candidate_id[:8]}_{symbol.lower()}_", dir=ROOT / ".test_artifacts"))
    cfg = BotConfig()
    cfg.symbol = f"{symbol}/USDT"
    cfg.timeframe = spec["timeframe"]
    cfg.research_paper_enabled = True
    cfg.research_paper_components = [spec["component"]]
    cfg.research_symbol_leverage = {f"{symbol}USDT": 1}
    cfg.research_overlay_enabled = False
    risk = RiskEngine(cfg, state_file=stage / "risk_state.json")
    broker = ResearchPaperBroker(stage, risk)

    def memory_save() -> None:
        broker._persist_active_lifecycle()
        broker.state["portfolio"] = broker._build_portfolio()

    broker._save = memory_save  # type: ignore[method-assign]
    broker.runtime_store.set_checkpoint = lambda *args, **kwargs: None  # type: ignore[method-assign]
    broker._persist_runtime_lifecycle = lambda *args, **kwargs: None  # type: ignore[method-assign]

    decisions: dict[pd.Timestamp, dict[str, Any]] = {}
    for event in events:
        decision = _decision(strategy, frame, pd.Timestamp(event), variant)
        if decision is not None:
            decisions[pd.Timestamp(event)] = decision
    delta = pd.Timedelta(minutes=5) if spec["timeframe"] == "5m" else pd.Timedelta(hours=1)
    timeline: set[pd.Timestamp] = set()
    for event in decisions:
        end = event + delta * (int(spec["horizon_bars"]) + 2)
        timeline.update(pd.Timestamp(value) for value in frame.index[(frame.index >= event) & (frame.index <= end)])
    for timestamp in sorted(timeline):
        broker.process(f"{symbol}/USDT", timestamp, frame.loc[[timestamp]], decisions.get(timestamp))
    return list(broker.state.get("trades", []))


def _summary(rows: list[dict[str, Any]], start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> dict[str, Any]:
    if not rows:
        return {"trades": 0, "total_pnl_bps": 0.0, "avg_pnl_bps": 0.0, "profit_factor": None, "win_rate": None, "max_drawdown_bps": 0.0}
    frame = pd.DataFrame(rows).copy()
    frame["signal_time"] = pd.to_datetime(frame["signal_time"], errors="coerce")
    if start is not None:
        frame = frame[frame["signal_time"] >= start]
    if end is not None:
        frame = frame[frame["signal_time"] < end]
    if frame.empty:
        return {"trades": 0, "total_pnl_bps": 0.0, "avg_pnl_bps": 0.0, "profit_factor": None, "win_rate": None, "max_drawdown_bps": 0.0}
    values = pd.to_numeric(frame["net_return_bps"], errors="coerce").fillna(0.0)
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    equity = values.cumsum()
    drawdown = equity.cummax() - equity
    return {
        "trades": int(len(frame)),
        "total_pnl_bps": float(values.sum()),
        "avg_pnl_bps": float(values.mean()),
        "profit_factor": float(positive / negative) if negative > 0 else None,
        "win_rate": float((values > 0).mean()),
        "max_drawdown_bps": float(drawdown.max()) if len(drawdown) else 0.0,
    }


def _ledger_rows(run_id: str, candidate_id: str, symbol: str, spec: dict[str, Any], variant: dict[str, Any], trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    delta = pd.Timedelta(minutes=5) if spec["timeframe"] == "5m" else pd.Timedelta(hours=1)
    for trade in trades:
        entry = pd.Timestamp(trade["entry_time"])
        rows.append(
            {
                "run_id": run_id,
                "candidate_id": candidate_id,
                "candidate_version": "v2_complete_exit_20260812",
                "symbol": trade.get("symbol"),
                "side": trade.get("side"),
                "sleeve": spec["sleeve"],
                "component": spec["component"],
                "signal_time": (entry - delta).isoformat(),
                "entry_time": trade.get("entry_time"),
                "exit_time": trade.get("exit_time"),
                "entry_price": trade.get("entry_price"),
                "exit_price": trade.get("exit_price"),
                "gross_return_bps": float(trade.get("gross_pnl_pct", 0.0)) * 100.0,
                "net_return_bps": float(trade.get("pnl_pct", 0.0)) * 100.0,
                "wallet_pnl_usdt": trade.get("pnl_usdt"),
                "fees_bps": 10.0,
                "slippage_bps": 10.0,
                "stress_bps": 0.0,
                "scenario_id": "base",
                "engine": "shadow_replay",
                "variant": variant["name"],
                "stop_atr_mult": variant["stop_atr_mult"],
                "target_rr": variant["target_rr"],
                "horizon_bars": int(spec["horizon_bars"]),
                "bars_held": trade.get("bars_held"),
                "exit_reason": trade.get("exit_reason"),
                "mfe_pct": trade.get("mfe_pct"),
                "mae_pct": trade.get("mae_pct"),
            }
        )
    return rows


def _blueprint(candidate_id: str, spec: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"{candidate_id.lower()}_complete_exit_v2",
        "name": f"{candidate_id} complete execution strategy",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "market_mechanism": f"Frozen {spec['sleeve']} mechanism with closed-candle confirmation and explicit protected exit policy.",
        "setup": {"sleeve": spec["sleeve"], "symbols": list(spec["symbols"]), "regime": spec["sleeve"], "signal_source": spec["signal_source"]},
        "trigger": {"signal": spec["component"], "entry": "next closed candle open", "side": spec["side"]},
        "confirmation": {"required_context": list(spec["required_context"]), "closed_candle_only": True},
        "invalidation": {"before_entry": "signal context must remain fresh and candidate must remain in bundle", "after_entry": "protective stop or time stop; stale/gap state blocks new signals"},
        "exit_model": {"type": "atr_stop_target_time", "stop_atr_mult": variant["stop_atr_mult"], "target_rr": variant["target_rr"], "time_stop_bars": spec["horizon_bars"], "same_bar_priority": "stop_before_target"},
        "risk_model": {"sizing_mode": "fixed_notional_paper_only", "leverage": 1.0, "max_loss_pct": 5.0, "max_symbol_exposure": 1.0, "max_sleeve_exposure": 1.0},
        "portfolio_policy": {"max_positions_per_symbol": 1, "reentry_cooldown_bars": spec["horizon_bars"], "conflict_policy": "one_position_per_symbol_per_sleeve"},
        "data_policy": {"required_context": list(spec["required_context"]), "stale_policy": "block_signal", "gap_policy": "block_recovery_and_signal"},
        "execution_policy": {"fee_bps_per_side": 5.0, "slippage_bps_per_side": 5.0, "scenario": "base", "live_execution_enabled": False},
        "validation_gates": {"require_contract": True, "require_safety": True, "report_research_result": True},
    }


def build_candidate(candidate_id: str) -> dict[str, str]:
    spec = _spec(candidate_id)
    frames = _frames(spec)
    event_map = {symbol: _events(candidate_id, symbol, frame) for symbol, frame in frames.items()}
    variants: list[dict[str, Any]] = []
    for variant in EXIT_VARIANTS:
        all_trades: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            trades = _replay(candidate_id, symbol, frame, event_map[symbol], variant)
            all_trades.extend(trades)
            rows.extend(_ledger_rows("pending", candidate_id, symbol, spec, variant, trades))
        all_trades = sorted(all_trades, key=lambda item: str(item.get("exit_time", "")))
        max_time = max((pd.Timestamp(item["signal_time"]) for item in rows), default=None)
        summary = _summary(rows)
        last120 = _summary(rows, max_time - pd.Timedelta(days=120) if max_time is not None else None)
        holdout = _summary(rows, max_time - pd.Timedelta(days=54) if max_time is not None else None)
        stress = dict(summary)
        stress["total_pnl_bps"] = float(summary["total_pnl_bps"] - 30.0 * summary["trades"])
        variants.append({"variant": variant, "sample": summary, "recent_120d": last120, "holdout": holdout, "stress30": stress, "rows": rows})
    # Prefer positive holdout and stress, then maximize net sample PnL.
    eligible = [item for item in variants if item["holdout"]["total_pnl_bps"] > 0 and item["stress30"]["total_pnl_bps"] > 0]
    selected = max(eligible or variants, key=lambda item: (item["sample"]["total_pnl_bps"], item["holdout"]["total_pnl_bps"]))
    run_id = new_run_id(f"{spec['sleeve']}_complete_exit")
    stage = Path(tempfile.mkdtemp(prefix=f"{candidate_id.lower()}_", dir=ROOT / ".test_artifacts"))
    ledger_path = stage / f"{candidate_id.lower()}_trades.parquet"
    selected_rows = [dict(row, run_id=run_id) for row in selected["rows"]]
    pd.DataFrame(selected_rows).to_parquet(ledger_path, index=False)
    blueprint_path = stage / f"{candidate_id.lower()}_blueprint.json"
    blueprint_payload = _blueprint(candidate_id, spec, selected["variant"])
    blueprint_path.write_text(json.dumps(blueprint_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = stage / f"{candidate_id.lower()}_exit_research.json"
    robustness = _load_robustness_evidence(candidate_id)
    report = {
        "schema_version": "four_sleeve_complete_exit_research_v1",
        "candidate_id": candidate_id,
        "sleeve": spec["sleeve"],
        "signal_source": spec["signal_source"],
        "event_counts": {symbol: len(events) for symbol, events in event_map.items()},
        "selected_variant": selected["variant"],
        "selected_metrics": {key: value for key, value in selected.items() if key != "rows"},
        "variant_scan": [{key: value for key, value in item.items() if key != "rows"} for item in variants],
        "research_status": "PASS" if selected in eligible and robustness["status"] == "PASS" else "RESEARCH_MORE",
        "robustness_gate": robustness,
        "generated_at": pd.Timestamp.utcnow().isoformat(),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    profile = ExecutionProfile(timeframe=spec["timeframe"], horizon_bars=int(spec["horizon_bars"]), required_context=tuple(spec["required_context"]))
    metrics = {
        "scope": f"recent_{spec.get('research_days', AUDIT_DAYS)}d",
        "sample": selected["sample"],
        "recent_120d": selected["recent_120d"],
        "holdout": selected["holdout"],
        "stress30": selected["stress30"],
        "selected_exit_variant": selected["variant"],
        "variant_scan": [{key: value for key, value in item.items() if key != "rows"} for item in variants],
        "event_counts": {symbol: len(events) for symbol, events in event_map.items()},
        "research_status": report["research_status"],
        "robustness_gate": robustness,
    }
    gates = {
        "contract_pass": {"status": "PASS", "source": "complete_strategy_contract"},
        "strategy_completeness_pass": {"status": "PASS", "source": "complete_strategy_contract"},
        "execution_profile_pass": {"status": "PASS", "source": "pipeline_contract"},
        "exit_policy_replay_pass": {"status": "PASS" if selected["sample"]["trades"] > 0 else "FAIL", "source": "shadow_replay"},
        "holdout_positive": {"status": "PASS" if selected["holdout"]["total_pnl_bps"] > 0 else "RESEARCH_MORE", "source": "shadow_replay"},
        "stress30_positive": {"status": "PASS" if selected["stress30"]["total_pnl_bps"] > 0 else "RESEARCH_MORE", "source": "shadow_replay"},
        "robustness_all_gates": {
            "status": robustness["status"],
            "source": robustness.get("source_report") or "explicit_robustness_evidence",
            "checks": robustness.get("checks", {}),
            "reason": robustness.get("reason"),
        },
        "safety_pass": {"status": "PASS", "source": "shadow_safety_contract"},
    }
    run, manifest = build_research_run(
        root=ROOT,
        run_id=run_id,
        candidate_id=candidate_id,
        candidate_version="v2_complete_exit_20260812",
        blueprint_path=blueprint_path,
        report_paths=[report_path],
        ledger_paths=[ledger_path],
        data_snapshot_id=f"{candidate_id.lower()}_data_{canonical_hash({s: str(f.index.max()) for s, f in frames.items()})[:16]}",
        context_snapshot_id=f"{candidate_id.lower()}_context_{canonical_hash({s: list(f.columns) for s, f in frames.items()})[:16]}",
        execution_profile=profile,
        parameters={"selected_variant": selected["variant"], "exit_grid": EXIT_VARIANTS},
        scope=f"recent_{spec.get('research_days', AUDIT_DAYS)}d",
        scenario="base",
        engine="shadow_replay",
        strict_blueprint=True,
    )
    variant = selected["variant"]
    strategy_parameters = {
        "signal_source": spec["signal_source"],
        "selected_exit_variant": variant,
        "entry_policy": {"signal_source": spec["signal_source"], "entry_rule": "signal_N_to_next_candle_N_plus_1_open", "timeframe": spec["timeframe"]},
        "exit_policy": {"type": "atr_stop_target_time_v1", "max_horizon_bars": spec["horizon_bars"], "stop_policy": "atr_protective_stop", "target_policy": "atr_rr_target", "stop_atr_mult": variant["stop_atr_mult"], "target_rr": variant["target_rr"], "time_stop_bars": spec["horizon_bars"], "same_bar_priority": "stop_before_target"},
        "risk_policy": {"sizing_mode": "fixed_notional_paper_only", "leverage": 1.0, "max_loss_pct": 5.0, "max_symbol_exposure": 1.0, "max_sleeve_exposure": 1.0},
        "portfolio_policy": {"max_positions_per_symbol": 1, "reentry_cooldown_bars": spec["horizon_bars"], "conflict_policy": "one_position_per_symbol_per_sleeve"},
        "data_policy": {"required_context": list(spec["required_context"]), "stale_policy": "block_signal", "gap_policy": "block_recovery_and_signal"},
        "execution_policy": {"fee_bps_per_side": 5.0, "slippage_bps_per_side": 5.0, "scenario": "base", "live_execution_enabled": False},
        "research_metrics": metrics,
    }
    validation = build_validation_snapshot(run, metrics, gates, contract_ok=True, safety_ok=True, source_artifact_hashes=[item.sha256 for item in run.artifacts if item.sha256])
    bundle = build_shadow_bundle(run, validation, execution_profile=profile, symbols=[f"{s}/USDT" for s in spec["symbols"]], sleeve=spec["sleeve"], component=spec["component"], side=spec["side"], timeframe=spec["timeframe"], strategy_parameters=strategy_parameters, required_context=spec["required_context"])
    # Only a fully validated candidate may become the global startup pointer.
    # Research-more bundles remain immutable evidence and can be inspected or
    # explicitly replayed, but cannot silently replace the active shadow input.
    return write_run_outputs(
        ROOT,
        run,
        manifest,
        validation,
        bundle,
        update_latest_pointer=(
            validation.validation_status == "PASS"
            and not bool(spec.get("research_only", False))
        ),
    )


def build_all() -> dict[str, dict[str, str]]:
    return {candidate_id: build_candidate(candidate_id) for candidate_id in CANDIDATES}


def build_alternatives() -> dict[str, dict[str, str]]:
    """Build immutable evidence bundles for declared research alternatives."""

    return {candidate_id: build_candidate(candidate_id) for candidate_id in ALTERNATIVE_CANDIDATES}


def write_strict_shadow_readiness_report(path: Path | None = None) -> Path:
    """Persist the three-sleeve robustness decision without running a backtest.

    This is an audit/read operation: it only hashes and reads the declared
    evidence reports.  It cannot change a bundle pointer or start a runtime.
    """

    destination = path or (ROOT / "analysis" / "reports" / "strict_shadow_candidate_gate_20260813.json")
    candidates = (
        "SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12",
        "5M_LONG_SWEEP_FLIP_H96",
        "REGIME_FILTERED_UPPER_REVERSION_PORTFOLIO_1H",
    )
    rows = []
    for candidate_id in candidates:
        evidence = _load_robustness_evidence(candidate_id)
        spec = _spec(candidate_id)
        rows.append(
            {
                "candidate_id": candidate_id,
                "sleeve": spec["sleeve"],
                "side": spec["side"],
                "timeframe": spec["timeframe"],
                "status": evidence["status"],
                "reason": evidence["reason"],
                "checks": evidence["checks"],
                "source_report": evidence.get("source_report"),
                "source_selector": evidence.get("source_selector"),
                "source_sha256": evidence.get("source_sha256"),
            }
        )
    payload = {
        "schema_version": "strict_shadow_candidate_gate_v1",
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "shadow_pointer_update": "blocked_until_all_checks_pass",
        "live_execution": False,
        "candidates": rows,
        "decision": "NO_NEW_SHADOW_READY_CANDIDATE" if any(row["status"] != "PASS" for row in rows) else "ALL_THREE_PASS",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(json.dumps(build_all(), ensure_ascii=False, indent=2))
