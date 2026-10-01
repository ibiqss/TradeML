# -*- coding: utf-8 -*-
"""Backtest-reference matching for the research shadow paper broker.

The shadow runtime must answer two different questions:

* did the frozen adapter emit the same signal as the research rule?
* after a signal, did paper execution follow the backtest contract closely
  enough that a PnL difference is meaningful?

This module is intentionally read-only.  It loads the immutable research
trade ledger, never runs a backtest, and returns ``MISSING_REFERENCE`` or
``DISTRIBUTION_ONLY`` instead of inventing an exact match for out-of-sample
dates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRADE_LEDGER = ROOT / "analysis" / "reports" / "regime_high_return_execution_trades.parquet"
DEFAULT_REFERENCE_SCENARIO = "filtered_3x_equal_variant_no_compound"
DEFAULT_REFERENCE_WINDOW_DAYS = 180

_VARIANT_ALIASES = {
    "eth_upper_range_weak_close_short_delay7": "eth_upper_weak_unfiltered",
    "eth_quiet_upper_reversion_short_delay4": "eth_quiet_upper_no_europe",
    "sol_quiet_upper_reversion_short_delay1": "sol_quiet_upper_close_location_cap",
}


def _symbol_key(value: Any) -> str:
    return str(value or "").upper().replace("/", "").replace("-", "").removesuffix("USDT")


def _variant_key(value: Any) -> str:
    raw = str(value or "").strip().lower()
    return _VARIANT_ALIASES.get(raw, raw)


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.isoformat()


class ShadowParityIndex:
    """Lazy, cached view of the immutable backtest trade ledger."""

    def __init__(
        self,
        ledger_path: Path | None = None,
        *,
        reference_scenario: str | None = DEFAULT_REFERENCE_SCENARIO,
        reference_window_days: int | None = DEFAULT_REFERENCE_WINDOW_DAYS,
    ):
        self.ledger_path = Path(ledger_path) if ledger_path else DEFAULT_TRADE_LEDGER
        self.reference_scenario = reference_scenario
        self.reference_window_days = reference_window_days
        self._frame: pd.DataFrame | None = None
        self._load_error: str | None = None
        self._loaded_signature: tuple[int, int] | None = None

    def _load(self) -> pd.DataFrame:
        try:
            stat = self.ledger_path.stat()
            signature = (int(stat.st_mtime_ns), int(stat.st_size))
        except OSError:
            signature = None
        if self._frame is not None and signature == self._loaded_signature:
            return self._frame
        if not self.ledger_path.exists():
            self._frame = pd.DataFrame()
            self._load_error = "trade_ledger_missing"
            return self._frame
        try:
            frame = pd.read_parquet(self.ledger_path)
            frame = frame.copy()
            # Candidate-specific frozen ledgers use the production names
            # ``scenario_id`` and ``bars_held`` while older audit ledgers use
            # ``scenario`` and ``holding_bars``.  Normalize the aliases here
            # so parity compares the same artifact that the broker loaded,
            # without inventing a fallback ledger or changing the source.
            if "scenario" not in frame.columns and "scenario_id" in frame.columns:
                frame["scenario"] = frame["scenario_id"]
            if "holding_bars" not in frame.columns and "bars_held" in frame.columns:
                frame["holding_bars"] = frame["bars_held"]
            if "signal_time" in frame.columns:
                frame["signal_time"] = pd.to_datetime(frame["signal_time"], utc=True, errors="coerce")
            if "symbol" in frame.columns:
                frame["symbol_key"] = frame["symbol"].map(_symbol_key)
            if "variant" in frame.columns:
                frame["variant_key"] = frame["variant"].map(_variant_key)
            self._frame = frame
            self._loaded_signature = signature
        except Exception as exc:  # pragma: no cover - depends on local artifact
            self._frame = pd.DataFrame()
            self._load_error = f"trade_ledger_unreadable:{type(exc).__name__}"
        return self._frame

    @staticmethod
    def _row_payload(row: pd.Series, status: str, match_count: int) -> dict[str, Any]:
        fields = {
            "signal_time": _iso(row.get("signal_time")),
            "entry_time": _iso(row.get("entry_time")),
            "exit_time": _iso(row.get("exit_time")),
            "symbol": row.get("symbol"),
            "side": row.get("side"),
            "variant": row.get("variant"),
            "entry_price": row.get("entry_price"),
            "exit_price": row.get("exit_price"),
            "net_return_bps": row.get("net_return_bps"),
            "gross_return_bps": row.get("gross_return_bps"),
            "pnl_pct_initial": row.get("pnl_pct_initial"),
            "mfe_bps": row.get("mfe_bps"),
            "mae_bps": row.get("mae_bps"),
            "holding_bars": row.get("holding_bars", row.get("bars_held")),
            "exit_reason": row.get("exit_reason"),
            "scenario": row.get("scenario") or row.get("scenario_id"),
            "engine": row.get("engine"),
            "run_id": row.get("run_id"),
            "candidate_version": row.get("candidate_version"),
            "execution_profile_id": row.get("execution_profile_id"),
        }
        clean: dict[str, Any] = {}
        for key, value in fields.items():
            if pd.isna(value):
                clean[key] = None
            elif key in {"signal_time", "entry_time", "exit_time"}:
                clean[key] = value
            elif key == "holding_bars":
                clean[key] = int(value)
            elif isinstance(value, (int, float)):
                clean[key] = float(value)
            else:
                clean[key] = value
        clean.update({"status": status, "match_count": int(match_count)})
        return clean

    def reference_for(
        self,
        *,
        candidate_id: str,
        symbol: str,
        side: str,
        variant: str | None,
        signal_time: Any,
        exit_bars: int | None = None,
        candidate_version: str | None = None,
        scenario_id: str | None = DEFAULT_REFERENCE_SCENARIO,
        strict_lineage: bool = False,
    ) -> dict[str, Any]:
        """Return exact reference, historical distribution, or missing status."""

        frame = self._load()
        base = {
            "candidate_id": str(candidate_id or ""),
            "symbol": str(symbol or ""),
            "side": str(side or "").upper(),
            "variant": variant,
            "candidate_version": candidate_version,
            "scenario_id": scenario_id,
            "signal_time": _iso(signal_time),
            "status": "MISSING_REFERENCE",
            "match_count": 0,
            "source": str(self.ledger_path.relative_to(ROOT) if self.ledger_path.is_relative_to(ROOT) else self.ledger_path),
            "reference_scenario": self.reference_scenario,
            "reference_window_days": self.reference_window_days,
            "strict_lineage": bool(strict_lineage),
            "ledger_as_of": _iso(frame["signal_time"].max()) if not frame.empty and "signal_time" in frame.columns else None,
            "ledger_max_exit_time": _iso(pd.to_datetime(frame["exit_time"], utc=True, errors="coerce").max()) if not frame.empty and "exit_time" in frame.columns else None,
        }
        if frame.empty or "symbol_key" not in frame.columns:
            base["reason"] = self._load_error or "no_trade_ledger_rows"
            return base

        symbol_key = _symbol_key(symbol)
        variant_key = _variant_key(variant)
        selected = frame.loc[
            (frame["symbol_key"] == symbol_key)
            & (frame.get("side", pd.Series(index=frame.index)).astype(str).str.upper() == base["side"])
        ].copy()
        if strict_lineage and candidate_id:
            if "candidate_id" not in selected.columns:
                base.update({"status": "NON_COMPARABLE", "reason": "candidate_id_missing_in_ledger"})
                return base
            candidate_rows = selected.loc[selected["candidate_id"].astype(str) == str(candidate_id)]
            if candidate_rows.empty:
                base.update({"status": "NON_COMPARABLE", "reason": "candidate_id_not_found"})
                return base
            selected = candidate_rows
        if variant_key and "variant_key" in selected.columns:
            variant_rows = selected.loc[selected["variant_key"] == variant_key]
            if not variant_rows.empty:
                selected = variant_rows
        if candidate_version:
            if "candidate_version" not in selected.columns:
                base.update({"status": "NON_COMPARABLE", "reason": "candidate_version_missing_in_ledger"})
                return base
            version_rows = selected.loc[selected["candidate_version"].astype(str) == str(candidate_version)]
            if version_rows.empty:
                base.update({"status": "NON_COMPARABLE", "reason": "candidate_version_not_found"})
                return base
            selected = version_rows
        if exit_bars is not None and "holding_bars" in selected.columns:
            horizon = pd.to_numeric(selected["holding_bars"], errors="coerce")
            horizon_rows = selected.loc[horizon == int(exit_bars)]
            if not horizon_rows.empty:
                selected = horizon_rows
        if selected.empty:
            base["reason"] = "no_symbol_variant_reference"
            return base

        # The producer stores both the base portfolio replay and the extra-cost
        # stress replay in one parquet file.  They are not two independent
        # signals.  Pick the canonical no-compound replay before exact matching
        # or building a historical distribution; otherwise every trade is
        # double-counted and the stress costs dilute the research metrics.
        canonical = selected
        selected_scenario = scenario_id or self.reference_scenario
        if strict_lineage and selected_scenario and "scenario" not in selected.columns:
            base.update({"status": "NON_COMPARABLE", "reason": "scenario_column_missing_in_ledger"})
            return base
        if selected_scenario and "scenario" in selected.columns:
            scenario_rows = selected.loc[
                selected["scenario"].astype(str) == str(selected_scenario)
            ]
            if not scenario_rows.empty:
                canonical = scenario_rows
            elif str(selected_scenario) != str(self.reference_scenario):
                base.update({"status": "NON_COMPARABLE", "reason": "scenario_not_found"})
                return base
        elif selected_scenario and str(selected_scenario) != str(self.reference_scenario):
            base.update({"status": "NON_COMPARABLE", "reason": "scenario_column_missing_in_ledger"})
            return base

        requested = pd.Timestamp(signal_time)
        if requested.tzinfo is None:
            requested = requested.tz_localize("UTC")
        exact = canonical.loc[canonical["signal_time"] == requested]
        if len(exact):
            row = exact.iloc[0]
            payload = {**base, **self._row_payload(row, "EXACT_MATCH", len(exact))}
            payload["reference_signal_time"] = payload.get("signal_time")
            return payload

        distribution = canonical
        if self.reference_window_days is not None and "signal_time" in distribution.columns:
            signal_times = pd.to_datetime(distribution["signal_time"], utc=True, errors="coerce")
            anchor = signal_times.max()
            if pd.notna(anchor):
                window_start = anchor - pd.Timedelta(days=int(self.reference_window_days))
                scoped = distribution.loc[signal_times >= window_start]
                if not scoped.empty:
                    distribution = scoped

        def _summary(column: str) -> dict[str, float | None]:
            if column not in distribution.columns:
                return {"mean": None, "median": None, "p05": None, "p95": None}
            values = pd.to_numeric(distribution[column], errors="coerce").dropna()
            if values.empty:
                return {"mean": None, "median": None, "p05": None, "p95": None}
            return {
                "mean": float(values.mean()),
                "median": float(values.median()),
                "p05": float(values.quantile(0.05)),
                "p95": float(values.quantile(0.95)),
            }

        pnl = (
            pd.to_numeric(distribution["net_return_bps"], errors="coerce").dropna()
            if "net_return_bps" in distribution.columns
            else pd.Series(dtype=float)
        )
        base.update(
            {
                "status": "DISTRIBUTION_ONLY",
                "match_count": int(len(distribution)),
                "reason": "signal_time_outside_reference_ledger",
                "historical": {
                    "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
                    "net_return_bps": _summary("net_return_bps"),
                    "mfe_bps": _summary("mfe_bps"),
                    "mae_bps": _summary("mae_bps"),
                    "holding_bars": _summary("holding_bars"),
                    "reference_start": _iso(distribution["signal_time"].min()),
                    "reference_end": _iso(distribution["signal_time"].max()),
                },
            }
        )
        return base

    @staticmethod
    def compare_closed(
        reference: dict[str, Any] | None,
        *,
        actual_entry_price: float,
        actual_exit_price: float,
        actual_pnl_pct: float,
        actual_notional_multiple: float,
        actual_bars_held: int,
    ) -> dict[str, Any]:
        """Compare a closed paper trade without mixing leverage conventions."""

        ref = reference if isinstance(reference, dict) else {}
        result: dict[str, Any] = {"status": ref.get("status", "MISSING_REFERENCE")}
        expected_entry = ref.get("entry_price")
        expected_exit = ref.get("exit_price")
        expected_bps = ref.get("net_return_bps")
        if expected_entry is not None:
            result["entry_delta_bps"] = round((float(actual_entry_price) / float(expected_entry) - 1.0) * 10000.0, 4)
        else:
            result["entry_delta_bps"] = None
        if expected_exit is not None:
            result["exit_delta_bps"] = round((float(actual_exit_price) / float(expected_exit) - 1.0) * 10000.0, 4)
        else:
            result["exit_delta_bps"] = None
        if expected_bps is not None:
            # Paper PnL is a percentage of the synthetic wallet.  Convert it
            # to an unlevered return bps before comparing to the trade ledger.
            actual_bps = float(actual_pnl_pct) / max(float(actual_notional_multiple), 1e-9) * 100.0
            result["actual_net_return_bps"] = round(actual_bps, 4)
            result["expected_net_return_bps"] = round(float(expected_bps), 4)
            result["pnl_delta_bps"] = round(actual_bps - float(expected_bps), 4)
            result["sign_agreement"] = (actual_bps > 0) == (float(expected_bps) > 0)
        else:
            result.update({"actual_net_return_bps": None, "expected_net_return_bps": None, "pnl_delta_bps": None, "sign_agreement": None})
        expected_horizon = ref.get("holding_bars")
        result["horizon_delta_bars"] = int(actual_bars_held) - int(expected_horizon) if expected_horizon is not None else None
        return result
