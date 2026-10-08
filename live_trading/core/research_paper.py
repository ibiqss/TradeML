# -*- coding: utf-8 -*-
"""Paper ledger for research shadow strategies.

This is deliberately separate from order execution. It converts shadow
decisions into a persistent paper position lifecycle:

signal on closed candle -> pending entry -> next candle open fill -> fixed
horizon close -> realized PnL updates research overlay cooldown.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import copy
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from .durable_storage import atomic_json_write, load_json_recover
from .risk_engine import RiskEngine
from .shadow_parity import ShadowParityIndex
from .runtime_store import RuntimeStore
from .entry_schedule import VERSION as ENTRY_SCHEDULE_VERSION, entry_due_at
from .reference_sources import SOURCE_COMPLETION_WINDOW_SECONDS
from .shadow_bundle import (
    ROOT as SHADOW_PROJECT_ROOT,
    load_shadow_bundle,
    load_shadow_registry,
    ShadowBundleError,
    pipeline_freeze,
)


class ResearchPaperBroker:
    # Shadow uses a fixed synthetic wallet.  This is deliberately separate
    # from the primary runtime balance so paper PnL remains deterministic and
    # never implies that an exchange order was sent.
    DEFAULT_INITIAL_BALANCE_USDT = 100.0
    OBSERVED_MARK_MAX_AGE_SECONDS = 5.0

    def __init__(
        self,
        runtime_dir: Path,
        risk_engine: RiskEngine,
        state_file: Path | None = None,
        *,
        quote_observation=False,
        runtime_store=None,
        project_root: Path | None = None,
    ):
        self.quote_observation = bool(quote_observation)
        self.project_root = Path(project_root).resolve() if project_root is not None else SHADOW_PROJECT_ROOT.resolve()
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.path = Path(state_file) if state_file else self.runtime_dir / "research_paper_state.json"
        self.risk_engine = risk_engine
        # Exact reference observation uses the immutable ledger packaged with
        # each frozen candidate.  The legacy/default index remains available
        # only for the compatibility path where no exact bundle is loaded.
        self.parity_index = ShadowParityIndex()
        self.parity_indices_by_candidate: dict[str, ShadowParityIndex] = {}
        if runtime_store is not None and runtime_store.runtime_dir.resolve() != self.runtime_dir.resolve():
            raise ValueError('broker runtime store directory mismatch')
        self.runtime_store = runtime_store if runtime_store is not None else RuntimeStore(self.runtime_dir)
        self.bundle: dict[str, Any] | None = None
        # The normal four-sleeve process is registry-backed: one timeframe
        # worker can observe multiple immutable bundles.  Keep the explicit
        # single-bundle path for ``--shadow-bundle`` while resolving registry
        # bundles by their declared component at signal time.
        self.bundles_by_component: dict[str, dict[str, Any]] = {}
        self.bundle_load_error: str | None = None
        bundle_path = str(getattr(self.risk_engine.config, "research_paper_bundle_path", "") or "").strip()
        self._bundle_path_requested = bool(bundle_path)
        self._registry_path_requested = False
        reference_paths=getattr(self.risk_engine.config,"reference_bundle_paths",None)
        if reference_paths:
            if not self.quote_observation or bundle_path or not isinstance(reference_paths,list) or len(reference_paths)!=3:
                raise ValueError("exact reference observation bundle configuration required")
            expected={"LONG_FROZEN_CORE_69K","SHORT_CAUSAL_RANKER_SIDEWAYS_H96","SHORT_CAUSAL_RANKER_TRANSITION_H96"}
            seen=set()
            for path in reference_paths:
                loaded = load_shadow_bundle(
                    path,
                    require_unfrozen=False,
                    verify_manifest=True,
                    root=self.project_root,
                )
                candidate,component=loaded.get("candidate_id"),loaded.get("component")
                if candidate not in expected or candidate in seen or not component or component in self.bundles_by_component:
                    raise ValueError("reference bundle roster mismatch; legacy fallback forbidden")
                from .reference_contract import validate_raw_bundle
                validate_raw_bundle(loaded)
                seen.add(candidate)
                self.bundles_by_component[component]=loaded
                self.parity_indices_by_candidate[candidate] = self._parity_index_for_bundle(loaded)
            self._registry_path_requested=True
            # This exact roster, not the legacy/default config, owns admission.
            self.risk_engine.config.research_paper_components=sorted(self.bundles_by_component)
        elif bundle_path:
            try:
                self.bundle = load_shadow_bundle(
                    bundle_path,
                    require_unfrozen=False,
                    verify_manifest=True,
                    root=self.project_root,
                )
            except ShadowBundleError as exc:
                # Startup can inspect a paused/legacy runtime even while the
                # global pipeline freeze blocks new signals.  The next signal
                # path will remain blocked until a valid bundle is supplied.
                self.bundle = None
                self.bundle_load_error = str(exc)
        elif bool(getattr(self.risk_engine.config, "research_paper_enabled", False)):
            registry_path = str(
                getattr(
                    self.risk_engine.config,
                    "research_paper_registry_path",
                    "analysis/reports/shadow_paper_candidate_registry.json",
                )
                or ""
            ).strip()
            self._registry_path_requested = bool(registry_path)
            if registry_path:
                try:
                    entries = load_shadow_registry(
                        registry_path,
                        active_only=True,
                        root=self.project_root,
                    )
                    self.bundles_by_component = {
                        str(entry["bundle"].get("component") or entry["registry"].get("paper_component")): entry["bundle"]
                        for entry in entries
                    }
                    self.parity_indices_by_candidate = {
                        str(bundle.get("candidate_id")): self._parity_index_for_bundle(bundle)
                        for bundle in self.bundles_by_component.values()
                        if bundle.get("candidate_id")
                    }
                except ShadowBundleError as exc:
                    self.bundle_load_error = str(exc)
        if self.bundle is not None:
            if self.bundle.get("execution_profile", {}).get("schema_version") in {"registered_rule_execution_profile_v1", "registered_rule_execution_profile_v2"}:
                raise ValueError("generic funded profiles require RuleEconomicObserver conformance; legacy paper sizing/fills cannot consume them")
            candidate = str(self.bundle.get("candidate_id") or "")
            if candidate:
                self.parity_indices_by_candidate[candidate] = self._parity_index_for_bundle(self.bundle)
        if self.bundle:
            existing_run = self.runtime_store.get_run()
            requested_status = str(self.bundle.get("status") or "SHADOW_OBSERVATION_ALLOWED")
            if existing_run and existing_run.get("status") in {"SHADOW_RUNNING", "SHADOW_PAUSED", "SHADOW_EXPIRED", "NON_COMPARABLE", "LIVE_INELIGIBLE"}:
                requested_status = str(existing_run.get("status"))
            self.runtime_store.register_run(
                {
                    **self.bundle,
                    "status": requested_status,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        elif self.bundles_by_component:
            if any(b.get("execution_profile", {}).get("schema_version") in {"registered_rule_execution_profile_v1", "registered_rule_execution_profile_v2"} for b in self.bundles_by_component.values()):
                raise ValueError("generic funded profiles cannot use the legacy registry paper wallet")
            # RuntimeStore has one run row per worker.  The bundle identities
            # remain on every lifecycle/event; this row is the immutable
            # registry-level supervisor status, not a fabricated candidate.
            registry_ids = sorted(
                str(bundle.get("run_id"))
                for bundle in self.bundles_by_component.values()
                if bundle.get("run_id")
            )
            registry_run_id = "registry:" + hashlib.sha256(
                json.dumps(registry_ids, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:16]
            existing_run = self.runtime_store.get_run()
            requested_status = "SHADOW_OBSERVATION_ALLOWED"
            if existing_run and existing_run.get("status") in {
                "SHADOW_RUNNING",
                "SHADOW_PAUSED",
                "SHADOW_EXPIRED",
                "NON_COMPARABLE",
                "LIVE_INELIGIBLE",
            }:
                requested_status = str(existing_run.get("status"))
            self.runtime_store.register_run(
                {
                    "run_id": registry_run_id,
                    "candidate_id": "SHADOW_PAPER_REGISTRY",
                    "candidate_version": "registry_v2",
                    "bundle_id": "registry:" + registry_run_id.split(":", 1)[1],
                    "status": requested_status,
                    "bundles": sorted(self.bundles_by_component),
                    "started_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        self._active_lifecycle_key: str | None = None
        self.state = self._load()
        mode="OBSERVED_QUOTE_PAPER" if self.quote_observation else "REFERENCE_CANDLE_REPLAY"
        stored=self.state.get("execution_mode")
        if stored and stored!=mode and (self.state.get("lifecycles") or self.state.get("trades")):
            raise RuntimeError("RECONCILIATION_REQUIRED: execution mode changed")
        self.state["execution_mode"]=mode
        pause_marker = load_json_recover(self.runtime_dir / "pause_marker.json", {}) or {}
        if isinstance(pause_marker, dict) and pause_marker.get("status") == "OPEN_AT_PAUSE" and self.state.get("open"):
            self.state["open_status"] = "OPEN_AT_PAUSE"
            self.state["reconciliation_status"] = "RECONCILIATION_REQUIRED"
        # SQLite is the durable state source for v2.  JSON remains a readable
        # export; hydrate checkpoints when a crash happened after the SQLite
        # commit but before the compatibility JSON snapshot was replaced.
        for checkpoint in self.runtime_store.list_checkpoints():
            symbol = str(checkpoint.get("symbol") or "")
            last = checkpoint.get("last_processed_candle")
            payload = checkpoint.get("payload_json")
            try:
                payload = json.loads(payload) if isinstance(payload, str) else (payload or {})
            except json.JSONDecodeError:
                payload = {}
            checkpoint_key = payload.get("lifecycle_key") or self._symbol_key(symbol)
            if symbol and last and not self.state.setdefault("last_processed", {}).get(checkpoint_key):
                self.state["last_processed"][checkpoint_key] = last
        # Legacy state files predate the portfolio block.  Materialise the
        # derived view in memory immediately; the next lifecycle write will
        # persist it atomically.
        self.state["portfolio"] = self._build_portfolio()
        # Seed the account-level circuit-breaker from the synthetic wallet on
        # first boot.  Existing state files remain compatible.
        if self.state.get("risk_peak_equity_usdt") is None:
            self.state["risk_peak_equity_usdt"] = self._initial_balance()
        try:
            peak = float(self.state.get("risk_peak_equity_usdt") or self._initial_balance())
            current = self._current_equity_usdt()
            self.state["risk_drawdown_pct"] = (
                max(0.0, (peak - current) / peak) if peak > 0.0 else 0.0
            )
        except (TypeError, ValueError, ZeroDivisionError):
            self.state["risk_peak_equity_usdt"] = self._initial_balance()
            self.state["risk_drawdown_pct"] = 0.0
        # Persist the normalized portfolio block on startup too, so an old
        # state file immediately becomes dashboard-readable after restart.
        self._save()

    def _load(self) -> dict[str, Any]:
        # A power loss can leave only the .tmp/.bak snapshot.  Recovery keeps
        # the paper lifecycle continuous across a restart.
        data = self.runtime_store.load_paper_state()
        if data is None:
            data = load_json_recover(self.path, {}) or {}
        try:
            if not isinstance(data,dict): raise ValueError('paper state must be an object')
            for field,kind in [('trades',list),('last_processed',dict),('portfolio',dict),('lifecycles',dict),('reference_pauses',dict)]:
                if field in data and not isinstance(data[field],kind):
                    raise ValueError('invalid paper state field: '+field)
            if any(not isinstance(trade,dict) for trade in data.get('trades',[])):
                raise ValueError('invalid persisted trade')
            for key,lifecycle in data.get('lifecycles',{}).items():
                if not isinstance(lifecycle,dict): raise ValueError('invalid lifecycle')
                for field in ('pending','open'):
                    position=lifecycle.get(field)
                    if position is not None and not isinstance(position,dict): raise ValueError('invalid position')
                    if position and '::reference=' in key:
                        expected=(f"{self._symbol_key(position['symbol'])}::{position['component']}"
                                  f"::reference={position['candidate_id']}::{position['candidate_version']}")
                        attached=self._bundle_for_component(position['component'])
                        if key!=expected or (attached and self._lifecycle_key(position['symbol'],position['component'])!=key):
                            raise ValueError('noncanonical/version-drifted reference lifecycle')
            return {
                "execution_mode": data.get("execution_mode"),
                "reference_feature_state": data.get("reference_feature_state"),
                "pending": data.get("pending"),
                "open": data.get("open"),
                "trades": data.get("trades", []) if isinstance(data.get("trades", []), list) else [],
                "last_processed": data.get("last_processed", {}) if isinstance(data.get("last_processed", {}), dict) else {},
                "portfolio": data.get("portfolio", {}) if isinstance(data.get("portfolio", {}), dict) else {},
                "lifecycles": data.get("lifecycles", {}) if isinstance(data.get("lifecycles", {}), dict) else {},
                "reference_pauses": data.get("reference_pauses", {}),
                "recovery_status": data.get("recovery_status", "OK"),
                "open_status": data.get("open_status"),
                "reconciliation_status": data.get("reconciliation_status"),
                "risk_budget_breach_count": int(data.get("risk_budget_breach_count", 0) or 0),
                "risk_safety_status": data.get("risk_safety_status", "CLEAR"),
                "risk_safety_reason": data.get("risk_safety_reason"),
                "risk_peak_equity_usdt": data.get("risk_peak_equity_usdt"),
                "risk_drawdown_pct": float(data.get("risk_drawdown_pct", 0.0) or 0.0),
            }
        except Exception as exc:
            raise RuntimeError("RECONCILIATION_REQUIRED: invalid persisted paper state") from exc

    def _save(self) -> None:
        self._persist_active_lifecycle()
        self.state["portfolio"] = self._build_portfolio()
        # A synchronized reference batch runs several lifecycle phases for
        # each peer.  Those phases all share the outer SQLite transaction, so
        # serializing the complete (multi-megabyte) paper state after every
        # phase only burns CPU while providing no additional durability.  The
        # batch sets this flag and performs one final state write immediately
        # before the transaction commits.  Standalone/legacy callers retain
        # the original write-through behavior.
        if getattr(self, "_defer_state_persist", False):
            return
        payload = {
            **self.state,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.runtime_store.save_paper_state(payload)
        if not getattr(self, "_processing_transaction", False):
            atomic_json_write(self.path, payload)

    def _lifecycle_key(self, symbol: str, component: str | None = None) -> str:
        symbol_key = self._symbol_key(symbol)
        key=f"{symbol_key}::{component or 'default'}"
        bundle=self._bundle_for_component(component)
        if bundle and bundle.get("candidate_id") in {
            "LONG_FROZEN_CORE_69K", "SHORT_CAUSAL_RANKER_SIDEWAYS_H96", "SHORT_CAUSAL_RANKER_TRANSITION_H96"
        }:
            version=bundle.get("candidate_version")
            if not isinstance(version,str) or not version or "::" in version:
                raise ValueError("reference lifecycle candidate version required")
            key+=f"::reference={bundle['candidate_id']}::{version}"
        return key

    @staticmethod
    def _lifecycle_component(key):
        component=str(key).partition("::")[2]
        return component.partition("::reference=")[0] or None

    def _activate_lifecycle(self, symbol: str, component: str | None = None) -> str:
        lifecycles = self.state.setdefault("lifecycles", {})
        requested = self._lifecycle_key(symbol, component)
        # Never fall back to another component for the same coin.  That was
        # the old single-slot behaviour and silently blocked unrelated
        # sleeves.  Each symbol+sleeve owns a deterministic state machine.
        key = requested
        value = lifecycles.get(key) or {"symbol": symbol, "pending": None, "open": None}
        self.state["pending"] = value.get("pending")
        self.state["open"] = value.get("open")
        self._active_lifecycle_key = key
        return key

    def _persist_active_lifecycle(self) -> None:
        key = self._active_lifecycle_key
        if not key:
            return
        pending = self.state.get("pending")
        open_position = self.state.get("open")
        symbol = (open_position or pending or {}).get("symbol")
        if not symbol:
            symbol = key.split("::", 1)[0]
        if pending or open_position:
            self.state.setdefault("lifecycles", {})[key] = {
                "symbol": symbol,
                "pending": pending,
                "open": open_position,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        elif key in self.state.setdefault("lifecycles", {}):
            self.state["lifecycles"][key].update({"pending": None, "open": None, "updated_at": datetime.now(timezone.utc).isoformat()})

    def _persist_runtime_lifecycle(self, event_type: str, payload: dict[str, Any]) -> None:
        key = self._active_lifecycle_key
        if not key:
            return
        current = self.state.get("open") or self.state.get("pending") or {}
        component = current.get("component") or payload.get("component")
        sleeve = (str(component) if self.quote_observation else str(component or "").split("::", 1)[0]) if component else None
        event_identity = {
            "runtime_id": self.runtime_store.runtime_id,
            "lifecycle_key": key,
            "event_type": event_type,
            "event_time": payload.get("exit_time") or payload.get("entry_time") or payload.get("signal_time") or payload.get("candle_time"),
            "signal_candle_time": payload.get("signal_time") or payload.get("candle_time"),
            "payload": payload,
        }
        event_id = hashlib.sha256(json.dumps(event_identity, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")).hexdigest()
        self.runtime_store.commit_lifecycle(
            key,
            "OPEN" if self.state.get("open") else "PENDING" if self.state.get("pending") else "FLAT",
            {"pending": self.state.get("pending"), "open": self.state.get("open"), "event": payload},
            event_type=event_type,
            event_time=payload.get("exit_time") or payload.get("entry_time") or payload.get("signal_time") or payload.get("candle_time"),
            signal_candle_time=payload.get("signal_time") or payload.get("candle_time"),
            run_id=payload.get("run_id"),
            candidate_version=payload.get("candidate_version"),
            sleeve=sleeve,
            symbol=current.get("symbol") or payload.get("symbol"),
            event_id=event_id,
        )

    def _semantic_decision_context(self, component, symbol, signal_time, metadata, signal):
        from .reference_observation_cycle import (
            paper_intent_id_for_decision,
            semantic_decision_id,
            strategy_identity_for_bundle,
        )
        metadata=metadata if isinstance(metadata,dict) else {}
        bundle=self._bundle_for_component(component)
        declared=metadata.get('strategy_identity')
        identity=strategy_identity_for_bundle(bundle,declared or metadata)
        expected=semantic_decision_id(identity,symbol,signal_time)
        provided=metadata.get('decision_id')
        if provided is not None and provided!=expected:
            raise ValueError('semantic decision identity mismatch')
        expected_intent=(paper_intent_id_for_decision(expected)
                         if signal in {'LONG','SHORT'} else None)
        provided_intent=metadata.get('paper_intent_id')
        if provided_intent is not None and provided_intent!=expected_intent:
            raise ValueError('paper intent identity mismatch')
        return identity,expected,expected_intent

    def _persist_quote_source_snapshot(self, quote, symbol, fill):
        from .reference_quotes import quote_source_evidence
        evidence=quote_source_evidence(quote,symbol=symbol)
        snapshot={
            'schema_version':'observed_quote_source_snapshot_v1',
            'snapshot_id':evidence['snapshot_id'],
            'source_quote_sha256':evidence['payload_sha256'],
            'source_kind':evidence['source_kind'],
            'source_type':evidence.get('source_type'),
            'symbol':self._symbol_key(symbol),
            'event_time':evidence['payload'].get('event_time'),
            'received_at':evidence['payload'].get('received_at'),
            'source_payload':copy.deepcopy(evidence['payload']),
            'observation_mode':'OBSERVED_QUOTE_PAPER',
            'exchange_execution':False,
        }
        serialized=json.dumps(snapshot,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
        record_hash=hashlib.sha256(serialized.encode('utf-8')).hexdigest()
        self.runtime_store.add_candle_input_snapshot(
            snapshot_id=evidence['snapshot_id'],symbol=self._symbol_key(symbol),
            candle_time='quote-source:'+evidence['snapshot_id'],input_hash=record_hash,payload=snapshot)
        if (fill.get('source_quote_snapshot_id')!=evidence['snapshot_id']
                or fill.get('source_quote_sha256')!=evidence['payload_sha256']):
            raise RuntimeError('observed quote fill/source snapshot linkage mismatch')
        return evidence

    def _parity_index_for_bundle(self, bundle: dict[str, Any]) -> ShadowParityIndex:
        """Bind parity to the bundle's signed, candidate-specific ledger.

        ``load_shadow_bundle`` records the resolved immutable bundle path in
        ``_source_path`` after manifest verification.  The companion
        ``artifacts/trades.parquet`` is therefore the only valid backtest
        reference for that candidate.  If a test/legacy caller supplies a
        bundle without a source path, return an index pointing at a clearly
        missing path rather than falling back to the unrelated historical
        global ledger.
        """

        candidate = str(bundle.get("candidate_id") or "unknown_candidate")
        source = bundle.get("_source_path")
        if source:
            bundle_path = Path(str(source)).expanduser()
            if not bundle_path.is_absolute():
                bundle_path = (Path(__file__).resolve().parents[2] / bundle_path).resolve()
            ledger_path = bundle_path.parent / "artifacts" / "trades.parquet"
        else:
            # Do not create this path.  ShadowParityIndex will report an
            # explicit ``trade_ledger_missing`` status for synthetic bundles.
            ledger_path = self.runtime_dir / "parity_reference_unavailable" / f"{candidate}.parquet"
        return ShadowParityIndex(ledger_path)

    def _parity_index_for_candidate(self, candidate_id: Any, *, exact_bundle: bool = False) -> ShadowParityIndex:
        candidate = str(candidate_id or "")
        if candidate in self.parity_indices_by_candidate:
            return self.parity_indices_by_candidate[candidate]
        # Exact bundle admission is fail-closed: an unknown candidate may not
        # accidentally consult the legacy generic ledger.  The non-bundle
        # compatibility path retains the historical index behavior.
        if exact_bundle:
            return ShadowParityIndex(
                self.runtime_dir / "parity_reference_unavailable" / f"{candidate or 'unknown_candidate'}.parquet"
            )
        return self.parity_index

    def _bundle_for_component(self, component: str | None) -> dict[str, Any] | None:
        """Resolve the immutable bundle for one registry component."""

        if self.bundle is not None:
            return self.bundle
        if component:
            return self.bundles_by_component.get(str(component))
        return None

    def _all_open_positions(self) -> list[dict[str, Any]]:
        positions: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        # JSON restart snapshots contain a compatibility ``open`` copy and a
        # separately decoded lifecycle copy.  Object identity cannot dedupe
        # those two dictionaries, so use immutable lifecycle fields instead.
        candidates = [
            item.get("open")
            for item in (self.state.get("lifecycles") or {}).values()
            if isinstance(item, dict)
        ]
        candidates.append(self.state.get("open"))
        for value in candidates:
            if not isinstance(value, dict):
                continue
            identity = (
                str(value.get("symbol") or ""),
                str(value.get("component") or ""),
                str(value.get("candidate_id") or ""),
                str(value.get("signal_time") or ""),
                str(value.get("entry_time") or ""),
            )
            if not any(identity) or identity in seen:
                continue
            seen.add(identity)
            positions.append(value)
        return positions

    def _initial_balance(self) -> float:
        portfolio = self.state.get("portfolio") or {}
        try:
            value = float(portfolio.get("initial_balance_usdt", self.DEFAULT_INITIAL_BALANCE_USDT))
            return value if value > 0 else self.DEFAULT_INITIAL_BALANCE_USDT
        except (TypeError, ValueError):
            return self.DEFAULT_INITIAL_BALANCE_USDT

    def _realized_pnl_usdt(self) -> float:
        """Return realized wallet PnL from the durable closed-trade ledger.

        A paper position is sized from the equity available when it is filled.
        Keeping this helper separate from ``_build_portfolio`` lets the
        runtime use the same compounding base for the next entry without
        mutating historical trade rows.
        """

        total = 0.0
        for trade in self.state.get("trades") or []:
            try:
                value = float(trade.get("pnl_usdt", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                total += value
        return total

    def _current_equity_usdt(self) -> float:
        """Return realized paper equity used for the next position size."""

        return max(0.0, self._initial_balance() + self._realized_pnl_usdt())

    def _build_portfolio(self) -> dict[str, Any]:
        """Build the durable, dashboard-facing paper performance summary."""

        if self.quote_observation:
            trades=self.state.get("trades") or []
            known=[t for t in trades if t.get("cost_status")=="COMPLETE"]
            return dict(observation_mode="RAW_FIXED_NOTIONAL",reference_notional_usdt=100.,
                initial_balance_usdt=None,wallet_equity_usdt=None,realized_compound_return_pct=None,
                closed_trades=len(trades),cost_incomplete_trades=len(trades)-len(known),
                known_net_pnl_usdt=sum(t["pnl_usdt"] for t in known),
                realized_pnl_usdt=sum(t["pnl_usdt"] for t in known) if len(known)==len(trades) else None,
                open_positions=len(self._all_open_positions()),risk_sized_enabled=False)

        initial = self._initial_balance()
        trades = self.state.get("trades") or []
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
        # Reconstruct the wallet path from each trade's entry-equity-sized
        # PnL.  This is intentionally separate from the additive price-return
        # fields above; the dashboard must not present a cumulative bps sum as
        # the amount that would actually remain in the wallet.
        equity = initial
        peak = initial
        max_dd_usdt = 0.0
        worst_trade_usdt = 0.0
        for trade in trades:
            try:
                trade_pnl = float(trade.get("pnl_usdt", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(trade_pnl):
                continue
            worst_trade_usdt = min(worst_trade_usdt, trade_pnl)
            equity = max(0.0, equity + trade_pnl)
            peak = max(peak, equity)
            max_dd_usdt = max(max_dd_usdt, peak - equity)
        open_positions = self._all_open_positions()
        marked_positions = [item for item in open_positions if item.get("unrealized_pnl_pct") is not None and item.get("unrealized_pnl_usdt") is not None]
        marked = bool(open_positions) and len(marked_positions) == len(open_positions)
        unrealized_pct_value = sum(float(item.get("unrealized_pnl_pct", 0.0) or 0.0) for item in marked_positions) if marked else None
        unrealized_usdt_value = sum(float(item.get("unrealized_pnl_usdt", 0.0) or 0.0) for item in marked_positions) if marked else None
        total_usdt = realized_usdt + (unrealized_usdt_value or 0.0)
        budgets = []
        for item in trades + open_positions:
            try:
                value = item.get("risk_per_trade", item.get("risk_budget_pct"))
                if value is not None and math.isfinite(float(value)) and float(value) > 0.0:
                    budgets.append(float(value))
            except (TypeError, ValueError):
                continue
        return {
            "initial_balance_usdt": round(initial, 8),
            "realized_pnl_pct": round(realized_pct, 8),
            "realized_pnl_usdt": round(realized_usdt, 8),
            "realized_compound_return_pct": round((equity / initial - 1.0) * 100.0, 8),
            "realized_max_drawdown_pct": round(max_dd_usdt / initial * 100.0, 8),
            "worst_trade_pnl_usdt": round(worst_trade_usdt, 8),
            "unrealized_pnl_pct": round(unrealized_pct_value, 8) if marked else None,
            "unrealized_pnl_usdt": round(unrealized_usdt_value, 8) if marked else None,
            "total_pnl_pct": round(total_usdt / initial * 100.0, 8),
            "total_pnl_usdt": round(total_usdt, 8),
            "equity_usdt": round(initial + total_usdt, 8),
            "risk_budget_pct": round(max(budgets), 8) if budgets else None,
            "risk_budget_breach_count": int(self.state.get("risk_budget_breach_count", 0) or 0),
            "risk_budget_breach_status": (
                "BREACHED" if int(self.state.get("risk_budget_breach_count", 0) or 0) > 0 else "CLEAR"
            ),
            "risk_safety_status": self.state.get("risk_safety_status", "CLEAR"),
            "risk_safety_reason": self.state.get("risk_safety_reason"),
            "risk_drawdown_pct": round(
                float(self.state.get("risk_drawdown_pct", 0.0) or 0.0) * 100.0,
                8,
            ),
            "closed_trades": len(trades),
            "wins": sum(1 for trade in trades if float(trade.get("pnl_pct", 0.0) or 0.0) > 0),
            "losses": sum(1 for trade in trades if float(trade.get("pnl_pct", 0.0) or 0.0) <= 0),
            "open_positions": len(open_positions),
            "mark_status": (
                "OPEN_AT_PAUSE_RECONCILIATION_REQUIRED"
                if self.state.get("open_status") == "OPEN_AT_PAUSE"
                else ("MARKED" if marked else ("OPEN_UNMARKED" if open_positions else "FLAT"))
            ),
            "mark_price": open_positions[-1].get("mark_price") if len(open_positions) == 1 else None,
            "mark_time": open_positions[-1].get("mark_time") if len(open_positions) == 1 else None,
        }

    def dashboard_summary(self) -> dict[str, Any]:
        """Return a compact, serializable paper-performance snapshot.

        The JSON/SQLite lifecycle records remain the source of truth.  This
        projection is intentionally small enough for ``metrics.json`` and
        Telegram status messages while preserving the distinction between
        realized, unrealized and cost-adjusted returns.
        """

        trades = self.state.get("trades") or []
        return {
            "enabled": True,
            "portfolio": self._build_portfolio(),
            "open": self.state.get("open"),
            "pending": self.state.get("pending"),
            "recovery_status": self.state.get("recovery_status"),
            "open_status": self.state.get("open_status"),
            "reconciliation_status": self.state.get("reconciliation_status"),
            "recent_trades": trades[-25:],
            "latest_trade": trades[-1] if trades else None,
        }

    def last_processed_candle(self, symbol: str, lifecycle_key: str | None = None) -> str | None:
        """Return the last closed candle durably processed for ``symbol``."""

        processed = self.state.get("last_processed") or {}
        key = lifecycle_key or self._active_lifecycle_key
        value = processed.get(key) if key else None
        if value is None and not lifecycle_key and not self._active_lifecycle_key:
            # The symbol-only checkpoint belongs to the retired single-slot
            # runtime.  In registry mode it can be weeks older than the
            # active sleeve checkpoints and must not drag recovery back to a
            # legacy/default lifecycle.
            has_component_checkpoints = any(
                str(item_key).startswith(f"{self._symbol_key(symbol)}::")
                for item_key in processed
            )
            if not self._active_component_names() or not has_component_checkpoints:
                value = processed.get(self._symbol_key(symbol))
        if value is None and not lifecycle_key and not self._active_lifecycle_key:
            active_components = self._active_component_names()
            candidates = [
                item
                for item_key, item in processed.items()
                if str(item_key).startswith(f"{self._symbol_key(symbol)}::")
                and (
                    not active_components
                    or self._lifecycle_component(item_key) in active_components
                )
            ]
            if candidates:
                # Recovery must begin at the earliest owner checkpoint.  A
                # worker can have two sleeves for one symbol with different
                # last bars; choosing only one (or returning None) either
                # skips the older sleeve or needlessly replays the full
                # warmup.  Per-lifecycle ``process`` remains idempotent.
                def _checkpoint_sort(item: str) -> tuple[int, str]:
                    try:
                        return (0, pd.Timestamp(item).isoformat())
                    except (TypeError, ValueError):
                        return (1, str(item))

                value = min((str(item) for item in candidates), key=_checkpoint_sort)
        return str(value) if value else None

    def _active_component_names(self) -> set[str]:
        """Return the immutable component allowlist for recovery filtering."""

        configured = {
            str(value)
            for value in (getattr(self.risk_engine.config, "research_paper_components", None) or [])
            if str(value).strip()
        }
        if configured:
            return configured
        if self.bundles_by_component:
            return {str(value) for value in self.bundles_by_component}
        if self.bundle:
            component = self.bundle.get("component") or self.bundle.get("paper_component")
            return {str(component)} if component else set()
        return set()

    def bootstrap_checkpoint(self, symbol: str, candle_time: Any) -> bool:
        """Seed a missing checkpoint from the durable decision ledger.

        Older shadow state files predate ``last_processed``.  Bootstrapping
        from their ledger avoids replaying the entire warmup window twice on
        the first upgrade/restart.
        """

        if self.last_processed_candle(symbol) or not candle_time:
            return False
        stamp = pd.Timestamp(candle_time)
        self.state.setdefault("last_processed", {})[self._symbol_key(symbol)] = stamp.isoformat()
        self._save()
        return True

    def iter_recovery_frames(
        self,
        symbol: str,
        analysis_df: pd.DataFrame,
        *,
        include_last: bool = False,
    ) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
        """Yield missed candle prefixes without retaining the whole replay.

        A 5M restart can span thousands of candles.  Building every growing
        ``frame.loc[:stamp].copy()`` in a list multiplies memory use and can
        exhaust the host before recovery finishes.  The runtime consumes one
        prefix at a time, so keep this path lazy while preserving the existing
        list-returning compatibility method below.
        """

        if analysis_df is None or len(analysis_df) == 0:
            return
        frame = analysis_df.sort_index()
        last = self.last_processed_candle(symbol)
        anchor = pd.Timestamp(last) if last else None
        if anchor is None:
            pending = self.state.get("pending") or {}
            open_position = self.state.get("open") or {}
            anchor_value = pending.get("signal_time") or open_position.get("entry_time")
            anchor = pd.Timestamp(anchor_value) if anchor_value else None
        latest = pd.Timestamp(frame.index[-1])
        for timestamp in frame.index:
            stamp = pd.Timestamp(timestamp)
            if anchor is not None and stamp <= anchor:
                continue
            if not include_last and stamp >= latest:
                continue
            yield stamp, frame.loc[:stamp].copy()

    def recovery_frames(
        self,
        symbol: str,
        analysis_df: pd.DataFrame,
        *,
        include_last: bool = False,
    ) -> list[tuple[pd.Timestamp, pd.DataFrame]]:
        """Return missed candle prefixes for deterministic replay.

        Kept as a compatibility wrapper for tests and offline callers; the
        live runtime uses :meth:`iter_recovery_frames` to stay memory-bounded.
        """

        return list(
            self.iter_recovery_frames(symbol, analysis_df, include_last=include_last)
        )

    def validate_recovery_window(
        self,
        symbol: str,
        analysis_df: pd.DataFrame,
        *,
        include_last: bool = False,
    ) -> dict[str, Any]:
        """Verify every replay candle is contiguous from the durable checkpoint.

        Checking only the first available candle is insufficient: a missing
        candle in the middle of a REST window changes entry/exit timing while
        still looking like a valid replay.  The runtime must block until the
        entire expected sequence is present.
        """

        if analysis_df is None or len(analysis_df) == 0:
            return {"ok": False, "reason": "empty_candle_window"}
        last = self.last_processed_candle(symbol)
        if not last:
            return {"ok": True, "reason": "no_checkpoint"}
        index = pd.to_datetime(analysis_df.index, utc=True, errors="coerce")
        index = pd.DatetimeIndex(index.dropna()).sort_values().drop_duplicates()
        if index.empty:
            return {"ok": False, "reason": "invalid_candle_index"}
        expected = pd.Timestamp(last)
        if expected.tzinfo is None:
            expected = expected.tz_localize("UTC")
        else:
            expected = expected.tz_convert("UTC")
        delta = pd.Timedelta(self._timeframe_delta(analysis_df))
        expected = expected + delta
        latest = index[-1]
        full_replay_index = index[index >= expected]
        for stamp in full_replay_index:
            if stamp != expected:
                return {
                    "ok": False,
                    "reason": "candle_gap",
                    "expected_next_candle": expected.isoformat(),
                    "first_available_candle": stamp.isoformat(),
                }
            expected = expected + delta
        replay_count = len(full_replay_index)
        if not include_last and replay_count and full_replay_index[-1] == latest:
            replay_count -= 1
        return {"ok": True, "reason": "contiguous", "checked_bars": int(replay_count)}

    def mark_recovery_checkpoint(self, symbol: str, analysis_df: pd.DataFrame, *, include_last: bool = False) -> None:
        """Persist a checkpoint when a flat runtime has no missed lifecycle."""

        if analysis_df is None or len(analysis_df) == 0 or self.last_processed_candle(symbol):
            return
        if (self.state.get("pending") or self.state.get("open")) and len(analysis_df) == 1 and not include_last:
            # Do not mark a pending/open lifecycle as current when warmup only
            # returned the signal candle; the next closed candle must still be
            # allowed to fill/advance it.
            return
        frame = analysis_df.sort_index()
        stamp = pd.Timestamp(frame.index[-1] if include_last or len(frame) == 1 else frame.index[-2])
        self.state.setdefault("last_processed", {})[self._symbol_key(symbol)] = stamp.isoformat()
        self._save()

    def catch_up(self, symbol: str, analysis_df: pd.DataFrame, *, include_last: bool = False) -> list[dict[str, Any]]:
        """Replay missed closed bars after a restart.

        The paper broker only needs OHLC and lifecycle timestamps, so replaying
        one-row frames is deterministic and does not re-run signal generation.
        The current latest closed candle is intentionally left for the normal
        signal path unless ``include_last`` is requested.
        """

        if analysis_df is None or len(analysis_df) == 0:
            return []
        current = self.state.get("pending") or self.state.get("open") or {}
        self._activate_lifecycle(symbol, current.get("component"))
        last = self.last_processed_candle(symbol)

        # A brand-new shadow runtime has no lifecycle to recover. Replaying
        # the entire REST warmup window would manufacture historical paper
        # activity, create thousands of durable commits, and make the first
        # shutdown effectively unbounded. Historical performance belongs to
        # the backtest; live shadow starts at the current closed bar. Pending
        # or open state still follows the strict replay/reconciliation path
        # below.
        if not last and not current:
            self.state["recovery_status"] = "OK"
            self.mark_recovery_checkpoint(
                symbol,
                analysis_df,
                include_last=include_last,
            )
            return [{
                "event_type": "research_paper_recovery",
                "symbol": symbol,
                "bars_replayed": 0,
                "from_candle": None,
                "to_candle": None,
                "checkpoint": self.last_processed_candle(symbol),
                "status": "INITIALIZED_CURRENT",
            }]

        if last:
            continuity = self.validate_recovery_window(
                symbol,
                analysis_df,
                include_last=include_last,
            )
            if not continuity.get("ok"):
                expected = continuity.get("expected_next_candle")
                first_available = continuity.get("first_available_candle")
                self.state["recovery_status"] = "INCOMPLETE_RECOVERY"
                self.runtime_store.set_checkpoint(
                    symbol,
                    last_processed_candle=last,
                    expected_next_candle=expected,
                    status="INCOMPLETE_RECOVERY",
                    payload={"first_available": first_available, "reason": continuity.get("reason")},
                    lifecycle_key=self._active_lifecycle_key,
                )
                self._save()
                return [{
                    "event_type": "research_paper_recovery",
                    "symbol": symbol,
                    "bars_replayed": 0,
                    "from_candle": None,
                    "to_candle": None,
                    "checkpoint": last,
                    "status": "INCOMPLETE_RECOVERY",
                    "reason": continuity.get("reason"),
                    "expected_next_candle": expected,
                    "first_available_candle": first_available,
                }]
        self.state["recovery_status"] = "OK"
        # The compatibility ``recovery_frames`` API intentionally yields
        # growing prefixes for older callers.  Runtime catch-up must not use
        # those prefixes: a long 5M outage would otherwise allocate O(n²)
        # candle data before the first lifecycle event is committed.  The
        # broker only needs the current closed bar, so feed a one-row frame to
        # each deterministic transition instead.
        frame = analysis_df.sort_index()
        last_stamp = pd.Timestamp(frame.index[-1])
        anchor = pd.Timestamp(last) if last else None
        replay_stamps = [
            pd.Timestamp(stamp)
            for stamp in frame.index
            if (anchor is None or pd.Timestamp(stamp) > anchor)
            and (include_last or pd.Timestamp(stamp) < last_stamp)
        ]

        events: list[dict[str, Any]] = []
        for stamp in replay_stamps:
            events.extend(self.process(symbol, stamp, frame.loc[[stamp]], None))

        # Even a flat broker needs a checkpoint so a restart does not replay
        # the entire warmup window or duplicate the latest decision event.
        if not replay_stamps:
            self.mark_recovery_checkpoint(symbol, analysis_df, include_last=include_last)

        events.insert(0, {
            "event_type": "research_paper_recovery",
            "symbol": symbol,
            "bars_replayed": len(replay_stamps),
            "from_candle": replay_stamps[0].isoformat() if replay_stamps else None,
            "to_candle": replay_stamps[-1].isoformat() if replay_stamps else None,
            "checkpoint": self.last_processed_candle(symbol),
            "status": "REPLAYED" if replay_stamps else "ALREADY_CURRENT",
        })
        return events

    def recovery_ready(self) -> bool:
        return str(self.state.get("recovery_status", "OK")) == "OK"

    @staticmethod
    def _latest_bar(analysis_df) -> dict[str, Any] | None:
        if analysis_df is None or len(analysis_df) == 0:
            return None
        row = analysis_df.iloc[-1]
        ts = analysis_df.index[-1]
        result = {
            "timestamp": pd.Timestamp(ts).isoformat(),
            "open": float(row["open"]),
            "high": float(row["high"]) if "high" in row else float(row["close"]),
            "low": float(row["low"]) if "low" in row else float(row["close"]),
            "close": float(row["close"]),
            "atr14": float(row["atr14"]) if "atr14" in row and pd.notna(row["atr14"]) else (float(row["atr_14"]) if "atr_14" in row and pd.notna(row["atr_14"]) else None),
        }
        # Keep decision context available to the durable exit state machine.
        # Only scalar values from the already-closed row are copied; no future
        # candle or mutable dataframe reference crosses the runtime boundary.
        for name in ("flow_delta", "flow12", "ema24", "ema21", "long_score", "short_score", "oi_pct_6", "shock_ratio"):
            if name in row and pd.notna(row[name]):
                try:
                    result[name] = float(row[name])
                except (TypeError, ValueError):
                    continue
        contract=analysis_df.attrs.get("three_reference_feature_contract") or {}
        if contract.get("decision_available_at"):
            result["decision_available_at"]=contract["decision_available_at"]
        return result

    @staticmethod
    def _validate_single_process_input(candle_time, analysis_df) -> None:
        """Keep the compatibility API behind the batch candle checks."""
        if not isinstance(analysis_df, pd.DataFrame) or analysis_df.empty:
            raise ValueError("candle analysis frame required")
        expected=pd.Timestamp(candle_time)
        if pd.isna(expected):
            raise ValueError("candle timestamp invalid")
        expected=(expected.tz_localize("UTC") if expected.tzinfo is None
                  else expected.tz_convert("UTC"))
        index=pd.to_datetime(analysis_df.index,utc=True,errors="coerce")
        if index.isna().any() or not index.is_unique or not index.is_monotonic_increasing:
            raise ValueError("candle analysis index invalid")
        if index[-1]>expected:
            raise RuntimeError("INCOMPLETE_RECOVERY: future candle/source timestamp")
        required=("open","close")
        if any(name not in analysis_df for name in required):
            raise ValueError("candle open/close columns required")
        row=analysis_df.iloc[-1]
        names=tuple(name for name in ("open","high","low","close") if name in analysis_df)
        try:
            values={name:float(row[name]) for name in names}
        except (TypeError,ValueError):
            raise RuntimeError("INCOMPLETE_RECOVERY: invalid OHLC in candle")
        if any(not math.isfinite(value) or value<=0 for value in values.values()):
            raise RuntimeError("INCOMPLETE_RECOVERY: invalid OHLC in candle")
        high=values.get("high")
        low=values.get("low")
        if ((high is not None and high<max(values["open"],values["close"]))
                or (low is not None and low>min(values["open"],values["close"]))):
            raise RuntimeError("INCOMPLETE_RECOVERY: invalid OHLC in candle")

    @staticmethod
    def _side_mult(side: str) -> float:
        return 1.0 if str(side).upper() == "LONG" else -1.0

    @staticmethod
    def _symbol_key(symbol: str) -> str:
        from .symbols import normalize_binance_symbol
        return normalize_binance_symbol(symbol)

    def _calculate_pnl(self, pos: dict[str, Any], raw_exit_price: float) -> dict[str, Any]:
        """Return net paper PnL using the same cost model as a close event."""

        slip = float(pos.get("slippage_bps_per_side", 0.0)) / 10000.0
        exit_price = float(raw_exit_price) * (
            1.0 - slip if pos["side"] == "LONG" else 1.0 + slip
        )
        entry_price = float(pos["entry_price"])
        gross = (exit_price / entry_price - 1.0) * self._side_mult(pos["side"])
        net = gross - (
            float(pos.get("fee_bps_round_trip", 0.0))
            + float(pos.get("execution_stress_bps", 0.0))
        ) / 10000.0
        notional_multiple = float(pos.get("notional_multiple", pos.get("effective_leverage", 1.0)))
        pnl_pct = net * notional_multiple * 100.0
        # Risk-sized paper trades compound from the wallet equity that was
        # available at entry.  Legacy rows do not have this field and retain
        # the historical fixed-$100 fallback for backwards compatibility.
        try:
            pnl_base = float(pos.get("risk_equity_usdt", self._initial_balance()))
        except (TypeError, ValueError):
            pnl_base = self._initial_balance()
        if not math.isfinite(pnl_base) or pnl_base <= 0.0:
            pnl_base = self._initial_balance()
        risk_budget_pct = pos.get("risk_per_trade")
        try:
            risk_budget_pct = float(risk_budget_pct) if risk_budget_pct is not None else None
        except (TypeError, ValueError):
            risk_budget_pct = None
        risk_budget_breach = bool(
            risk_budget_pct is not None
            and risk_budget_pct > 0.0
            and pnl_pct < -(risk_budget_pct * 100.0) - 1e-9
        )
        fee_bps = float(pos.get("fee_bps_round_trip", 0.0))
        stress_bps = float(pos.get("execution_stress_bps", 0.0))
        slippage_bps_per_side = float(pos.get("slippage_bps_per_side", 0.0))
        return {
            "exit_price": exit_price,
            "gross_pnl_pct": gross * notional_multiple * 100.0,
            "pnl_pct": pnl_pct,
            "pnl_usdt": pnl_base * pnl_pct / 100.0,
            "risk_equity_usdt": pnl_base,
            "risk_budget_pct": risk_budget_pct,
            "risk_budget_breach": risk_budget_breach,
            # Keep unlevered return and wallet/notional PnL separate.  The
            # dashboard/Telegram layer can now show exactly what came from
            # price movement, cost and sizing without reverse engineering
            # the paper broker's wallet percentage.
            "gross_return_bps": gross * 10000.0,
            "net_return_bps": net * 10000.0,
            "fee_bps_round_trip": fee_bps,
            "slippage_bps_per_side": slippage_bps_per_side,
            "slippage_bps_round_trip": slippage_bps_per_side * 2.0,
            "execution_stress_bps": stress_bps,
            "total_cost_bps": fee_bps + stress_bps + slippage_bps_per_side * 2.0,
        }

    def _mark_position(self, symbol: str, bar: dict[str, Any]) -> None:
        """Persist last-closed-bar mark and estimated net unrealized PnL."""

        pos = self.state.get("open")
        if not pos:
            return
        if self._symbol_key(pos.get("symbol", "")) != self._symbol_key(symbol):
            return
        mark = float(bar.get("close", 0.0) or 0.0)
        if mark <= 0.0:
            return
        if self.quote_observation and pos.get('observed_entry_fill'):
            fill=pos['observed_entry_fill']
            gross=(mark-float(fill['vwap']))*float(fill['quantity'])*(1 if pos['side']=='LONG' else -1)
            pos.update(mark_price=mark,mark_time=bar['timestamp'],
                unrealized_gross_pnl_usdt=gross,unrealized_gross_pnl_pct=gross/float(fill['notional'])*100,
                unrealized_pnl_pct=None,unrealized_pnl_usdt=None,
                valuation_status='CLOSED_BAR_GROSS_ONLY_COSTS_NOT_RECONCILED')
            return
        snapshot = self._calculate_pnl(pos, mark)
        pos.update(
            {
                "mark_price": mark,
                "mark_time": bar["timestamp"],
                "unrealized_gross_pnl_pct": snapshot["gross_pnl_pct"],
                "unrealized_pnl_pct": snapshot["pnl_pct"],
                "unrealized_pnl_usdt": snapshot["pnl_usdt"],
            }
        )
        self.state["open"] = pos

    def _close_position(self, bar: dict[str, Any], raw_exit_price: float, reason: str, *, stop_trigger_price=None) -> list[dict[str, Any]]:
        pos = self.state.get("open")
        if not pos:
            return []
        snapshot = self._calculate_pnl(pos, raw_exit_price)
        exit_price = snapshot["exit_price"]
        entry_price = float(pos["entry_price"])
        effective_leverage = float(pos["effective_leverage"])
        notional_multiple = float(pos.get("notional_multiple", effective_leverage))
        pnl_pct = snapshot["pnl_pct"]
        bars_held = (
            int(pos.get("bars_held", 0))
            if pos.get("horizon_mode") == "entry_inclusive"
            else int(pos.get("bars_held", 0)) + 1
        )
        trade = {
            "observation_mode": pos.get("observation_mode", "LEGACY_PAPER"),
            "fixed_reference_notional_usdt": pos.get("fixed_reference_notional_usdt"),
            "stop_trigger_price": stop_trigger_price,
            "stop_gap_bps": (abs(float(raw_exit_price)-float(stop_trigger_price))/entry_price*10000.0
                             if stop_trigger_price is not None else 0.0),
            "symbol": pos["symbol"],
            "side": pos["side"],
            "component": pos.get("component"),
            "candidate_id": pos.get("candidate_id"),
            "run_id": pos.get("run_id"),
            "candidate_version": pos.get("candidate_version"),
            "execution_profile_id": pos.get("execution_profile_id"),
            "parity_scenario_id": pos.get("parity_scenario_id"),
            "variant": pos.get("variant"),
            "signal_time": pos.get("signal_time"),
            "entry_time": pos["entry_time"],
            "exit_time": bar["timestamp"],
            "planned_entry_time": pos.get("planned_entry_time"),
            "exit_decision_candle": pos.get("exit_decision_candle"),
            "planned_exit_time": pos.get("planned_exit_time"),
            "extension_context": pos.get("extension_context"),
            "extension_passed": pos.get("extension_passed"),
            "reference_pause": pos.get("reference_pause"),
            "entry_price": entry_price,
            "exit_price": exit_price,
            "raw_exit_price": float(raw_exit_price),
            "effective_leverage": effective_leverage,
            "notional_multiple": notional_multiple,
            "risk_per_trade": pos.get("risk_per_trade"),
            "risk_budget_pct": snapshot.get("risk_budget_pct"),
            "risk_equity_usdt": snapshot.get("risk_equity_usdt"),
            "risk_budget_breach": bool(snapshot.get("risk_budget_breach", False)),
            "stop_pct": pos.get("stop_pct"),
            "risk_scale": pos["risk_scale"],
            "pnl_pct": pnl_pct,
            "pnl_usdt": snapshot["pnl_usdt"],
            "gross_pnl_pct": snapshot["gross_pnl_pct"],
            "gross_return_bps": snapshot["gross_return_bps"],
            "net_return_bps": snapshot["net_return_bps"],
            "fee_bps_round_trip": snapshot["fee_bps_round_trip"],
            "slippage_bps_per_side": snapshot["slippage_bps_per_side"],
            "slippage_bps_round_trip": snapshot["slippage_bps_round_trip"],
            "execution_stress_bps": snapshot["execution_stress_bps"],
            "total_cost_bps": snapshot["total_cost_bps"],
            "exit_reason": reason,
            "bars_held": bars_held,
            "mfe_pct": float(pos.get("mfe_pct", 0.0)),
            "mae_pct": float(pos.get("mae_pct", 0.0)),
            "backtest_reference": pos.get("backtest_reference"),
            "parity_comparison": self._parity_index_for_candidate(
                pos.get("candidate_id"),
                exact_bundle=bool(
                    isinstance(pos.get("backtest_reference"), dict)
                    and pos.get("backtest_reference", {}).get("strict_lineage")
                ),
            ).compare_closed(
                pos.get("backtest_reference"),
                actual_entry_price=entry_price,
                actual_exit_price=exit_price,
                actual_pnl_pct=pnl_pct,
                actual_notional_multiple=notional_multiple,
                actual_bars_held=bars_held,
            ),
        }
        try:
            trade["duration_minutes"] = max(
                0.0,
                (
                    pd.Timestamp(bar["timestamp"]) - pd.Timestamp(pos["entry_time"])
                ).total_seconds()
                / 60.0,
            )
        except (TypeError, ValueError):
            trade["duration_minutes"] = None
        self.state["trades"].append(trade)
        if trade["risk_budget_breach"]:
            self.state["risk_budget_breach_count"] = int(
                self.state.get("risk_budget_breach_count", 0) or 0
            ) + 1
            # A realized loss beyond the declared wallet budget is not a
            # normal losing trade.  Halt new shadow entries until an operator
            # reviews the gap/stop evidence; never continue sizing as if the
            # budget had held.
            self.state["risk_safety_status"] = "BREACHED"
            self.state["risk_safety_reason"] = "realized_loss_exceeded_risk_budget"
        # Enforce the account-level paper circuit breaker independently of
        # the per-trade 5% budget.  Compounding two or three ordinary losses
        # can still create an unacceptable wallet drawdown even when each
        # individual stop was correctly sized.
        try:
            current_equity = self._current_equity_usdt()
            peak_equity = max(
                float(self.state.get("risk_peak_equity_usdt") or self._initial_balance()),
                current_equity,
            )
            self.state["risk_peak_equity_usdt"] = peak_equity
            drawdown = max(0.0, (peak_equity - current_equity) / peak_equity) if peak_equity > 0.0 else 0.0
            self.state["risk_drawdown_pct"] = drawdown
            max_drawdown = float(
                getattr(
                    self.risk_engine.config,
                    "research_paper_max_drawdown_pct",
                    getattr(self.risk_engine.config, "max_total_drawdown", 0.10),
                )
            )
            if drawdown >= max_drawdown and pos.get("observation_mode") != "RAW_FIXED_NOTIONAL":
                self.state["risk_safety_status"] = "DRAWDOWN_LIMIT"
                self.state["risk_safety_reason"] = "paper_wallet_drawdown_limit_reached"
        except (TypeError, ValueError, ZeroDivisionError):
            self.state["risk_safety_status"] = "RISK_STATE_INVALID"
            self.state["risk_safety_reason"] = "paper_wallet_equity_calculation_failed"
        self.state["open"] = None
        if pos.get("reference_exit"):
            from .reference_pause import record
            record(self.state, trade)
            triggered = False
        else:
            triggered = self.risk_engine.record_research_overlay_result(pnl_pct)
        return [{"event_type": "research_paper_exit", **trade, "cooldown_triggered": triggered}]

    def _update_excursion(self, bar: dict[str, Any]) -> None:
        """Track MFE/MAE on each closed bar before intrabar/time exits."""

        pos = self.state.get("open")
        if not pos:
            return
        entry = float(pos.get("entry_price", 0.0))
        if entry <= 0.0:
            return
        high = float(bar.get("high", bar.get("close", entry)))
        low = float(bar.get("low", bar.get("close", entry)))
        if pos.get("side") == "LONG":
            mfe = (high / entry - 1.0) * 100.0
            mae = (low / entry - 1.0) * 100.0
        else:
            # USD-M linear SHORT return uses entry notional as denominator,
            # just like _calculate_pnl; reciprocal prices overstate excursion.
            mfe = (entry - low) / entry * 100.0
            mae = (entry - high) / entry * 100.0
        pos["mfe_pct"] = max(float(pos.get("mfe_pct", 0.0)), float(mfe))
        pos["mae_pct"] = min(float(pos.get("mae_pct", 0.0)), float(mae))
        self.state["open"] = pos

    def _intrabar_exit(self, bar: dict[str, Any]) -> list[dict[str, Any]]:
        pos = self.state.get("open")
        if not pos:
            return []
        stop = pos.get("stop_price")
        target = pos.get("target_price")
        side = str(pos.get("side", "LONG")).upper()
        structural = pos.get("structural_stop_price")
        guard = pos.get("catastrophic_guard_price")
        trigger = str(pos.get("structural_trigger", "intrabar")).lower()
        try:
            structural_active = int(pos.get("bars_held", 0)) >= max(0, int(pos.get("structural_activation_bars", 0) or 0))
        except (TypeError, ValueError):
            structural_active = True
        structural_requested = str(pos.get("stop_policy") or "").lower() in {"structural_plus_time", "structural_time", "structural"}
        hit_reason = str(pos.get("stop_reason", "SL"))
        hit_price = stop
        if side == "LONG":
            if structural_requested:
                guard_hit = guard is not None and float(bar["low"]) <= float(guard)
                structural_hit = structural is not None and structural_active and trigger == "intrabar" and float(bar["low"]) <= float(structural)
                hit_stop = bool(guard_hit or structural_hit)
                if guard_hit:
                    hit_price, hit_reason = guard, "CATASTROPHIC_GUARD"
                elif structural_hit:
                    hit_price, hit_reason = structural, "STRUCTURAL_STOP"
            else:
                hit_stop = stop is not None and float(bar["low"]) <= float(stop)
            hit_target = target is not None and float(bar["high"]) >= float(target)
        else:
            if structural_requested:
                guard_hit = guard is not None and float(bar["high"]) >= float(guard)
                structural_hit = structural is not None and structural_active and trigger == "intrabar" and float(bar["high"]) >= float(structural)
                hit_stop = bool(guard_hit or structural_hit)
                if guard_hit:
                    hit_price, hit_reason = guard, "CATASTROPHIC_GUARD"
                elif structural_hit:
                    hit_price, hit_reason = structural, "STRUCTURAL_STOP"
            else:
                hit_stop = stop is not None and float(bar["high"]) >= float(stop)
            hit_target = target is not None and float(bar["low"]) <= float(target)
        # Same-bar ambiguity is resolved conservatively, matching research.
        if hit_stop:
            # A gap through an existing stop cannot fill at the stale trigger.
            # _calculate_pnl applies additional adverse slippage exactly once.
            trigger_price=float(hit_price)
            opening=float(bar["open"])
            fill=min(opening,trigger_price) if side=="LONG" else max(opening,trigger_price)
            return self._close_position(bar, fill, hit_reason, stop_trigger_price=trigger_price)
        if hit_target:
            return self._close_position(bar, float(target), "TP")
        return []

    def _update_dynamic_stop(self, bar: dict[str, Any]) -> None:
        """Ratchet break-even/trailing protection for the next candle.

        The current candle's existing stop is checked before this method is
        called.  Updates therefore cannot use hindsight to exit inside the
        same bar; they become active on the next closed candle, matching the
        research replay contract.
        """

        pos = self.state.get("open")
        if not pos or pos.get("initial_stop_price") is None:
            return
        try:
            entry = float(pos["entry_price"])
            initial_stop = float(pos["initial_stop_price"])
            if entry <= 0 or not math.isfinite(initial_stop):
                return
            risk_pct = abs(entry - initial_stop) / entry * 100.0
            mfe_pct = float(pos.get("mfe_pct", 0.0) or 0.0)
            side = str(pos.get("side", "")).upper()
            stop = float(pos.get("stop_price")) if pos.get("stop_price") is not None else initial_stop
            break_even_rr = pos.get("break_even_rr")
            if break_even_rr is not None and mfe_pct >= risk_pct * float(break_even_rr):
                if side == "LONG" and stop < entry:
                    stop = entry
                    pos["stop_reason"] = "BREAK_EVEN"
                elif side == "SHORT" and stop > entry:
                    stop = entry
                    pos["stop_reason"] = "BREAK_EVEN"
            activation_rr = pos.get("trailing_activation_rr")
            trailing_atr = pos.get("trailing_atr_mult")
            atr = float(bar.get("atr14") or 0.0)
            if activation_rr is not None and trailing_atr is not None and atr > 0 and mfe_pct >= risk_pct * float(activation_rr):
                close = float(bar.get("close", entry))
                candidate = close - float(trailing_atr) * atr if side == "LONG" else close + float(trailing_atr) * atr
                if side == "LONG" and candidate > stop:
                    stop = candidate
                    pos["stop_reason"] = "TRAIL"
                elif side == "SHORT" and candidate < stop:
                    stop = candidate
                    pos["stop_reason"] = "TRAIL"
            pos["stop_price"] = stop
            pos["trailing_active"] = str(pos.get("stop_reason", "SL")) == "TRAIL"
            self.state["open"] = pos
        except (TypeError, ValueError, OverflowError):
            return

    @staticmethod
    def _time_stop_predicate(pos: dict[str, Any], bar: dict[str, Any], threshold_bps: float) -> bool:
        """Evaluate a closed-bar thesis-failure predicate for LONG/SHORT."""

        try:
            entry = float(pos.get("entry_price"))
            close = float(bar.get("close"))
            flow = float(bar.get("flow_delta", bar.get("flow12")))
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(value) for value in (entry, close, flow)) or entry <= 0.0:
            return False
        side = str(pos.get("side", "LONG")).upper()
        current_return = (close - entry) / entry * 10000.0
        adverse = current_return <= float(threshold_bps) if side == "LONG" else current_return >= -float(threshold_bps)
        if not adverse:
            return False
        flow_negative = flow < 0.0 if side == "LONG" else flow > 0.0
        if str(pos.get("time_mode", "flow_neg")).lower() == "flow_neg":
            return flow_negative
        try:
            ema = float(bar.get("ema24"))
        except (TypeError, ValueError):
            return False
        if not math.isfinite(ema):
            return False
        ema_broken = close <= ema if side == "LONG" else close >= ema
        if str(pos.get("time_mode", "flow_neg")).lower() in {"ema_flow_neg", "ema_and_flow"}:
            return ema_broken and flow_negative
        return ema_broken and flow_negative

    def _close_if_due(self, symbol: str, bar: dict[str, Any]) -> list[dict[str, Any]]:
        pos = self.state.get("open")
        if not pos:
            return []
        if self._symbol_key(pos.get("symbol", "")) != self._symbol_key(symbol):
            return []
        # A closed-bar structural/time decision is filled at the next candle
        # open.  Persisting this flag makes the behaviour restart-safe and
        # prevents a confirmation bar from being filled at its own close.
        deferred_reason = pos.get("deferred_exit_reason")
        if deferred_reason:
            if self.quote_observation:
                return []  # A closed candle schedules, but cannot invent a fill.
            if pos.get("planned_exit_time") and pd.Timestamp(bar["timestamp"]) != pd.Timestamp(pos["planned_exit_time"]):
                raise RuntimeError("INCOMPLETE_RECOVERY: scheduled exit candle missing")
            pos["deferred_exit_reason"] = None
            self.state["open"] = pos
            return self._close_position(bar, float(bar["open"]), str(deferred_reason))
        bars_held = int(pos.get("bars_held", 0)) + 1
        pos["bars_held"] = bars_held
        self.state["open"] = pos
        self._update_excursion(bar)
        intrabar = self._intrabar_exit(bar)
        if intrabar:
            return intrabar

        # Structural break confirmation is optional and independent from the
        # hard intrabar guard.  A close1/close2 policy records a pending exit;
        # the next call consumes it at the next open.
        if str(pos.get("stop_policy") or "").lower() in {"structural_plus_time", "structural_time", "structural"}:
            trigger = str(pos.get("structural_trigger", "intrabar")).lower()
            structural = pos.get("structural_stop_price")
            try:
                structural_active = bars_held >= max(0, int(pos.get("structural_activation_bars", 0) or 0))
            except (TypeError, ValueError):
                structural_active = True
            if structural is not None and structural_active and trigger in {"close1", "close2"}:
                try:
                    close = float(bar["close"])
                    side = str(pos.get("side", "LONG")).upper()
                    below = close <= float(structural) if side == "LONG" else close >= float(structural)
                except (TypeError, ValueError):
                    below = False
                streak = int(pos.get("structural_close_streak", 0)) + 1 if below else 0
                pos["structural_close_streak"] = streak
                needed = 2 if trigger == "close2" else 1
                if streak >= needed:
                    pos["deferred_exit_reason"] = "STRUCTURAL_CLOSE_STOP"
                    self.state["open"] = pos
                    return []
        # Stateful thesis decay: arm after the declared number of bars and
        # require persistence of the confirm predicate.  The close is observed
        # now; the actual exit is deferred to the next open.
        try:
            arm_bars = int(pos.get("time_arm_bars")) if pos.get("time_arm_bars") is not None else None
            persistence_bars = max(1, int(pos.get("time_persistence_bars"))) if pos.get("time_persistence_bars") is not None else 0
        except (TypeError, ValueError):
            arm_bars, persistence_bars = None, 0
        if arm_bars is not None and persistence_bars > 0 and bars_held >= arm_bars:
            armed = bool(pos.get("time_armed", False))
            arm_threshold = float(pos.get("time_arm_threshold_bps", 0.0) or 0.0)
            confirm_threshold = float(pos.get("time_confirm_threshold_bps", -100.0) or -100.0)
            if not armed and self._time_stop_predicate(pos, bar, arm_threshold):
                pos["time_armed"] = True
                pos["time_arm_index"] = bars_held
                pos["time_failure_streak"] = 0
                armed = True
            if armed:
                if self._time_stop_predicate(pos, bar, confirm_threshold):
                    streak = int(pos.get("time_failure_streak", 0)) + 1
                else:
                    streak = 0
                pos["time_failure_streak"] = streak
                mode = str(pos.get("time_confirmation_mode", "checkpoint")).lower()
                try:
                    confirm_bars = int(pos.get("time_confirm_bars")) if pos.get("time_confirm_bars") is not None else None
                except (TypeError, ValueError):
                    confirm_bars = None
                checkpoint_ready = mode == "rolling" or (confirm_bars is not None and bars_held == confirm_bars)
                if checkpoint_ready and streak >= persistence_bars:
                    pos["deferred_exit_reason"] = "TIME_THESIS_CONFIRM"
                    self.state["open"] = pos
                    return []
        self.state["open"] = pos
        self._update_dynamic_stop(bar)
        if pos.get("reference_exit"):
            from .reference_exit import checkpoint
            action = checkpoint(pos, bar)
            if action=="exit_scheduled" and self.quote_observation:
                if not bar.get("decision_available_at"):
                    raise RuntimeError("observed exit decision availability missing")
                pos["exit_decision_available_at"]=bar["decision_available_at"]
            if action:
                return [{"event_type": "research_paper_" + action,
                         **copy.deepcopy(pos),
                         "symbol": symbol, "candidate_id": pos.get("candidate_id"),
                         "decision_candle": bar["timestamp"], "exit_bars": pos["exit_bars"],
                         "context": pos.get("extension_context")}]
            return []
        if bars_held < int(pos.get("exit_bars", 1)):
            return []
        return self._close_position(bar, float(bar["close"]), "MAX_TIME")

    @staticmethod
    def _derive_structural_stop(pending: dict[str, Any], entry_price: float) -> tuple[float | None, float | None, float | None, bool]:
        """Return effective, raw structural, guard and clamp status.

        A structural bundle carries a closed-candle reference level (for
        example ``signal_low20_prev``) plus an ATR buffer.  The catastrophic
        guard remains the outer account-safety ceiling: a structure wider than
        the guard is clamped toward entry, never silently accepted as a wide
        10x stop.  The function is pure so backtest and paper replay can share
        the exact arithmetic.
        """

        level = str(pending.get("structural_level") or "").strip().lower()
        if str(pending.get("stop_policy") or "").lower() not in {"structural_plus_time", "structural_time", "structural"} and not level:
            return None, None, None, False
        if not level:
            return None, None, None, False
        key = f"signal_{level}"
        try:
            base = float(pending.get(key))
            atr = float(pending.get("signal_atr"))
            buffer_atr = float(pending.get("structural_buffer_atr") or 0.0)
        except (TypeError, ValueError):
            return None, None, None, False
        if not (math.isfinite(base) and math.isfinite(atr) and math.isfinite(buffer_atr)) or base <= 0.0 or atr <= 0.0 or buffer_atr < 0.0:
            return None, None, None, False
        side = str(pending.get("side", "LONG")).upper()
        raw = base - buffer_atr * atr if side == "LONG" else base + buffer_atr * atr
        guard: float | None = None
        try:
            catastrophic = pending.get("catastrophic_stop_pct")
            if catastrophic is not None:
                distance = float(catastrophic)
                if math.isfinite(distance) and distance > 0.0:
                    guard = entry_price * (1.0 - distance if side == "LONG" else 1.0 + distance)
        except (TypeError, ValueError):
            guard = None
        effective = raw
        clamped = False
        if guard is not None:
            if side == "LONG" and effective < guard:
                effective, clamped = guard, True
            elif side == "SHORT" and effective > guard:
                effective, clamped = guard, True
        if side == "LONG" and not (0.0 < effective < entry_price):
            return None, raw, guard, clamped
        if side == "SHORT" and not (effective > entry_price and math.isfinite(effective)):
            return None, raw, guard, clamped
        return float(effective), float(raw), guard, clamped

    def _fill_pending_if_ready(self, symbol: str, bar: dict[str, Any], *, defer_bar_path=False) -> list[dict[str, Any]]:
        if self.quote_observation and not getattr(self,"_observed_fill_in_progress",False):
            return []
        events = []
        pending = self.state.get("pending")
        if not pending or self.state.get("open"):
            return events
        if self._symbol_key(pending.get("symbol", "")) != self._symbol_key(symbol):
            return events
        if pd.Timestamp(bar["timestamp"]) <= pd.Timestamp(pending["signal_time"]):
            return events
        if pending.get("reference_exit"):
            from .reference_exit import resolve_policy
            pending["reference_exit"] = resolve_policy(
                pending["reference_exit"], candidate_id=pending["candidate_id"], symbol=symbol
            )
        if pending.get("entry_schedule_version") in {ENTRY_SCHEDULE_VERSION, "observed_receipt_next_open_v1"}:
            due = pd.Timestamp(pending["entry_due_at"])
            timestamp = pd.Timestamp(bar["timestamp"])
            if timestamp < due:
                return events
            if timestamp > due:
                # Recovery must supply the scheduled candle; filling a later
                # open silently would change the researched strategy.
                raise RuntimeError("INCOMPLETE_RECOVERY: scheduled entry candle missing")

        scale = 1.0 if pending.get("reference_exit") else self.risk_engine.research_overlay_scale()
        profile_leverage = pending.get("execution_leverage")
        base_leverage = (
            float(profile_leverage)
            if profile_leverage is not None and float(profile_leverage) > 0
            else self.risk_engine.research_symbol_leverage(pending["symbol"])
        )
        zero_leverage_shadow = bool(pending.get("shadow_zero_leverage", False))
        effective_leverage = 1.0 if zero_leverage_shadow else float(base_leverage) * float(scale)
        # A risk-sized bundle always gets a hard catastrophic price guard,
        # even when the strategy only declares an ATR/structural stop.  The
        # guard is a safety boundary, not an alpha exit, and is inherited from
        # the immutable bundle when present or from the explicit paper config
        # for legacy research runs.
        risk_sizing = bool(
            pending.get("risk_sizing_enabled", False)
            or getattr(self.risk_engine.config, "research_paper_risk_sizing_enabled", False)
        )
        explicit_catastrophic_stop = pending.get("catastrophic_stop_pct") is not None
        if risk_sizing and not explicit_catastrophic_stop:
            configured_guard = getattr(
                self.risk_engine.config, "research_paper_catastrophic_stop_pct", None
            )
            if configured_guard is not None:
                pending["catastrophic_stop_pct"] = configured_guard
        slip = float(pending.get("slippage_bps_per_side", 0.0)) / 10000.0
        raw_entry = float(bar["open"])
        entry_price = raw_entry * (1.0 + slip if pending["side"] == "LONG" else 1.0 - slip)
        stop_price = pending.get("stop_price")
        structural_stop_price = None
        raw_structural_stop_price = None
        catastrophic_guard_price = None
        stop_clamped_to_guard = False
        structural_requested = str(pending.get("stop_policy") or "").lower() in {"structural_plus_time", "structural_time", "structural"}
        if structural_requested:
            structural_stop_price, raw_structural_stop_price, catastrophic_guard_price, stop_clamped_to_guard = self._derive_structural_stop(pending, entry_price)
            if structural_stop_price is None:
                self.state["pending"] = None
                return [{
                    "event_type": "research_paper_signal_ignored",
                    "symbol": pending["symbol"],
                    "component": pending.get("component"),
                    "candidate_id": pending.get("candidate_id"),
                    "reason": "missing_or_invalid_structural_stop",
                    "structural_level": pending.get("structural_level"),
                    "signal_time": pending["signal_time"],
                }]
            stop_price = structural_stop_price
        signal_atr = float(pending.get("signal_atr") or 0.0)
        stop_atr_mult = float(pending.get("stop_atr_mult") or 0.0)
        target_rr = float(pending.get("target_rr") or 0.0)
        break_even_rr = pending.get("break_even_rr")
        trailing_activation_rr = pending.get("trailing_activation_rr")
        trailing_atr_mult = pending.get("trailing_atr_mult")
        if stop_price is None and signal_atr > 0.0 and stop_atr_mult > 0.0:
            stop_distance = signal_atr * stop_atr_mult
            stop_price = entry_price - stop_distance if pending["side"] == "LONG" else entry_price + stop_distance
        target_price = pending.get("target_price")
        if target_price is None and signal_atr > 0.0 and stop_atr_mult > 0.0 and target_rr > 0.0:
            target_distance = signal_atr * stop_atr_mult * target_rr
            target_price = entry_price + target_distance if pending["side"] == "LONG" else entry_price - target_distance
        catastrophic_stop_pct = pending.get("catastrophic_stop_pct")
        if stop_price is None and catastrophic_stop_pct is not None and (
            not risk_sizing or explicit_catastrophic_stop
        ):
            distance = float(catastrophic_stop_pct)
            stop_price = entry_price * (1.0 - distance if pending["side"] == "LONG" else 1.0 + distance)
            catastrophic_guard_price = stop_price
        # Clamp an ordinary strategy stop to the guard too.  Without this
        # clamp, a wide ATR stop could still consume more than the declared
        # wallet budget after a 10x price move, even though the sizing formula
        # had reduced the notional.
        if risk_sizing and catastrophic_stop_pct is not None:
            try:
                guard_distance = float(catastrophic_stop_pct)
                if math.isfinite(guard_distance) and guard_distance > 0.0:
                    guard = entry_price * (
                        1.0 - guard_distance
                        if pending["side"] == "LONG"
                        else 1.0 + guard_distance
                    )
                    catastrophic_guard_price = guard
                    if stop_price is None and explicit_catastrophic_stop:
                        stop_price = guard
                    elif pending["side"] == "LONG" and stop_price < guard:
                        stop_price = guard
                        stop_clamped_to_guard = True
                    elif pending["side"] == "SHORT" and stop_price > guard:
                        stop_price = guard
                        stop_clamped_to_guard = True
            except (TypeError, ValueError):
                catastrophic_guard_price = None
        stop_pct = None
        risk_per_trade = None
        notional_multiple = effective_leverage
        if risk_sizing:
            if stop_price is None:
                self.state["pending"] = None
                return [
                    {
                        "event_type": "research_paper_signal_ignored",
                        "symbol": pending["symbol"],
                        "component": pending.get("component"),
                        "candidate_id": pending.get("candidate_id"),
                        "reason": "missing_stop_for_risk_sizing",
                        "signal_time": pending["signal_time"],
                    }
                ]
            # A stop distance is only meaningful on the loss side of the
            # entry.  Never let an inverted LONG/SHORT stop pass through the
            # absolute-distance sizing formula.
            try:
                invalid_direction = (
                    (pending["side"] == "LONG" and float(stop_price) >= entry_price)
                    or (pending["side"] == "SHORT" and float(stop_price) <= entry_price)
                )
            except (TypeError, ValueError):
                invalid_direction = True
            if invalid_direction:
                self.state["pending"] = None
                return [
                    {
                        "event_type": "research_paper_signal_ignored",
                        "symbol": pending["symbol"],
                        "component": pending.get("component"),
                        "candidate_id": pending.get("candidate_id"),
                        "reason": "stop_on_wrong_side_of_entry",
                        "side": pending.get("side"),
                        "entry_price": entry_price,
                        "stop_price": stop_price,
                        "signal_time": pending["signal_time"],
                    }
                ]
            stop_pct = abs(entry_price - float(stop_price)) / entry_price
            if stop_pct <= 0.0:
                self.state["pending"] = None
                return [
                    {
                        "event_type": "research_paper_signal_ignored",
                        "symbol": pending["symbol"],
                        "component": pending.get("component"),
                        "candidate_id": pending.get("candidate_id"),
                        "reason": "invalid_stop_for_risk_sizing",
                        "signal_time": pending["signal_time"],
                    }
                ]
            max_stop_pct = pending.get("risk_max_stop_pct")
            if max_stop_pct is None and not explicit_catastrophic_stop:
                max_stop_pct = getattr(
                    self.risk_engine.config,
                    "research_paper_catastrophic_stop_pct",
                    None,
                )
            if max_stop_pct is not None and stop_pct > float(max_stop_pct) + 1e-12:
                self.state["pending"] = None
                return [
                    {
                        "event_type": "research_paper_signal_ignored",
                        "symbol": pending["symbol"],
                        "component": pending.get("component"),
                        "candidate_id": pending.get("candidate_id"),
                        "reason": "stop_exceeds_risk_safety_ceiling",
                        "stop_pct": stop_pct,
                        "max_stop_pct": float(max_stop_pct),
                        "signal_time": pending["signal_time"],
                    }
                ]
            risk_per_trade = float(
                pending.get("risk_budget_pct")
                if pending.get("risk_budget_pct") is not None
                else (
                    getattr(self.risk_engine.config, "research_paper_risk_budget_pct", None)
                    if getattr(self.risk_engine.config, "research_paper_risk_budget_pct", None) is not None
                    else getattr(self.risk_engine.config, "risk_per_trade", 0.005)
                )
            )
            if not math.isfinite(risk_per_trade) or not 0.0 < risk_per_trade <= 0.05:
                self.state["pending"] = None
                return [
                    {
                        "event_type": "research_paper_signal_ignored",
                        "symbol": pending["symbol"],
                        "component": pending.get("component"),
                        "candidate_id": pending.get("candidate_id"),
                        "reason": "invalid_risk_budget_pct",
                        "risk_budget_pct": risk_per_trade,
                        "allowed_max": 0.05,
                        "signal_time": pending["signal_time"],
                    }
                ]
            wallet_utilization = float(
                pending.get("risk_wallet_utilization")
                if pending.get("risk_wallet_utilization") is not None
                else getattr(self.risk_engine.config, "research_paper_wallet_utilization", 0.85)
            )
            cost_buffer = float(
                pending.get("risk_cost_buffer_pct")
                if pending.get("risk_cost_buffer_pct") is not None
                else getattr(self.risk_engine.config, "research_paper_risk_cost_buffer_pct", 0.004)
            )
            notional_multiple = min(
                float(base_leverage) * wallet_utilization,
                risk_per_trade / (stop_pct + max(cost_buffer, 0.0)),
            ) * float(scale)
        if zero_leverage_shadow:
            # The frozen registry is a fixed-notional observation layer.  Do
            # not multiply its PnL by exchange leverage or wallet risk sizing.
            notional_multiple = 1.0
        # Consume the overlay slot only after the fill contract is valid.
        if not pending.get("reference_exit"):
            self.risk_engine.consume_research_overlay_trade()
        raw_reference = zero_leverage_shadow and pending.get("candidate_id") in {
            "LONG_FROZEN_CORE_69K", "SHORT_CAUSAL_RANKER_SIDEWAYS_H96", "SHORT_CAUSAL_RANKER_TRANSITION_H96"
        }
        # Raw observation is not a shared $100 wallet and must not compound.
        risk_equity_usdt = 100.0 if raw_reference else self._current_equity_usdt()
        # An observed quote fill is not itself a live mark.  Do not expose the
        # entry price as if it were a current valuation until a valid mark
        # stream event is accepted.  Historical candle replay keeps its
        # existing entry-price initialization and is marked by its candle
        # path separately.
        initial_valuation = (
            {
                "mark_price": None,
                "mark_time": None,
                "unrealized_gross_pnl_usdt": None,
                "unrealized_gross_pnl_pct": None,
                "unrealized_pnl_pct": None,
                "unrealized_pnl_usdt": None,
                "valuation_status": "LIVE_MARK_UNAVAILABLE",
            }
            if raw_reference and self.quote_observation
            else {
                "mark_price": entry_price,
                "mark_time": bar["timestamp"],
                "unrealized_gross_pnl_pct": 0.0,
                "unrealized_pnl_pct": 0.0,
                "unrealized_pnl_usdt": 0.0,
            }
        )
        pos = {
            "observation_mode": "RAW_FIXED_NOTIONAL" if raw_reference else "LEGACY_PAPER",
            "fixed_reference_notional_usdt": 100.0 if raw_reference else None,
            "symbol": pending["symbol"],
            "side": pending["side"],
            "component": pending.get("component"),
            "candidate_id": pending.get("candidate_id"),
            "run_id": pending.get("run_id"),
            "candidate_version": pending.get("candidate_version"),
            "execution_profile_id": pending.get("execution_profile_id"),
            "risk_profile_id": pending.get("risk_profile_id"),
            "parity_scenario_id": pending.get("parity_scenario_id"),
            "variant": pending.get("variant"),
            "backtest_reference": pending.get("backtest_reference"),
            "signal_time": pending["signal_time"],
            **({"decision_id":pending.get("decision_id"),
                "paper_intent_id":pending.get("paper_intent_id"),
                "strategy_identity":copy.deepcopy(pending.get("strategy_identity")),
                "execution_class":pending.get("execution_class"),
                "exchange_execution":False,"live_eligible":False}
               if self.quote_observation else {}),
            "entry_time": bar["timestamp"],
            "entry_schedule_version": pending.get("entry_schedule_version"),
            "entry_latency_bars": pending.get("entry_latency_bars", 0),
            "planned_entry_time": pending.get("entry_due_at"),
            "entry_price": entry_price,
            "raw_entry_price": raw_entry,
            "base_leverage": float(base_leverage),
            "risk_scale": float(scale),
            "effective_leverage": effective_leverage,
            "notional_multiple": float(notional_multiple),
            "risk_per_trade": risk_per_trade,
            "risk_equity_usdt": float(risk_equity_usdt),
            "stop_pct": stop_pct,
            "risk_cost_buffer_pct": float(
                pending.get("risk_cost_buffer_pct")
                if pending.get("risk_cost_buffer_pct") is not None
                else getattr(self.risk_engine.config, "research_paper_risk_cost_buffer_pct", 0.004)
            ) if risk_sizing else None,
            "exit_bars": int(pending.get("exit_bars", 1)),
            "exit_model": pending.get("exit_model", "fixed"),
            "target_price": target_price,
            "stop_price": stop_price,
            "initial_stop_price": stop_price,
            "stop_reason": "CATASTROPHIC_GUARD" if stop_clamped_to_guard else ("STRUCTURAL_STOP" if structural_requested else "SL"),
            "stop_policy": pending.get("stop_policy"),
            "structural_stop_price": structural_stop_price,
            "raw_structural_stop_price": raw_structural_stop_price,
            "catastrophic_guard_price": catastrophic_guard_price,
            "stop_clamped_to_guard": bool(stop_clamped_to_guard),
            "structural_trigger": pending.get("structural_trigger", "intrabar"),
            "structural_activation_bars": pending.get("structural_activation_bars", 0),
            "structural_activation_bars": pending.get("structural_activation_bars", 0),
            "time_arm_bars": pending.get("time_arm_bars"),
            "time_confirm_bars": pending.get("time_confirm_bars"),
            "time_persistence_bars": pending.get("time_persistence_bars"),
            "time_arm_threshold_bps": pending.get("time_arm_threshold_bps", 0.0),
            "time_confirm_threshold_bps": pending.get("time_confirm_threshold_bps", -100.0),
            "time_mode": pending.get("time_mode", "flow_neg"),
            "time_confirmation_mode": pending.get("time_confirmation_mode", "checkpoint"),
            "time_armed": False,
            "time_arm_index": None,
            "time_failure_streak": 0,
            "time_close_pending": False,
            "time_close_reason": None,
            "structural_close_streak": 0,
            "deferred_exit_reason": None,
            "break_even_rr": break_even_rr,
            "trailing_activation_rr": trailing_activation_rr,
            "trailing_atr_mult": trailing_atr_mult,
            "trailing_active": False,
            "fee_bps_round_trip": float(pending.get("fee_bps_round_trip", 0.0)),
            "slippage_bps_per_side": float(pending.get("slippage_bps_per_side", 0.0)),
            "execution_stress_bps": float(pending.get("execution_stress_bps", 0.0)),
            "bars_held": 1 if pending.get("horizon_mode") == "entry_inclusive" and not defer_bar_path else 0,
            "horizon_mode": pending.get("horizon_mode", "legacy_next_bar"),
            "reference_exit": pending.get("reference_exit"),
            "reference_pause": pending.get("reference_pause"),
            "entry_timeframe": pending.get("entry_timeframe", "1h"),
            "mfe_pct": 0.0,
            "mae_pct": 0.0,
            **initial_valuation,
        }
        self.state["open"] = pos
        self.state["pending"] = None
        events.append({"event_type": "research_paper_entry", **pos})
        if defer_bar_path:
            return events
        events.extend(self._intrabar_exit(bar))
        if self.state.get("open") and pos.get("horizon_mode") == "entry_inclusive" and int(pos.get("exit_bars", 1)) <= 1:
            if pos.get("reference_exit"):
                from .reference_exit import checkpoint
                checkpoint(pos, bar)
            else:
                events.extend(self._close_position(bar, float(bar["close"]), "MAX_TIME"))
        return events

    def _queue_shadow_signal(self, symbol: str, candle_time, shadow_decision: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not shadow_decision or shadow_decision.get("signal") not in {"LONG", "SHORT"}:
            return []
        if self.state.get("pending") or self.state.get("open"):
            return [
                {
                    "event_type": "research_paper_signal_ignored",
                    "symbol": symbol,
                    "reason": "paper_position_or_pending_exists",
                    "signal_time": pd.Timestamp(candle_time).isoformat(),
                }
            ]
        meta = shadow_decision.get("metadata") or {}
        if meta.get("shadow_only") is not True:
            return []
        component = meta.get("component")
        bundle = self._bundle_for_component(component)
        identity=decision_id=intent_id=None
        if self.quote_observation:
            identity,decision_id,intent_id=self._semantic_decision_context(
                component,symbol,candle_time,meta,shadow_decision.get('signal'))
        if self.quote_observation and bundle:
            expected_side=bundle.get('side') or ('LONG' if bundle.get('candidate_id')=='LONG_FROZEN_CORE_69K' else 'SHORT')
            if (meta.get('candidate_id')!=bundle.get('candidate_id')
                or meta.get('candidate_version')!=bundle.get('candidate_version')
                or shadow_decision['signal']!=expected_side):
                raise ValueError('reference signal identity/side mismatch')
        # A research bundle may require OI/funding/order-flow context.  Missing
        # or stale context is a safety block, not a neutral "no signal".
        required_context = set(bundle.get("required_context", ())) if bundle else set()
        context_ok = meta.get("context_fresh", meta.get("data_ready", False))
        if required_context and context_ok is not True:
            return [{
                "event_type": "research_paper_signal_ignored",
                "symbol": symbol,
                "component": meta.get("component"),
                "reason": "context_not_ready",
                "required_context": sorted(required_context),
                "signal_time": pd.Timestamp(candle_time).isoformat(),
            }]
        # Each symbol+sleeve owns an independent lifecycle.  A regime change
        # must not make one sleeve silently suppress another sleeve's signal.
        # Portfolio-level exposure/risk caps remain the only cross-sleeve
        # blocker and are evaluated by the risk layer before any future live
        # execution; shadow observation records both lifecycles explicitly.
        allowed = getattr(self.risk_engine.config, "research_paper_components", None)
        if not allowed or component not in set(str(value) for value in allowed):
            return [
                {
                    "event_type": "research_paper_signal_ignored",
                    "symbol": symbol,
                    "component": component,
                    "reason": "component_not_in_frozen_candidate_allowlist",
                    "signal_time": pd.Timestamp(candle_time).isoformat(),
                }
            ]
        if bundle:
            if str(bundle.get("status") or "SHADOW_OBSERVATION_ALLOWED") in {"SHADOW_PAUSED", "SHADOW_EXPIRED"}:
                return [{"event_type": "research_paper_signal_ignored", "symbol": symbol, "component": component, "reason": "shadow_bundle_not_running", "bundle_status": bundle.get("status"), "signal_time": pd.Timestamp(candle_time).isoformat()}]
            bundle_component = str(bundle.get("component") or bundle.get("paper_component") or "")
            bundle_symbols = {self._symbol_key(value) for value in bundle.get("symbols", [])}
            if bundle_component and component != bundle_component:
                return [{"event_type": "research_paper_signal_ignored", "symbol": symbol, "component": component, "reason": "bundle_component_mismatch", "signal_time": pd.Timestamp(candle_time).isoformat()}]
            if bundle_symbols and self._symbol_key(symbol) not in bundle_symbols:
                return [{"event_type": "research_paper_signal_ignored", "symbol": symbol, "component": component, "reason": "bundle_symbol_mismatch", "signal_time": pd.Timestamp(candle_time).isoformat()}]
        pending = {
            "symbol": symbol,
            "side": shadow_decision["signal"],
            "component": component,
            "candidate_id": str(
                meta.get("candidate_id")
                or getattr(self.risk_engine.config, "research_paper_candidate_id", "")
            ),
            "signal_time": pd.Timestamp(candle_time).isoformat(),
            "exit_bars": int(meta.get("exit_bars", 1)),
            "exit_model": meta.get("exit_model", "fixed"),
            "stop_policy": meta.get("stop_policy"),
            "structural_level": meta.get("structural_level"),
            "structural_buffer_atr": meta.get("structural_buffer_atr"),
            "structural_trigger": meta.get("structural_trigger", "intrabar"),
            "structural_activation_bars": meta.get("structural_activation_bars", 0),
            "time_arm_bars": meta.get("time_arm_bars"),
            "time_confirm_bars": meta.get("time_confirm_bars"),
            "time_persistence_bars": meta.get("time_persistence_bars"),
            "time_arm_threshold_bps": meta.get("time_arm_threshold_bps", 0.0),
            "time_confirm_threshold_bps": meta.get("time_confirm_threshold_bps", -100.0),
            "time_mode": meta.get("time_mode", "flow_neg"),
            "time_confirmation_mode": meta.get("time_confirmation_mode", "checkpoint"),
            "target_price": meta.get("target_price"),
            "stop_price": meta.get("stop_price"),
            "signal_atr": meta.get("signal_atr"),
            "signal_close": meta.get("signal_close"),
            "signal_low": meta.get("signal_low"),
            "signal_prev_low": meta.get("signal_prev_low"),
            "signal_low20_prev": meta.get("signal_low20_prev"),
            "signal_low48_prev": meta.get("signal_low48_prev"),
            "signal_low50_prev": meta.get("signal_low50_prev"),
            "signal_low96_prev": meta.get("signal_low96_prev"),
            "stop_atr_mult": meta.get("stop_atr_mult"),
            "target_rr": meta.get("target_rr"),
            "break_even_rr": meta.get("break_even_rr"),
            "trailing_activation_rr": meta.get("trailing_activation_rr"),
            "trailing_atr_mult": meta.get("trailing_atr_mult"),
            "catastrophic_stop_pct": meta.get("catastrophic_stop_pct"),
            "fee_bps_round_trip": float(meta.get("fee_bps_round_trip", 0.0)),
            "slippage_bps_per_side": float(meta.get("slippage_bps_per_side", 0.0)),
            "execution_stress_bps": float(meta.get("execution_stress_bps", 0.0)),
            "shadow_zero_leverage": bool(meta.get("shadow_zero_leverage", False)),
            "variant": meta.get("variant"),
            # Preserve bundle lineage even in the deterministic historical
            # adapter path where the broker is instantiated before the bundle
            # file is attached. A runtime-loaded bundle still overrides these
            # values below, but a replay can now produce the same lifecycle
            # schema without a legacy fallback.
            "run_id": meta.get("run_id"),
            "candidate_version": meta.get("candidate_version"),
            "execution_profile_id": meta.get("execution_profile_id"),
            "risk_profile_id": meta.get("risk_profile_id"),
            "parity_scenario_id": meta.get("parity_scenario_id"),
            "research_scenario_id": meta.get("research_scenario_id", "base"),
            "horizon_mode": meta.get("horizon_mode", "legacy_next_bar"),
            "entry_schedule_version": meta.get("entry_schedule_version"),
            "entry_latency_bars": meta.get("entry_latency_bars", 0),
            "entry_timeframe": meta.get("timeframe", getattr(self.risk_engine.config, "timeframe", "1h")),
            "reference_exit": meta.get("reference_exit"),
            "reference_pause": meta.get("reference_pause"),
            "decision_available_at": meta.get("decision_available_at"),
        }
        if self.quote_observation:
            pending.update(decision_id=decision_id,paper_intent_id=intent_id,
                           strategy_identity=identity,
                           exchange_execution=False,live_eligible=False,
                           execution_class='OBSERVED_QUOTE_PAPER')
        if bundle:
            profile = bundle.get("execution_profile") or {}
            strategy_parameters = bundle.get("strategy_parameters") or {}
            exit_policy = strategy_parameters.get("exit_policy") or {}
            if self.quote_observation and strategy_parameters.get('observation_mode')=='RAW_FIXED_NOTIONAL':
                from .reference_contract import validate_raw_bundle,effective_exit_policy
                validate_raw_bundle(bundle)
                exit_policy=effective_exit_policy(strategy_parameters)
            bundle_leverage = float(profile.get("leverage", 1.0) or 1.0)
            risk_policy = strategy_parameters.get("risk_policy") or {}
            pending.update(
                {
                    "run_id": bundle.get("run_id"),
                    "candidate_version": bundle.get("candidate_version"),
                    "execution_profile_id": profile.get("profile_id"),
                    "risk_profile_id": risk_policy.get("profile_id"),
                    "horizon_mode": "entry_inclusive",
                    "entry_schedule_version": strategy_parameters.get("entry_schedule_version"),
                    "entry_latency_bars": profile.get("entry_latency_bars", 0),
                    "entry_timeframe": profile.get("timeframe"),
                    "reference_exit": exit_policy.get("reference_exit"),
                    "reference_pause": strategy_parameters.get("reference_pause"),
                    "parity_scenario_id": bundle.get("parity_scenario_id"),
                    "research_scenario_id": bundle.get("research_scenario_id", "base"),
                    "fee_bps_round_trip": float(profile.get("fee_bps_per_side", 0.0)) * 2.0,
                    "slippage_bps_per_side": float(profile.get("slippage_bps_per_side", 0.0)),
                    "execution_stress_bps": float(profile.get("stress_bps", 0.0)),
                    "exit_bars": int(profile.get("horizon_bars", pending["exit_bars"])),
                    "exit_model": exit_policy.get("type", pending.get("exit_model", "fixed")),
                    "stop_policy": exit_policy.get("stop_policy", pending.get("stop_policy")),
                    "structural_level": exit_policy.get("structural_level", pending.get("structural_level")),
                    "structural_buffer_atr": exit_policy.get("structural_buffer_atr", pending.get("structural_buffer_atr")),
                    "structural_trigger": exit_policy.get("structural_trigger", pending.get("structural_trigger", "intrabar")),
                    "structural_activation_bars": exit_policy.get("structural_activation_bars", pending.get("structural_activation_bars", 0)),
                    "time_arm_bars": exit_policy.get("time_arm_bars", pending.get("time_arm_bars")),
                    "time_confirm_bars": exit_policy.get("time_confirm_bars", pending.get("time_confirm_bars")),
                    "time_persistence_bars": exit_policy.get("time_persistence_bars", pending.get("time_persistence_bars")),
                    "time_arm_threshold_bps": exit_policy.get("time_arm_threshold_bps", pending.get("time_arm_threshold_bps", 0.0)),
                    "time_confirm_threshold_bps": exit_policy.get("time_confirm_threshold_bps", pending.get("time_confirm_threshold_bps", -100.0)),
                    "time_mode": exit_policy.get("time_mode", pending.get("time_mode", "flow_neg")),
                    "time_confirmation_mode": exit_policy.get("time_confirmation_mode", pending.get("time_confirmation_mode", "checkpoint")),
                    "catastrophic_stop_pct": exit_policy.get("catastrophic_stop_pct", pending.get("catastrophic_stop_pct")),
                    "stop_atr_mult": exit_policy.get("stop_atr_mult", pending.get("stop_atr_mult")),
                    "target_rr": exit_policy.get("target_rr", pending.get("target_rr")),
                    "break_even_rr": exit_policy.get("break_even_rr", pending.get("break_even_rr")),
                    "trailing_activation_rr": exit_policy.get("trailing_activation_rr", pending.get("trailing_activation_rr")),
                    "trailing_atr_mult": exit_policy.get("trailing_atr_mult", pending.get("trailing_atr_mult")),
                    "execution_leverage": bundle_leverage,
                    "risk_sizing_enabled": bool(risk_policy.get("risk_sizing", False)),
                    "risk_budget_pct": risk_policy.get("risk_budget_pct"),
                    "risk_wallet_utilization": risk_policy.get("wallet_utilization"),
                    "risk_cost_buffer_pct": risk_policy.get("cost_buffer_pct"),
                    "risk_max_stop_pct": risk_policy.get("max_stop_pct"),
                    "shadow_zero_leverage": bool(
                        bundle_leverage == 1.0
                        and str(risk_policy.get("sizing_mode", "fixed_notional")).startswith("fixed_notional")
                    ),
                }
            )
        if pending.get("entry_schedule_version") == "observed_receipt_next_open_v1":
            if not pending.get("decision_available_at"):
                raise ValueError("observed-receipt schedule requires actual decision availability")
            pending["entry_due_at"] = entry_due_at(pending["signal_time"], pending["entry_timeframe"],
                pending["entry_latency_bars"], available_at=pending["decision_available_at"])
        elif pending.get("entry_schedule_version") == ENTRY_SCHEDULE_VERSION:
            pending["entry_due_at"] = entry_due_at(
                pending["signal_time"], pending["entry_timeframe"], pending["entry_latency_bars"]
            )
        elif pending.get("entry_latency_bars", 0) != 0:
            raise ValueError("unversioned delayed entry rejected")
        if pending.get("reference_exit"):
            from .reference_exit import resolve_policy
            pending["reference_exit"] = resolve_policy(
                pending["reference_exit"], candidate_id=pending["candidate_id"], symbol=symbol
            )
        if pending.get("reference_pause"):
            from .reference_pause import paused
            decision_at = entry_due_at(pending["signal_time"], pending["entry_timeframe"], 0)
            if paused(self.state, pending, decision_at):
                return [{"event_type": "research_paper_signal_ignored", "symbol": symbol,
                         "candidate_id": pending.get("candidate_id"), "reason": "realized_loss_window_pause",
                         "signal_time": pending["signal_time"]}]
        parity_index = self._parity_index_for_candidate(
            pending["candidate_id"],
            exact_bundle=bool(bundle),
        )
        pending["backtest_reference"] = parity_index.reference_for(
            candidate_id=pending["candidate_id"],
            symbol=symbol,
            side=pending["side"],
            variant=pending.get("variant"),
            signal_time=pending["signal_time"],
            exit_bars=pending.get("exit_bars"),
            candidate_version=pending.get("candidate_version"),
            scenario_id=pending.get("research_scenario_id") or None,
            strict_lineage=bool(bundle),
        )
        self.state["pending"] = pending
        return [{"event_type": "research_paper_signal_queued", **pending}]

    def process(
        self, symbol, candle_time, analysis_df, shadow_decision,
    ) -> list[dict[str, Any]]:
        """Commit the whole candle's events, checkpoints and broker state together."""
        self._validate_single_process_input(candle_time,analysis_df)
        before = copy.deepcopy(self.state)
        active_before = self._active_lifecycle_key
        self._processing_transaction = True
        try:
            with self.runtime_store.transaction():
                events = self._process_candle(symbol, candle_time, analysis_df, shadow_decision)
        except BaseException:
            self.state = before
            self._active_lifecycle_key = active_before
            raise
        finally:
            self._processing_transaction = False
        # JSON is an export. A failure here stops the caller, but on restart
        # the already-committed SQLite state prevents a duplicate trade.
        atomic_json_write(self.path, self.state)
        return events

    def _process_candle(
        self,
        symbol: str,
        candle_time,
        analysis_df,
        shadow_decision: dict[str, Any] | list[dict[str, Any]] | None,
        *,
        phase: str = "full",
    ) -> list[dict[str, Any]]:
        if phase not in {"full", "open_mark", "open_exit", "open_entry", "bar_path", "signal"}:
            raise ValueError("invalid execution phase")
        if self.state.get("risk_safety_status") in {
            "BREACHED",
            "DRAWDOWN_LIMIT",
            "RISK_STATE_INVALID",
        } and phase not in {"open_mark", "open_exit", "bar_path"}:
            return [{
                "event_type": "research_paper_signal_ignored",
                "symbol": symbol,
                "reason": "risk_safety_halt",
                "risk_budget_breach_count": int(self.state.get("risk_budget_breach_count", 0) or 0),
                "risk_safety_reason": self.state.get("risk_safety_reason"),
                "signal_time": pd.Timestamp(candle_time).isoformat(),
            }]
        if (self.state.get("reconciliation_status") == "RECONCILIATION_REQUIRED"
                or self.state.get("open_status") in {"OPEN_AT_PAUSE", "INVALID_STATE", "STATE_CONFLICT"}):
            return [{
                "event_type": "research_paper_signal_ignored",
                "symbol": symbol,
                "reason": "reconciliation_required",
                "open_status": self.state.get("open_status"),
                "signal_time": pd.Timestamp(candle_time).isoformat(),
            }]
        freeze = pipeline_freeze()
        if bool(getattr(self.risk_engine.config, "research_paper_enabled", False)) and (
            str(freeze.get("status", "")).startswith("FROZEN_")
            or freeze.get("allow_new_shadow_signals") is not True
        ):
            return [{
                "event_type": "research_paper_signal_ignored",
                "symbol": symbol,
                "reason": "pipeline_frozen",
                "freeze_status": freeze.get("status"),
                "signal_time": pd.Timestamp(candle_time).isoformat(),
            }]
        bundle_status = str((self.bundle or {}).get("status") or "SHADOW_OBSERVATION_ALLOWED")
        if (self._bundle_path_requested and self.bundle is None) or (
            self._registry_path_requested and not self.bundles_by_component
        ):
            return [{
                "event_type": "research_paper_signal_ignored",
                "symbol": symbol,
                "reason": "invalid_shadow_registry" if self._registry_path_requested and not self.bundle else "invalid_shadow_bundle",
                "error": self.bundle_load_error or "bundle_load_failed",
                "signal_time": pd.Timestamp(candle_time).isoformat(),
            }]
        runtime_status = str((self.runtime_store.get_run() or {}).get("status") or bundle_status)
        if bundle_status in {"SHADOW_PAUSED", "SHADOW_EXPIRED"} or runtime_status in {"SHADOW_PAUSED", "SHADOW_EXPIRED", "NON_COMPARABLE", "LIVE_INELIGIBLE"}:
            return [{
                "event_type": "research_paper_signal_ignored",
                "symbol": symbol,
                "reason": "shadow_bundle_not_running",
                "bundle_status": bundle_status,
                "runtime_status": runtime_status,
                "signal_time": pd.Timestamp(candle_time).isoformat(),
            }]
        if not self.recovery_ready():
            return [{
                "event_type": "research_paper_signal_ignored",
                "symbol": symbol,
                "reason": "incomplete_recovery",
                "recovery_status": self.state.get("recovery_status"),
                "signal_time": pd.Timestamp(candle_time).isoformat(),
            }]
        bar = self._latest_bar(analysis_df)
        if bar is None:
            return []
        if isinstance(shadow_decision, list):
            incoming_decisions = [item for item in shadow_decision if isinstance(item, dict)]
        elif isinstance(shadow_decision, dict):
            incoming_decisions = [shadow_decision]
        else:
            incoming_decisions = []
        decision_by_component: dict[str, dict[str, Any]] = {}
        unscoped_decisions: list[dict[str, Any]] = []
        for decision in incoming_decisions:
            component = (decision.get("metadata") or {}).get("component")
            if component:
                decision_by_component[str(component)] = decision
            else:
                unscoped_decisions.append(decision)

        # A worker receives one closed candle for a symbol, but several
        # registry sleeves can legitimately own that symbol.  The former
        # implementation selected one ``state.pending/open`` slot and only
        # advanced that slot; a coincident signal therefore left the other
        # sleeve frozen forever.  Build the deterministic lifecycle worklist
        # first, then run the same bar through each independent state machine.
        symbol_key = self._symbol_key(symbol)
        lifecycle_keys: list[tuple[str, str | None]] = []
        for lifecycle_key, value in (self.state.get("lifecycles") or {}).items():
            if not isinstance(value, dict):
                continue
            lifecycle_symbol = value.get("symbol") or str(lifecycle_key).split("::", 1)[0]
            if self._symbol_key(lifecycle_symbol) != symbol_key:
                continue
            component = self._lifecycle_component(lifecycle_key)
            if self._lifecycle_key(symbol,component)!=lifecycle_key:
                # Do not inherit a different fit/version's positions or
                # checkpoints just because its human component name matches.
                raise RuntimeError("RECONCILIATION_REQUIRED: lifecycle identity/version changed")
            lifecycle_keys.append((str(lifecycle_key), component or None))
        for incoming_component in sorted(decision_by_component):
            requested_key = self._lifecycle_key(symbol, incoming_component)
            if all(key != requested_key for key, _ in lifecycle_keys):
                lifecycle_keys.append((requested_key, incoming_component))
        if not lifecycle_keys:
            lifecycle_keys.append((self._lifecycle_key(symbol), None))

        # Legacy adapters occasionally omitted ``component``.  Preserve the
        # old single-lifecycle behaviour when there is exactly one owner, but
        # never broadcast an unscoped signal into multiple sleeves.
        events: list[dict[str, Any]] = []
        bar_timestamp = pd.Timestamp(bar["timestamp"])
        expected_next = (bar_timestamp + pd.Timedelta(self._timeframe_delta(analysis_df))).isoformat()
        for lifecycle_key, component in sorted(lifecycle_keys):
            self._activate_lifecycle(symbol, component)
            processed = self.last_processed_candle(symbol, lifecycle_key)
            if processed and bar_timestamp <= pd.Timestamp(processed):
                self._persist_active_lifecycle()
                continue

            lifecycle_events: list[dict[str, Any]] = []
            open_bar = {"timestamp": bar["timestamp"], "open": bar["open"],
                        "high": bar["open"], "low": bar["open"], "close": bar["open"]}
            if phase == "open_mark":
                self._mark_position(symbol, open_bar)
            if phase == "open_exit" and self.state.get("open"):
                if self.state["open"].get("deferred_exit_reason"):
                    lifecycle_events.extend(self._close_if_due(symbol, open_bar))
                else:
                    lifecycle_events.extend(self._intrabar_exit(open_bar))
            if phase in {"full", "bar_path"}:
                lifecycle_events.extend(self._close_if_due(symbol, bar))
            if phase == "full":
                lifecycle_events.extend(self._fill_pending_if_ready(symbol, bar))
            elif phase == "open_entry":
                lifecycle_events.extend(self._fill_pending_if_ready(symbol, open_bar, defer_bar_path=True))
            # A signal belongs to exactly one component.  Other lifecycle
            # machines still receive the candle for mark/exit/checkpoint, but
            # must not consume that signal.  The 5M worker may now deliver
            # several component decisions for the same candle; each matching
            # lifecycle gets its own decision instead of the first one winning.
            component_decision = decision_by_component.get(str(component)) if component else None
            if component_decision is None and not component and len(unscoped_decisions) == 1:
                component_decision = unscoped_decisions[0]
            if component_decision is not None and phase in {"full", "signal"}:
                if self.quote_observation:
                    metadata=component_decision.get("metadata") or {}
                    identity,decision_id,intent_id=self._semantic_decision_context(
                        component,symbol_key,bar['timestamp'],metadata,component_decision.get('signal'))
                    strategy_bundle=self._bundle_for_component(component) or {}
                    decision_run_id=strategy_bundle.get('run_id') or metadata.get('run_id')
                    audit=dict(candidate_id=metadata.get("candidate_id"),
                        candidate_version=metadata.get("candidate_version"),component=component,
                        symbol=symbol_key,signal=component_decision.get("signal"),
                        reason=component_decision.get("reason"),signal_time=bar["timestamp"],
                        recovery_mode=metadata.get('recovery_mode'),hypothetical_signal=metadata.get('hypothetical_signal'),
                        recovered_at=metadata.get('recovered_at'),
                        decision_available_at=metadata.get("decision_available_at"),
                        feature_snapshot_sha256=hashlib.sha256(analysis_df.to_json(orient="split",date_format="iso").encode()).hexdigest(),
                        strategy_identity=identity,decision_id=decision_id,
                        paper_intent_id=intent_id,run_id=decision_run_id)
                    self.runtime_store.append_event("reference_setup_decision",audit,
                        event_id=hashlib.sha256(f"reference-decision:{self.runtime_store.runtime_id}:{lifecycle_key}:{bar['timestamp']}".encode()).hexdigest(),
                        lifecycle_key=lifecycle_key,candidate_version=metadata.get("candidate_version"),
                        run_id=decision_run_id,sleeve=component,symbol=symbol_key,signal_candle_time=bar["timestamp"],
                        event_time=metadata.get("decision_available_at"))
                # Defense in depth for callers outside LiveTradingBot: the
                # queue timestamp is always the analyzed closed bar, never a
                # raw/open-candle polling clock supplied by the caller.
                lifecycle_events.extend(
                    self._queue_shadow_signal(symbol, bar["timestamp"], component_decision)
                )
            if phase in {"full", "bar_path", "signal"}:
                self._mark_position(symbol, bar)
            if phase in {"full", "signal"}:
                self.state.setdefault("last_processed", {})[lifecycle_key] = bar["timestamp"]
                self.runtime_store.set_checkpoint(
                    symbol,
                    last_processed_candle=bar["timestamp"],
                    expected_next_candle=expected_next,
                    status="OK",
                    payload={"lifecycle_key": lifecycle_key, "bar_count": int(len(analysis_df))},
                    lifecycle_key=lifecycle_key,
                )
            for event in lifecycle_events:
                self._persist_runtime_lifecycle(str(event.get("event_type", "runtime_event")), event)
            events.extend(lifecycle_events)
            self._persist_active_lifecycle()

        # Keep the JSON compatibility view useful for old dashboard readers,
        # while SQLite/lifecycles remain the authoritative per-sleeve state.
        # Clear the active key before restoring that compatibility view.  If
        # the first lifecycle is copied into ``state.pending/open`` while the
        # last loop iteration belonged to another sleeve, ``_save()`` would
        # otherwise write the first sleeve's view over the last sleeve's
        # durable row.
        self.state["pending"] = None
        self.state["open"] = None
        self._active_lifecycle_key = None
        self._restore_compatibility_view()
        self._save()
        return events

    def process_batch(self, items, *, feature_checkpoint=None):
        """Atomic hour: scheduled open exits precede open entries for all peers.

        Each item has symbol, candle_time, analysis_df and shadow_decision.
        All configured symbols are required; do not silently process a partial
        peer basket. Later intrabar/close outcomes cannot finance an earlier
        open entry. The single-symbol API remains for legacy callers.
        """
        if not isinstance(items, list) or not items:
            raise ValueError("synchronized candle batch required")
        symbols=[self._symbol_key(item["symbol"]) for item in items]
        if len(symbols)!=len(set(symbols)) or set(symbols)!={"BTCUSDT","ETHUSDT","SOLUSDT"}:
            raise ValueError("complete distinct BTC/ETH/SOL batch required")
        times=[pd.Timestamp(item["candle_time"]) for item in items]
        if any(t.tzinfo is None for t in times) or len(set(times))!=1:
            raise ValueError("synchronized UTC candle times required")
        for item in items:
            bar=self._latest_bar(item["analysis_df"])
            if bar is None or pd.Timestamp(bar["timestamp"])!=times[0]:
                raise RuntimeError("INCOMPLETE_RECOVERY: batch source mismatch")
            if (any(not math.isfinite(bar[name]) or bar[name]<=0 for name in ("open","high","low","close"))
                    or bar["high"]<max(bar["open"],bar["close"],bar["low"])
                    or bar["low"]>min(bar["open"],bar["close"],bar["high"])):
                raise RuntimeError("INCOMPLETE_RECOVERY: invalid OHLC in peer batch")
        # The feature checkpoint is replaced as one immutable value and is
        # never mutated by the broker.  Avoid deep-copying its 4+ MiB rolling
        # payload just to support the rollback path; copy only mutable state
        # that the lifecycle phases can actually change.
        before=dict(self.state)
        for key in ("lifecycles", "trades", "last_processed", "reference_pauses",
                    "portfolio", "open", "pending"):
            before[key]=copy.deepcopy(self.state.get(key))
        active_before=self._active_lifecycle_key
        self._processing_transaction=True
        self._defer_state_persist=True
        try:
            with self.runtime_store.transaction():
                events=[]
                if feature_checkpoint is not None:
                    if (feature_checkpoint.get("schema_version")!="reference_feature_state_v1"
                            or set(feature_checkpoint.get("symbols",{}))!={"BTC","ETH","SOL"}
                            or pd.Timestamp(feature_checkpoint.get("checkpoint"))!=times[0]+pd.Timedelta(hours=1)):
                        raise ValueError("feature/broker checkpoint clocks disagree")
                    previous=self.state.get("reference_feature_state")
                    if previous:
                        old_time=pd.Timestamp(previous["checkpoint"])
                        new_time=pd.Timestamp(feature_checkpoint["checkpoint"])
                        if new_time==old_time and previous!=feature_checkpoint:
                            raise RuntimeError("duplicate feature checkpoint content changed")
                        if new_time not in {old_time,old_time+pd.Timedelta(hours=1)}:
                            raise RuntimeError("feature checkpoint gap/regression")
                    self.state["reference_feature_state"]=copy.deepcopy(feature_checkpoint)
                ordered=sorted(items,key=lambda item:self._symbol_key(item["symbol"]))
                if self.quote_observation:
                    from .reference_decision_evidence import encode
                    for item in ordered:
                        symbol=self._symbol_key(item['symbol'])
                        payload=encode(item['analysis_df'])
                        identity=hashlib.sha256(f"reference-input:{self.runtime_store.runtime_id}:{symbol}:{times[0].isoformat()}".encode()).hexdigest()
                        self.runtime_store.add_candle_input_snapshot(snapshot_id=identity,symbol=symbol,
                            candle_time=times[0].isoformat(),input_hash=payload['sha256'],payload=payload)
                # Only information available at this open may affect admission.
                # Intrabar exits/close marks cannot finance an earlier entry.
                for phase in ("open_mark", "open_exit", "open_entry", "bar_path", "signal"):
                    for item in ordered:
                        events.extend(self._process_candle(**item,phase=phase))
                # Persist the final compatibility snapshot once, inside the
                # same SQLite transaction as events/checkpoints/lifecycles.
                self._defer_state_persist=False
                self._save()
        except BaseException:
            self.state=before
            self._active_lifecycle_key=active_before
            raise
        finally:
            self._defer_state_persist=False
            self._processing_transaction=False
        atomic_json_write(self.path,self.state)
        return events

    def _mark_observed_positions(self, marks, now, *, clock_offset_seconds=0.0):
        """Refresh open lifecycle valuation from the live mark-price stream.

        This is deliberately separate from quote fills: a mark update may
        change only observability (mark/uPnL/MAE/MFE) and can never create an
        entry or exit.  Exchange event time is retained as ``mark_time`` and
        receipt time is kept separately so a dashboard cannot mistake a live
        mark for a fill or a closed candle.
        """
        if not isinstance(marks, dict):
            return False
        changed = False
        for lifecycle in (self.state.get("lifecycles") or {}).values():
            if not isinstance(lifecycle, dict):
                continue
            pos = lifecycle.get("open")
            if not isinstance(pos, dict):
                continue
            symbol = self._symbol_key(pos.get("symbol", ""))
            payload = marks.get(symbol)
            if not isinstance(payload, dict):
                continue
            try:
                mark = float(payload.get("price"))
                if not math.isfinite(mark) or mark <= 0:
                    continue
                # Missing timestamps are not live evidence.  Falling back to
                # the worker tick previously made malformed/future marks look
                # fresh and could freeze later legitimate updates.
                if not payload.get("event_time") or not payload.get("received_at"):
                    continue
                event_time = str(payload["event_time"])
                received_at = str(payload["received_at"])
                event_stamp = pd.Timestamp(event_time)
                received_stamp = pd.Timestamp(received_at)
                now_stamp = pd.Timestamp(now)
                if event_stamp.tzinfo is None:
                    raise ValueError("mark event must be UTC")
                if received_stamp.tzinfo is None:
                    raise ValueError("mark timestamp is in the future")
                try:
                    offset=pd.Timedelta(seconds=float(clock_offset_seconds))
                except (TypeError,ValueError):
                    offset=pd.Timedelta(0)
                # Exchange event/decision timestamps use Binance time while
                # receipt/worker timestamps use the local clock. Apply the
                # measured server-local offset for cross-domain comparisons;
                # receipt freshness itself remains local-clock based.
                effective_now=now_stamp+offset
                effective_received=received_stamp+offset
                if event_stamp>effective_now or effective_received>effective_now:
                    raise ValueError("mark timestamp is in the future")
                entry_time = pos.get("entry_time")
                if not entry_time:
                    continue
                entry_stamp = pd.Timestamp(entry_time)
                if entry_stamp.tzinfo is None:
                    raise ValueError("entry timestamp must be UTC")
                effective_entry = entry_stamp + offset
                if event_stamp < effective_entry:
                    continue
                if effective_now-event_stamp > pd.Timedelta(seconds=self.OBSERVED_MARK_MAX_AGE_SECONDS):
                    continue
                # Binance event time can lead the local receipt clock by a
                # small clock-skew margin, but a materially future/stale event
                # or a stale receipt is not admissible valuation evidence.
                if event_stamp-effective_received>pd.Timedelta(seconds=2):
                    raise ValueError("mark event after receipt")
                if (now_stamp-received_stamp).total_seconds()>5:
                    continue
                previous = pos.get("mark_time")
                if previous and event_stamp <= pd.Timestamp(previous):
                    continue
            except (TypeError, ValueError, OverflowError):
                continue

            fill = pos.get("observed_entry_fill")
            if isinstance(fill, dict):
                vwap = float(fill["vwap"])
                quantity = float(fill["quantity"])
                notional = float(fill["notional"])
                gross = (mark - vwap) * quantity * (1.0 if pos["side"] == "LONG" else -1.0)
                gross_pct = gross / notional * 100.0 if notional else 0.0
            else:
                snapshot = self._calculate_pnl(pos, mark)
                gross = float(snapshot["gross_pnl_pct"])
                gross_pct = gross

            entry = float(pos.get("entry_price") or (fill or {}).get("vwap") or mark)
            if pos.get("side") == "LONG":
                excursion = (mark / entry - 1.0) * 100.0
            else:
                excursion = (entry - mark) / entry * 100.0
            pos.update(
                mark_price=mark,
                mark_time=event_time,
                mark_received_at=received_at,
                mark_source="MARK_PRICE_STREAM",
                unrealized_gross_pnl_usdt=gross,
                unrealized_gross_pnl_pct=gross_pct,
                # Costs/funding remain unresolved until the normal
                # reconciliation lane proves them; never turn them into zero.
                unrealized_pnl_pct=None,
                unrealized_pnl_usdt=None,
                valuation_status="LIVE_MARK_GROSS_ONLY_COSTS_NOT_RECONCILED",
                mfe_pct=max(float(pos.get("mfe_pct", 0.0)), excursion),
                mae_pct=min(float(pos.get("mae_pct", 0.0)), excursion),
            )
            lifecycle["open"] = pos
            changed = True
        return changed

    def _mark_stale_positions(self, now, *, max_age_seconds=5):
        """Remove the appearance of a current valuation after mark silence."""
        try:
            clock = pd.Timestamp(now)
        except (TypeError, ValueError):
            return False
        changed = False
        for lifecycle in (self.state.get("lifecycles") or {}).values():
            pos = lifecycle.get("open") if isinstance(lifecycle, dict) else None
            if not isinstance(pos, dict) or not pos.get("mark_received_at"):
                continue
            try:
                age = (clock-pd.Timestamp(pos["mark_received_at"])).total_seconds()
            except (TypeError, ValueError):
                continue
            if age <= max_age_seconds or pos.get("valuation_status") == "LIVE_MARK_STALE":
                continue
            pos.update(valuation_status="LIVE_MARK_STALE",
                       unrealized_gross_pnl_usdt=None,
                       unrealized_gross_pnl_pct=None,
                       unrealized_pnl_usdt=None,
                       unrealized_pnl_pct=None)
            lifecycle["open"] = pos
            changed = True
        return changed

    def process_observed_quotes(self,quotes,*,now,fee_snapshot=None,funding=None,funding_coverage=None,allow_entries=True,recovered_fills=None,marks=None,clock_offset_seconds=0.0):
        """Advance existing frozen lifecycles with observable quote fills.

        This is the same broker/state transaction, not a second strategy engine.
        Closed-bar decisions must have been queued by the normal adapter path.
        No real exchange client is accepted by this interface.
        """
        from .reference_quotes import quote_fill
        from .reference_observation_costs import observed_costs,taker_fee
        if not self.quote_observation:
            raise RuntimeError("quote observation not enabled")
        if bool(getattr(self.risk_engine.config,"research_paper_enabled",False)):
            freeze=pipeline_freeze()
            if str(freeze.get("status","")).startswith("FROZEN_") or freeze.get("allow_new_shadow_signals") is not True:
                allow_entries=False
        before=copy.deepcopy(self.state)
        active_before=self._active_lifecycle_key
        self._processing_transaction=True
        events=[]
        try:
            with self.runtime_store.transaction():
                # Existing exits precede all admissions at this observed clock.
                for action in ("EXIT","ENTRY"):
                    for key in sorted(list(self.state.get("lifecycles",{}))):
                        lifecycle=self.state["lifecycles"][key]
                        symbol=lifecycle["symbol"]
                        component=self._lifecycle_component(key)
                        self._activate_lifecycle(symbol,component)
                        pos=self.state.get("open")
                        pending=self.state.get("pending")
                        subject=pos if action=="EXIT" else pending
                        if subject is None or (action=="ENTRY" and (pos or not allow_entries)):
                            continue
                        if action=="ENTRY" and any(t.get("candidate_id")==subject.get("candidate_id")
                                and self._symbol_key(t.get("symbol"))==self._symbol_key(subject.get("symbol"))
                                and t.get("cost_status")=="COST_INCOMPLETE" for t in self.state.get("trades",[])):
                            continue  # Unknown cost blocks only this candidate+symbol lane.
                        bundle=self._bundle_for_component(component)
                        if (not bundle or bundle.get("candidate_id") not in {
                            "LONG_FROZEN_CORE_69K","SHORT_CAUSAL_RANKER_SIDEWAYS_H96","SHORT_CAUSAL_RANKER_TRANSITION_H96"}
                            or bundle.get("candidate_version")!=subject.get("candidate_version")
                            or self._lifecycle_key(symbol,component)!=key):
                            raise RuntimeError("verified versioned reference bundle required for quote fill")
                        if action=="EXIT" and not pos.get("deferred_exit_reason"):
                            continue
                        planned=subject.get("planned_exit_time" if action=="EXIT" else "entry_due_at")
                        ready=subject.get("exit_decision_available_at" if action=="EXIT" else "decision_available_at")
                        if not planned or not ready:
                            raise RuntimeError("observed decision/planned timestamps required")
                        decision_bar=subject.get("exit_decision_candle" if action=="EXIT" else "signal_time")
                        close=pd.Timestamp(decision_bar)+pd.Timedelta(hours=1)
                        if not close<=pd.Timestamp(ready)<=close+pd.Timedelta(seconds=SOURCE_COMPLETION_WINDOW_SECONDS):
                            raise RuntimeError("observed decision readiness outside closed-bar window")
                        quote=quotes.get(self._symbol_key(symbol))
                        if recovered_fills is not None:
                            fill=recovered_fills.get((key,action))
                            if fill is None or fill.get('status')=='UNRESOLVED': continue
                            if fill.get('status')!='FILLED' or fill.get('fill_type')!='RECOVERED_ESTIMATED_FILL':
                                raise RuntimeError('invalid recovered fill contract')
                            if (fill.get('evidence_source')!='PUBLIC_AGGTRADE_PRICE_NOT_ORDERBOOK'
                                or fill.get('exchange_execution') is not False
                                or not max(pd.Timestamp(ready),pd.Timestamp(planned))<=pd.Timestamp(fill['fill_time'])<=pd.Timestamp(now)
                                or pd.Timestamp(fill['recovered_at'])<pd.Timestamp(now)
                                or (action=='ENTRY' and pd.Timestamp(fill['fill_time'])>pd.Timestamp(planned)+pd.Timedelta(seconds=60))):
                                raise RuntimeError('invalid recovered fill chronology/evidence')
                            fill=dict(fill)
                            fill.update(decision_id=subject.get('decision_id'),
                                        paper_intent_id=subject.get('paper_intent_id'),
                                        exchange_execution=False)
                        elif quote is None:
                            if action=="ENTRY" and pd.Timestamp(now)>pd.Timestamp(planned)+pd.Timedelta(seconds=60):
                                fill=dict(status="MISSED_ENTRY",reason="ENTRY_DEADLINE")
                            else: continue
                        else:
                            # Legacy/open state can predate observed quote
                            # fills.  Never dereference a missing entry fill
                            # (or let malformed depth data kill the worker);
                            # retain the lifecycle and expose an explicit
                            # pending reason until valid evidence arrives.
                            quantity=None
                            missing_entry_fill=False
                            observed_entry_fill=pos.get("observed_entry_fill") if action=="EXIT" else None
                            if action=="EXIT" and not isinstance(observed_entry_fill,dict):
                                missing_entry_fill=True
                                fill=dict(status="PENDING",reason="ENTRY_FILL_EVIDENCE_MISSING")
                            else:
                                if action=="EXIT":
                                    quantity=observed_entry_fill.get("quantity")
                                    if quantity is None:
                                        missing_entry_fill=True
                                        fill=dict(status="PENDING",reason="ENTRY_FILL_EVIDENCE_MISSING")
                                if not missing_entry_fill:
                                    try:
                                        fill=quote_fill(quote,side=subject["side"],action=action,now=now,
                                            decision_at=ready,planned_at=planned,notional=100.,
                                            quantity=quantity,
                                            clock_offset_seconds=clock_offset_seconds,
                                            symbol=symbol,decision_id=subject.get('decision_id'),
                                            paper_intent_id=subject.get('paper_intent_id'))
                                    except (TypeError,ValueError,KeyError,OverflowError):
                                        fill=dict(status="PENDING",reason="INVALID_QUOTE_DATA")
                        if action=="ENTRY" and pd.Timestamp(now)>=pd.Timestamp(planned):
                            from .reference_pause import paused
                            if paused(self.state,subject,now):
                                fill=dict(status="MISSED_ENTRY",reason="REFERENCE_PAUSE_AT_ADMISSION")
                        new=[]
                        if fill["status"]=="MISSED_ENTRY":
                            new=[dict(event_type="research_paper_missed_entry",**pending,reason=fill["reason"],observed_at=str(now))]
                            self.state["pending"]=None
                        elif fill["status"]=="FILLED" and action=="ENTRY":
                            if (not subject.get('decision_id') or not subject.get('paper_intent_id')
                                    or fill.get('decision_id')!=subject.get('decision_id')
                                    or fill.get('paper_intent_id')!=subject.get('paper_intent_id')
                                    or fill.get('exchange_execution') is not False):
                                raise RuntimeError('observed entry fill decision/paper intent linkage mismatch')
                            if fill.get('fill_type')=='OBSERVED_QUOTE_PAPER':
                                self._persist_quote_source_snapshot(quote,symbol,fill)
                            taker_fee(fee_snapshot,self._symbol_key(symbol),fill["fill_time"])
                            if not pending.get("shadow_zero_leverage") or not pending.get("reference_exit"):
                                raise RuntimeError("raw reference profile required")
                            if any(pending.get(k) for k in ("stop_atr_mult","target_rr","catastrophic_stop_pct","risk_sizing_enabled")):
                                raise RuntimeError("protected/risk profile cannot masquerade as raw observation")
                            pending["reference_cost_assumptions"]={k:pending.get(k) for k in
                                ("fee_bps_round_trip","slippage_bps_per_side","execution_stress_bps")}
                            pending.update(fee_bps_round_trip=0.,slippage_bps_per_side=0.,execution_stress_bps=0.)
                            self._observed_fill_in_progress=True
                            try:
                                new=self._fill_pending_if_ready(symbol,dict(timestamp=pd.Timestamp(fill["fill_time"]).floor("h").isoformat(),open=fill["vwap"]),defer_bar_path=True)
                            finally:
                                self._observed_fill_in_progress=False
                            position=self.state.get("open")
                            if not position: raise RuntimeError("observed fill did not create lifecycle")
                            position.update(observed_entry_fill=fill,entry_bar_open=position["entry_time"],
                                entry_time=fill["fill_time"],decision_available_at=ready,
                                fill_quality=fill['fill_type'],
                                decision_id=subject['decision_id'],paper_intent_id=subject['paper_intent_id'],
                                exchange_execution=False,live_eligible=False,
                                entry_fee_snapshot=copy.deepcopy(fee_snapshot),
                                reference_cost_assumptions=pending["reference_cost_assumptions"])
                            new=[dict(event_type="research_paper_entry",**position)]
                        elif fill["status"]=="FILLED" and action=="EXIT":
                            if (not subject.get('decision_id') or not subject.get('paper_intent_id')
                                    or fill.get('decision_id')!=subject.get('decision_id')
                                    or fill.get('paper_intent_id')!=subject.get('paper_intent_id')
                                    or fill.get('exchange_execution') is not False):
                                raise RuntimeError('observed exit fill decision/paper intent linkage mismatch')
                            if fill.get('fill_type')=='OBSERVED_QUOTE_PAPER':
                                self._persist_quote_source_snapshot(quote,symbol,fill)
                            costs=observed_costs(symbol=self._symbol_key(symbol),side=pos["side"],
                                entry=pos["observed_entry_fill"],exit=fill,fee_snapshot=fee_snapshot,
                                entry_fee_snapshot=pos.get("entry_fee_snapshot"),
                                funding=(funding or {}).get(self._symbol_key(symbol),()),
                                funding_coverage=(funding_coverage or {}).get(self._symbol_key(symbol)))
                            trade=dict({**pos,**costs},observed_exit_fill=fill,exit_time=fill["fill_time"],
                                exit_fee_snapshot=copy.deepcopy(fee_snapshot),costs_available_at=fill.get('recovered_at',str(now)),
                                exit_price=fill["vwap"],exit_reason=pos["deferred_exit_reason"],
                                pnl_usdt=costs["net_pnl_usdt"],pnl_pct=costs["net_return_bps"]/100 if costs["net_return_bps"] is not None else None,
                                decision_id=subject['decision_id'],paper_intent_id=subject['paper_intent_id'],
                                exchange_execution=False,live_eligible=False)
                            self.state["trades"].append(trade)
                            self.state["open"]=None
                            if costs["cost_status"]=="COMPLETE":
                                from .reference_pause import record
                                record(self.state,trade)
                            new=[dict(event_type="research_paper_exit",**trade)]
                        for event in new:
                            self._persist_runtime_lifecycle(event["event_type"],event)
                        events.extend(new)
                        self._persist_active_lifecycle()
                # Mark valuation is intentionally after exits and entries:
                # it cannot finance an earlier admission or alter the event
                # ordering of a fill.  It only refreshes persisted open-state
                # observability from the exchange mark stream.
                self._mark_observed_positions(marks or {}, now,
                                              clock_offset_seconds=clock_offset_seconds)
                self._mark_stale_positions(now)
                self.state["pending"]=None
                self.state["open"]=None
                self._active_lifecycle_key=None
                self._restore_compatibility_view()
                if self.state!=before:
                    self._save()
        except BaseException:
            self.state=before
            self._active_lifecycle_key=active_before
            raise
        finally:
            self._processing_transaction=False
        if self.state!=before:
            atomic_json_write(self.path,self.state)
        return events

    def reconcile_observed_costs(self,*,now,funding,funding_coverage):
        """Settle missing cash evidence without revising any past decision/fill."""
        from .reference_observation_costs import observed_costs
        from .reference_pause import record
        if not self.quote_observation: raise RuntimeError("quote observation not enabled")
        before=copy.deepcopy(self.state)
        active_before=self._active_lifecycle_key
        self._processing_transaction=True
        events=[]
        try:
            with self.runtime_store.transaction():
                for trade in self.state.get("trades",[]):
                    if trade.get("cost_status")!="COST_INCOMPLETE": continue
                    symbol=self._symbol_key(trade["symbol"])
                    costs=observed_costs(symbol=symbol,side=trade["side"],entry=trade["observed_entry_fill"],
                        exit=trade["observed_exit_fill"],fee_snapshot=trade.get("exit_fee_snapshot"),
                        entry_fee_snapshot=trade.get("entry_fee_snapshot"),funding=funding.get(symbol,()),
                        funding_coverage=funding_coverage.get(symbol))
                    if costs["cost_status"]!="COMPLETE": continue
                    trade.update(costs,pnl_usdt=costs["net_pnl_usdt"],pnl_pct=costs["net_return_bps"]/100,
                                 costs_available_at=str(now))
                    record(self.state,trade)
                    self._activate_lifecycle(trade["symbol"],trade["component"])
                    event=dict(event_type="research_paper_cost_reconciled",**trade)
                    self._persist_runtime_lifecycle(event["event_type"],event)
                    events.append(event)
                self.state["pending"]=None
                self.state["open"]=None
                self._active_lifecycle_key=None
                self._restore_compatibility_view()
                if self.state!=before:
                    self._save()
        except BaseException:
            self.state=before
            self._active_lifecycle_key=active_before
            raise
        finally:
            self._processing_transaction=False
        if self.state!=before:
            atomic_json_write(self.path,self.state)
        return events

    def _timeframe_delta(self, frame: pd.DataFrame | None = None) -> str:
        if frame is not None and len(frame) >= 3:
            try:
                index = pd.to_datetime(frame.index, utc=True, errors="coerce").sort_values()
                deltas = index.to_series().diff().dropna()
                if len(deltas):
                    seconds = int(deltas.median().total_seconds())
                    if seconds > 0:
                        return f"{seconds}s"
            except Exception:
                pass
        timeframe = str(getattr(self.risk_engine.config, "timeframe", "1h")).lower()
        value = timeframe[:-1]
        unit = timeframe[-1:] or "h"
        try:
            number = int(value)
        except ValueError:
            number = 1
        return f"{number}{'min' if unit == 'm' else 'h'}"

    def _restore_compatibility_view(self) -> None:
        """Keep legacy state consumers seeing an active lifecycle without
        collapsing the durable per-symbol state model."""

        if self.state.get("pending") or self.state.get("open"):
            return
        for value in (self.state.get("lifecycles") or {}).values():
            if value.get("pending") or value.get("open"):
                self.state["pending"] = value.get("pending")
                self.state["open"] = value.get("open")
                return
