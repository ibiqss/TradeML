# -*- coding: utf-8 -*-
"""Preflight for the local four-sleeve shadow/paper runtime.

This is intentionally separate from ``preflight_check.py``.  The latter
contains gates for the older single-candidate live-risk evidence chain.  The
current shadow process is a no-trade, zero-leverage observation runtime with a
different registry and an independent four-sleeve audit.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv  # noqa: E402
except ImportError:  # local shadow preflight may run before optional dotenv install
    def load_dotenv(*_args, **_kwargs):
        return False

from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.strategies import RegimeShadowCandidateStrategy  # noqa: E402
from live_trading.core.shadow_bundle import load_shadow_bundle, validate_shadow_registry  # noqa: E402


REGISTRY = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
RUNTIME = ROOT / "analysis" / "reports" / "shadow_paper_runtime_readiness.json"
AUDIT = ROOT / "analysis" / "reports" / "shadow_paper_four_sleeve_readiness.json"
FREEZE = ROOT / "config" / "pipeline_freeze.json"
RUNTIME_ROOT = ROOT / "logs" / "runtime"
class Preflight:
    def __init__(self) -> None:
        self.passed = 0
        self.warnings = 0
        self.failed = 0

    def ok(self, message: str) -> None:
        self.passed += 1
        print(f"  [PASS] {message}")

    def warn(self, message: str) -> None:
        self.warnings += 1
        print(f"  [WARN] {message}")

    def fail(self, message: str) -> None:
        self.failed += 1
        print(f"  [FAIL] {message}")


def _read(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"  [FAIL] {path.name} okunamıyor: {exc}")
        return None
    return value if isinstance(value, dict) else None


def _is_empty_registry_reset(registry: dict[str, Any]) -> bool:
    """Recognize the explicit empty state without coercing malformed JSON."""

    count = registry.get("active_candidate_count", 0)
    if type(count) is not int or count < 0:
        raise ValueError("active_candidate_count must be a non-negative integer")
    candidates = registry.get("candidates", [])
    if not isinstance(candidates, list):
        raise ValueError("candidates must be a list")
    return (
        registry.get("registry_status") == "RESEARCH_RESTART_EMPTY"
        and count == 0
        and not candidates
    )


def _resolve_bundle_path(path: str | Path) -> Path:
    """Accept either an immutable bundle or the atomic latest pointer."""

    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    payload = _read(candidate)
    if isinstance(payload, dict) and payload.get("bundle_path") and not payload.get("schema_version"):
        pointed = Path(str(payload["bundle_path"]))
        resolved = (pointed if pointed.is_absolute() else ROOT / pointed).resolve()
        if not resolved.is_relative_to(ROOT.resolve()):
            raise ValueError("shadow bundle pointer escapes project root")
        return resolved
    return candidate


def _latest_runtime_heartbeat(timeframe: str) -> dict[str, Any] | None:
    """Read the newest durable runtime heartbeat without loading the ledger."""

    ledger = RUNTIME_ROOT / f"shadow_paper_{str(timeframe).lower()}" / "decision_ledger.jsonl"
    if not ledger.exists():
        return None
    try:
        with ledger.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 512 * 1024))
            raw = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(raw.splitlines()):
        try:
            item = json.loads(line)
        except (TypeError, ValueError):
            continue
        if item.get("event_type") == "research_paper_runtime_heartbeat":
            return item
    return None


def _runtime_flow_bootstrap_status(registry: dict[str, Any] | None) -> tuple[bool, str]:
    """Return live closed-bar perp-flow readiness for the active registry.

    The static research readiness report is intentionally immutable.  Once a
    worker is running, this check prevents that historical bootstrap caveat
    from being mistaken for the current runtime state.
    """

    required: dict[str, set[str]] = {"1h": set(), "5m": set()}
    for candidate in (registry or {}).get("candidates", []):
        if not isinstance(candidate, dict) or candidate.get("status") != "SHADOW_OBSERVATION_ALLOWED":
            continue
        timeframe = str(candidate.get("timeframe", "")).lower().strip()
        if timeframe not in required:
            continue
        ref = candidate.get("shadow_bundle") or candidate.get("bundle_path")
        if not ref:
            continue
        try:
            bundle = _read(_resolve_bundle_path(str(ref))) or {}
        except Exception:
            bundle = {}
        required[timeframe].update(str(symbol) for symbol in (bundle.get("symbols") or []))

    now = datetime.now(timezone.utc)
    missing: list[str] = []
    for timeframe, symbols in required.items():
        if not symbols:
            continue
        heartbeat = _latest_runtime_heartbeat(timeframe)
        if not heartbeat:
            missing.append(f"{timeframe}:heartbeat_missing")
            continue
        try:
            heartbeat_at = datetime.fromisoformat(str(heartbeat.get("ts", "")).replace("Z", "+00:00"))
            if heartbeat_at.tzinfo is None:
                heartbeat_at = heartbeat_at.replace(tzinfo=timezone.utc)
            if (now - heartbeat_at).total_seconds() > 180:
                missing.append(f"{timeframe}:heartbeat_stale")
        except (TypeError, ValueError):
            missing.append(f"{timeframe}:heartbeat_invalid")
            continue
        data_status = heartbeat.get("data_status") or {}
        for symbol in sorted(symbols):
            flow = ((data_status.get(symbol) or {}).get("research_flow") or {}).get("perp") or {}
            if not flow.get("last_event_at"):
                missing.append(f"{timeframe}:{symbol}:perp_trade_missing")

    if missing:
        return False, ", ".join(missing)
    return True, "active runtime heartbeat and closed-bar perp flow are present"


def check_dependencies(p: Preflight) -> None:
    required = ("dotenv", "yaml", "pandas", "numpy", "pyarrow", "ccxt", "aiohttp", "websockets")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        p.fail(f"Eksik Python paketleri: {', '.join(missing)}")
    else:
        p.ok("Python shadow runtime bağımlılıkları yüklü")


def check_environment(p: Preflight) -> None:
    load_dotenv(ROOT / ".env")
    missing = [name for name in ("BINANCE_API_KEY", "BINANCE_API_SECRET") if not os.getenv(name)]
    if missing:
        # Public candles can work without credentials, but the local runtime
        # should not be considered fully configured until both are present.
        p.warn(f".env eksik: {', '.join(missing)} (public veri çalışabilir, hesap senkronu çalışmaz)")
    else:
        p.ok(".env Binance kimlik bilgileri mevcut (değerler yazdırılmadı)")


def check_artifacts(p: Preflight) -> None:
    registry = _read(REGISTRY)
    runtime = _read(RUNTIME)
    audit = _read(AUDIT)
    if registry is None:
        p.fail(f"Registry yok/bozuk: {REGISTRY}")
    else:
        candidates = registry.get("candidates", [])
        try:
            empty_reset = _is_empty_registry_reset(registry)
        except ValueError as exc:
            empty_reset = False
            p.fail(f"Registry sayaç/aday şekli geçersiz: {exc}")
        active_candidates = [
            item for item in candidates
            if isinstance(item, dict) and item.get("status") == "SHADOW_OBSERVATION_ALLOWED"
        ]
        statuses = {str(item.get("status")) for item in active_candidates}
        # ``blocking_issue`` records the separate live gate (live is
        # intentionally disabled), not a shadow observation block.
        blockers = [
            item for item in active_candidates
            if str(item.get("status")) in {"BLOCKED", "SHADOW_BLOCKED"}
            or str(item.get("shadow_observation")) == "BLOCKED"
        ]
        if empty_reset:
            p.ok("Registry bilinçli research reset durumunda; eski bundle başlatılmayacak")
        else:
            try:
                entries = validate_shadow_registry(REGISTRY)
                components = {str(item["registry"].get("paper_component")) for item in entries}
                p.ok(f"Registry'den {len(components)} aktif shadow component ve bundle/profile lineage doğrulandı")
            except Exception as exc:
                p.fail(f"Registry/bundle/profile lineage geçersiz: {exc}")
        if empty_reset:
            p.ok("Aktif aday yok; shadow gözlemi yeni blueprint paketlenene kadar kapalı")
        elif statuses == {"SHADOW_OBSERVATION_ALLOWED"} and not blockers:
            p.ok("Registry adayları runtime shadow durumunda; research caveat ayrı tutuluyor")
        else:
            p.fail("Registry aktif adaylarında shadow blokajı var")
        # The old registry status is not a bundle contract. Never allow a
        # legacy evidence JSON to start the runtime after the global freeze is
        # lifted; every candidate must point to a loadable immutable bundle.
        for item in active_candidates:
            if not isinstance(item, dict):
                continue
            bundle_ref = item.get("shadow_bundle") or item.get("bundle_path") or item.get("evidence_bundle")
            if not bundle_ref:
                p.fail(f"Legacy candidate bundle eksik: {item.get('candidate_id')}")
                continue
            try:
                bundle = load_shadow_bundle(_resolve_bundle_path(str(bundle_ref)), require_unfrozen=False)
                profile = bundle.get("execution_profile") or {}
                if not bundle.get("run_id") or not bundle.get("candidate_version") or not profile.get("profile_id"):
                    p.fail(f"Immutable bundle lineage eksik: {item.get('candidate_id')}")
                else:
                    p.ok(f"Immutable bundle lineage doğrulandı: {item.get('candidate_id')}")
            except Exception as exc:
                p.fail(f"Legacy/uyumsuz bundle: {item.get('candidate_id')}: {exc}")
    runtime_ready_decisions = {
        "READY_FOR_EXPLICIT_SHADOW_OPT_IN",
        # The freeze is an independent operational switch.  A structurally
        # valid runtime may therefore report a freeze-blocked decision without
        # making the bundle/lifecycle contract itself invalid.
        "BLOCKED_BY_PIPELINE_DEBUG_FREEZE",
    }
    reset_runtime = runtime and runtime.get("status") == "PAUSED_NO_ACTIVE_REGISTRY"
    if reset_runtime:
        if runtime.get("execution_allowed") is False and runtime.get("live_execution_enabled") is False:
            p.ok("Runtime bilinçli reset/paused; gerçek emir ve yeni shadow sinyali kapalı")
        else:
            p.fail("Reset runtime readiness güvenli kapalı durumu doğrulanamadı")
    elif runtime and runtime.get("decision") in runtime_ready_decisions:
        if runtime.get("live_orders_enabled") is False and runtime.get("primary_strategy") == "no_trade":
            p.ok("Runtime readiness no-trade/gerçek-emir-kapalı; freeze ayrı gate")
        else:
            p.fail("Runtime readiness canlı emir güvenlik sözleşmesini geçemedi")
    else:
        p.fail("Runtime readiness raporu hazır değil/eksik")
    context_gate = str((runtime or {}).get("context_gate", ""))
    if context_gate == "PASS":
        p.ok("Research context static tail hazır")
    elif context_gate == "RUNTIME_STREAM_BOOTSTRAP_REQUIRED":
        ready, detail = _runtime_flow_bootstrap_status(registry)
        if ready:
            p.ok("Research context runtime closed-bar perp flow bootstrap hazır")
        else:
            p.warn(
                "Research context şeması/warmup hazır; runtime closed-bar perp flow bootstrap bekliyor: "
                + detail
            )
    else:
        p.fail(f"Research context gate bloklu: {context_gate or 'missing'}")
    if audit and audit.get("status") == "RESEARCH_RESTART_REQUIRED" and audit.get("execution_allowed") is False:
        p.ok("Dört-sleeve audit research reset durumunu bildiriyor; lifecycle başlatılmıyor")
    elif audit and audit.get("decision") == "SHADOW_READY_ALL_FOUR":
        p.ok("Adapter + paper lifecycle dört sleeve için geçti")
    else:
        p.fail("Dört-sleeve adapter/lifecycle audit geçmedi")


def check_config(p: Preflight) -> None:
    try:
        cfg = BotConfig.from_project_config(dry_run_override=True)
    except Exception as exc:
        p.fail(f"Shadow config okunamadı: {exc}")
        return
    cfg.strategy_mode = "no_trade"
    cfg.ml_shadow_mode = True
    cfg.ml_shadow_strategy = "regime_shadow_candidates"
    cfg.research_paper_enabled = True
    cfg.research_live_execution_enabled = False
    cfg.research_paper_risk_sizing_enabled = False
    registry_payload = _read(REGISTRY) or {}
    try:
        empty_reset = _is_empty_registry_reset(registry_payload)
    except ValueError as exc:
        empty_reset = False
        p.fail(f"Registry sayaç/aday şekli geçersiz: {exc}")
    try:
        entries = validate_shadow_registry(REGISTRY)
        registry_components = {str(item["registry"].get("paper_component")) for item in entries}
        registry_symbols = {
            str(symbol)
            for item in entries
            for symbol in (item["bundle"].get("symbols") or [])
        }
    except Exception:
        registry_components = set()
        registry_symbols = set()
    cfg.research_paper_components = sorted(registry_components)
    cfg.symbols = sorted(registry_symbols)
    checks = {
        "dry_run": bool(cfg.dry_run),
        "strategy_mode": cfg.strategy_mode == "no_trade",
        "shadow_adapter": cfg.ml_shadow_strategy == "regime_shadow_candidates",
        "paper_enabled": bool(cfg.research_paper_enabled),
        "live_execution_disabled": not bool(cfg.research_live_execution_enabled),
        "risk_sizing_disabled": not bool(cfg.research_paper_risk_sizing_enabled),
        "components": empty_reset or (bool(registry_components) and set(cfg.research_paper_components or []) == registry_components),
        "symbols": empty_reset or (bool(registry_symbols) and set(cfg.symbols or []) == registry_symbols),
    }
    if all(checks.values()):
        p.ok("Explicit --shadow-paper config no-trade/1x paper sözleşmesiyle uyumlu")
    else:
        p.fail("Shadow config uyuşmazlığı: " + ", ".join(k for k, ok in checks.items() if not ok))
    strategy = RegimeShadowCandidateStrategy(cfg)
    if strategy.name == "regime_shadow_candidates":
        p.ok("Shadow adapter import ediliyor")
    else:
        p.fail("Shadow adapter adı beklenenden farklı")


def check_entrypoint(p: Preflight) -> None:
    command = [sys.executable, str(ROOT / "live_trading" / "live_botv2.py"), "--help"]
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30, check=False)
    except subprocess.TimeoutExpired:
        p.fail("live_botv2 CLI zaman aşımına uğradı")
        return
    except OSError as exc:
        p.fail(f"live_botv2 CLI başlatılamadı: {exc}")
        return
    if result.returncode == 0 and "--shadow-paper" in result.stdout:
        p.ok("live_botv2 --shadow-paper CLI çalışıyor")
    else:
        p.fail("live_botv2 CLI çalışmadı: " + (result.stderr.strip()[-300:] or "bilinmeyen hata"))


def check_bundle(p: Preflight, bundle_path: str) -> None:
    try:
        bundle = load_shadow_bundle(_resolve_bundle_path(bundle_path), require_unfrozen=True, verify_manifest=True)
    except Exception as exc:
        p.fail(f"Shadow bundle geçersiz: {exc}")
        return
    if bundle.get("live_execution_enabled") is not False:
        p.fail("Bundle live execution kapalı değil")
        return
    profile = bundle.get("execution_profile") or {}
    if str(profile.get("profile_id")) and str(profile.get("timeframe", bundle.get("timeframe"))).lower() == str(bundle.get("timeframe")).lower():
        p.ok(f"Immutable shadow bundle contract doğrulandı: {bundle.get('bundle_id')}")
    else:
        p.fail("Bundle execution profile/timeframe uyuşmuyor")


def main() -> int:
    parser = argparse.ArgumentParser(description="Local shadow preflight")
    parser.add_argument("--bundle", default="", help="Validate one immutable ShadowBundle instead of the legacy four-sleeve registry")
    args = parser.parse_args()
    print("=" * 64)
    print("  LOCAL FOUR-SLEEVE SHADOW PREFLIGHT")
    print("=" * 64)
    p = Preflight()
    freeze = _read(FREEZE)
    if not isinstance(freeze, dict) or (
        str(freeze.get("status", "")).startswith("FROZEN_")
        or freeze.get("allow_new_shadow_signals") is not True
    ):
        status = freeze.get("status", "MISSING") if isinstance(freeze, dict) else "MISSING"
        p.fail(f"Pipeline {status}; yeni shadow sinyali üretimi kilitli")
        print("\n" + "=" * 64)
        print(f"  Passed: {p.passed} | Warnings: {p.warnings} | Failed: {p.failed}")
        print("  SHADOW RUNTIME BLOCKED")
        return 1
    check_dependencies(p)
    check_environment(p)
    if args.bundle:
        check_bundle(p, args.bundle)
    else:
        check_artifacts(p)
        check_config(p)
    check_entrypoint(p)
    print("\n" + "=" * 64)
    print(f"  Passed: {p.passed} | Warnings: {p.warnings} | Failed: {p.failed}")
    if p.failed:
        print("  SHADOW RUNTIME BLOCKED")
        return 1
    print("  SHADOW RUNTIME READY FOR EXPLICIT LOCAL OPT-IN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
