# -*- coding: utf-8 -*-
"""
Remote verification script — runs ON Oracle after deploy.
Validates that all modules import correctly on Python 3.9
and config is sane.

This file is uploaded to Oracle by deploy.py, executed, then deleted.
"""

import sys
import json
import os
from pathlib import Path

if sys.platform == "win32":  # keep local dry-run diagnostics readable too
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PASSED = 0
FAILED = 0


def ok(msg):
    global PASSED
    PASSED += 1
    print(f"  ✅ {msg}")


def fail(msg, detail=""):
    global FAILED
    FAILED += 1
    print(f"  ❌ {msg}")
    if detail:
        print(f"     → {detail}")


def check_imports():
    """Try importing all bot modules."""
    print("\n🔍 Import Check")
    modules = [
        "analysis.pipeline_contracts",
        "analysis.spot_perp_flow_features",
        "data.stream_archive",
        "live_trading.core.config",
        "live_trading.core.models",
        "live_trading.core.position",
        "live_trading.core.risk_engine",
        "live_trading.core.order_executor",
        "live_trading.core.data_fetcher",
        "live_trading.core.signal_engine",
        "live_trading.core.entry_engine",
        "live_trading.core.exit_engine",
        "live_trading.core.bot",
        "live_trading.core.shadow_bundle",
        "live_trading.core.research_paper",
        "live_trading.core.research_context",
        "live_trading.core.runtime_store",
        "live_trading.strategies",
    ]

    for mod in modules:
        try:
            __import__(mod)
            ok(f"{mod}")
        except Exception as e:
            fail(f"{mod}", str(e)[:200])


def check_config():
    """Validate deployed BotConfig using project config files."""
    print("\n🔍 Config Validation")
    try:
        from live_trading.core.config import BotConfig

        cfg = BotConfig.from_project_config(project_root=PROJECT_ROOT)

        checks = [
            (cfg.risk_per_trade <= 0.10, f"risk_per_trade={cfg.risk_per_trade} ≤ 0.10"),
            (cfg.leverage <= 20, f"leverage={cfg.leverage} ≤ 20"),
            (
                cfg.max_total_drawdown <= 0.20,
                f"max_drawdown={cfg.max_total_drawdown} ≤ 0.20",
            ),
            (cfg.sl_atr_mult > 0, f"sl_atr_mult={cfg.sl_atr_mult} > 0"),
            (cfg.tp_atr_mult > 0, f"tp_atr_mult={cfg.tp_atr_mult} > 0"),
            (cfg.max_positions >= 1, f"max_positions={cfg.max_positions} ≥ 1"),
            (cfg.min_notional >= 5.0, f"min_notional={cfg.min_notional} ≥ 5.0"),
            (hasattr(cfg, "filter_rsi_guard"), "filter_rsi_guard exists"),
            (hasattr(cfg, "exit_vol_dryup"), "exit_vol_dryup exists"),
            (hasattr(cfg, "exit_mom_fade"), "exit_mom_fade exists"),
            (
                PROJECT_ROOT.joinpath("config", "settings.yaml").exists(),
                "settings.yaml deployed",
            ),
            (
                PROJECT_ROOT.joinpath("config", "risk.yaml").exists(),
                "risk.yaml deployed",
            ),
        ]

        for passed, desc in checks:
            if passed:
                ok(desc)
            else:
                fail(desc)

    except Exception as e:
        fail(f"BotConfig creation failed", str(e)[:200])


def check_strategy():
    """Validate the current registry/bundle architecture.

    The former ``strategies/active/active.json`` pointer was intentionally
    retired.  Verifying it here made every isolated release fail even though
    the runtime now consumes the explicit registry and immutable bundles.
    """
    print("\n🔍 Strategy Validation")
    registry_path = PROJECT_ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
    if not registry_path.exists():
        fail("shadow registry not found", str(registry_path))
        return

    try:
        from live_trading.core.shadow_bundle import validate_shadow_registry

        registry_payload = json.loads(registry_path.read_text(encoding="utf-8"))
        empty_reset = (
            isinstance(registry_payload, dict)
            and registry_payload.get("registry_status") == "RESEARCH_RESTART_EMPTY"
            and int(registry_payload.get("active_candidate_count", 0) or 0) == 0
            and not registry_payload.get("candidates")
        )
        if empty_reset:
            ok("Research reset registry valid; no shadow bundle is eligible to start")
            entries = []
        else:
            entries = validate_shadow_registry(registry_path)
        if not empty_reset:
            if len(entries) != 4:
                fail("active shadow registry must contain four sleeves", str(len(entries)))
                return
            sleeves = {str(item["registry"].get("sleeve") or "") for item in entries}
            if len(sleeves) != 4:
                fail("shadow registry sleeves are not unique", str(sorted(sleeves)))
                return
            for entry in entries:
                candidate = entry["registry"]
                bundle = entry["bundle"]
                if bundle.get("live_execution_enabled") is True:
                    fail("bundle enables live execution", str(candidate.get("candidate_id")))
                elif bundle.get("live_eligibility") != "LIVE_INELIGIBLE":
                    fail("bundle is not live-ineligible", str(candidate.get("candidate_id")))
                else:
                    ok(
                        f"Bundle valid: {candidate.get('candidate_id')} "
                        f"({candidate.get('sleeve')})"
                    )

        approval_path = PROJECT_ROOT / "config" / "live_approval.json"
        if not approval_path.exists():
            fail("live approval manifest not found", str(approval_path))
        else:
            approval = json.loads(approval_path.read_text(encoding="utf-8"))
            if not isinstance(approval, dict):
                fail("live approval manifest is not an object", str(approval_path))
            else:
                ok(f"Live approval manifest present (status={approval.get('status', 'UNKNOWN')})")

    except Exception as e:
        fail("shadow registry/bundle validation failed", str(e)[:300])


def check_no_pycache():
    """Ensure no __pycache__ directories exist."""
    print("\n🔍 Clean Build Check")
    import subprocess

    result = subprocess.run(
        ["find", str(PROJECT_ROOT), "-name", "__pycache__"],
        capture_output=True,
        text=True,
    )
    dirs = [d for d in result.stdout.strip().split("\n") if d]

    if dirs:
        fail(f"Found {len(dirs)} __pycache__ directories", "; ".join(dirs[:3]))
    else:
        ok("No __pycache__ directories")


def check_python_version():
    """Check Python version."""
    print("\n🔍 Python Version")
    v = sys.version_info
    ok(f"Python {v.major}.{v.minor}.{v.micro}")
    if v < (3, 9):
        fail("Python 3.9+ required")


def main():
    print("=" * 50)
    print("  🔍 REMOTE VERIFICATION — Oracle Cloud")
    print("=" * 50)

    check_python_version()
    check_no_pycache()
    check_imports()
    check_config()
    check_strategy()

    print("\n" + "=" * 50)
    if FAILED > 0:
        print(f"  ❌ FAILED: {FAILED} checks — DO NOT START BOT")
        return 1
    else:
        print(f"  ✅ ALL {PASSED} CHECKS PASSED")
        return 0


if __name__ == "__main__":
    sys.exit(main())
