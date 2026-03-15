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
        "live_trading.strategies.base",
        "live_trading.strategies.indicator_combo",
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

        cfg = BotConfig.from_project_config(project_root=Path.home())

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
                Path.home().joinpath("config", "settings.yaml").exists(),
                "settings.yaml deployed",
            ),
            (
                Path.home().joinpath("config", "risk.yaml").exists(),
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
    """Validate strategy pointer and resolved active strategy."""
    print("\n🔍 Strategy Validation")
    ptr_path = os.path.expanduser("~/strategies/active/active.json")

    if not os.path.exists(ptr_path):
        fail("active pointer not found", ptr_path)
        return

    try:
        with open(ptr_path) as f:
            ptr = json.load(f)

        rel = str(ptr.get("active_strategy", "")).strip()
        if not rel:
            fail("active pointer missing active_strategy", ptr_path)
            return

        target = os.path.expanduser("~/" + rel)
        if not os.path.exists(target):
            fail("active strategy target not found", target)
            return

        with open(target) as f:
            data = json.load(f)

        combo = data.get("combo", {})
        sl = combo.get("hard_stop_loss_atr")
        tp = combo.get("tp_atr_mult")
        trail = combo.get("trailing_step_atr")

        if sl and tp and trail:
            ok(f"Combo valid: SL={sl} TP={tp} Trail={trail}")
        else:
            fail("Combo missing required keys", f"SL={sl} TP={tp} Trail={trail}")

    except Exception as e:
        fail("active strategy parse error", str(e))


def check_no_pycache():
    """Ensure no __pycache__ directories exist."""
    print("\n🔍 Clean Build Check")
    import subprocess

    result = subprocess.run(
        ["find", os.path.expanduser("~/live_trading"), "-name", "__pycache__"],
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
