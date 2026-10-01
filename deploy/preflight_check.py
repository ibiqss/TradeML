# -*- coding: utf-8 -*-
"""
Pre-deploy validation script for live bot.
Catches ALL the bugs that plagued us: missing awaits, config mismatches,
Python 3.9 incompatibility, order ID type issues, etc.

Usage:
    py deploy/preflight_check.py

Exit code 0 = all checks passed, safe to deploy.
Exit code 1 = BLOCKED — fix issues before deploying.
"""

import sys

# Force UTF-8 output on Windows (cp1254 doesn't support emoji)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import py_compile
import re
from pathlib import Path
from typing import List, Tuple

# Project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_trading.core.config import BotConfig

LIVE_DIR = ROOT / "live_trading"
CORE_DIR = LIVE_DIR / "core"
STRATEGY_DIR = LIVE_DIR / "strategies"
LIVE_READINESS_REPORT = ROOT / "analysis" / "reports" / "high_return_live_readiness_2026_report.json"
LIVE_CONTEXT_REPORT = ROOT / "analysis" / "reports" / "live_research_context_audit_2026_report.json"
LIFECYCLE_REPLAY_REPORT = ROOT / "analysis" / "reports" / "shadow_paper_lifecycle_replay_2026_report.json"
LIVE_RISK_REPORT = ROOT / "analysis" / "reports" / "live_risk_candidate_2026_report.json"

# Results tracking
_passed: List[str] = []
_failed: List[Tuple[str, str]] = []
_warned: List[Tuple[str, str]] = []


def _ok(msg: str) -> None:
    _passed.append(msg)
    print(f"  ✅ {msg}")


def _fail(msg: str, detail: str = "") -> None:
    _failed.append((msg, detail))
    print(f"  ❌ {msg}")
    if detail:
        print(f"     → {detail}")


def _warn(msg: str, detail: str = "") -> None:
    _warned.append((msg, detail))
    print(f"  ⚠️  {msg}")
    if detail:
        print(f"     → {detail}")


# =========================================================================
# CHECK 1: Syntax validation — all .py files must compile
# =========================================================================
def check_syntax() -> None:
    print("\n🔍 [1/8] Syntax Check")
    py_files = list(LIVE_DIR.rglob("*.py"))
    py_files = [f for f in py_files if "__pycache__" not in str(f)]

    errors = []
    for f in py_files:
        try:
            py_compile.compile(str(f), doraise=True)
        except py_compile.PyCompileError as e:
            errors.append((f.relative_to(ROOT), str(e)))

    if errors:
        for path, err in errors:
            _fail(f"Syntax error: {path}", err)
    else:
        _ok(f"{len(py_files)} Python files — syntax OK")


# =========================================================================
# CHECK 2: Python 3.9 compatibility — no X | Y union syntax
# =========================================================================
def check_python39_compat() -> None:
    print("\n🔍 [2/8] Python 3.9 Compatibility")
    py_files = list(LIVE_DIR.rglob("*.py"))
    py_files = [f for f in py_files if "__pycache__" not in str(f)]

    # Pattern: catches `def foo(x: int | str)` and `x: dict | None` etc.
    # But NOT `from __future__ import annotations` guarded files
    issues = []
    for f in py_files:
        content = f.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines()

        has_future_annotations = "from __future__ import annotations" in content

        if has_future_annotations:
            continue  # PEP 604 unions are fine with future annotations

        for i, line in enumerate(lines, 1):
            # Skip comments and strings
            stripped = line.split("#")[0].strip()
            if not stripped:
                continue
            # Look for `type | type` patterns in annotations (not bitwise OR)
            # Match patterns like `: int | None`, `-> str | None`, `: Optional[dict] | list`
            if re.search(r"(?:->|:)\s*[A-Za-z_][\w\[\], ]*\s*\|\s*[A-Za-z_]", stripped):
                issues.append((f.relative_to(ROOT), i, stripped))

    if issues:
        for path, line, content in issues[:5]:
            _fail(f"Python 3.10+ syntax: {path}:{line}", content)
    else:
        _ok("No Python 3.10+ union syntax (safe for 3.9)")


# =========================================================================
# CHECK 3: Await audit — exchange API calls must be awaited
# =========================================================================
def check_await_audit() -> None:
    print("\n🔍 [3/8] Await Audit (exchange API calls)")
    py_files = list(CORE_DIR.glob("*.py"))
    py_files = [f for f in py_files if "__pycache__" not in str(f)]

    # Exchange methods that MUST be awaited
    exchange_methods = [
        "fetch_ohlcv",
        "fetch_ticker",
        "fetch_balance",
        "fetch_positions",
        "fetch_open_orders",
        "fetch_order",
        "fetch_funding_rate",
        "create_order",
        "create_market_order",
        "cancel_order",
        "close",
    ]

    issues = []
    for f in py_files:
        content = f.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines()

        for i, line in enumerate(lines, 1):
            stripped = line.split("#")[0].strip()
            for method in exchange_methods:
                pattern = f".{method}("
                if pattern in stripped:
                    # Check if line has await
                    has_await = "await" in stripped
                    # Check if isawaitable is used nearby (within 3 lines)
                    context_start = max(0, i - 4)
                    context_end = min(len(lines), i + 3)
                    nearby = "\n".join(lines[context_start:context_end])
                    has_isawaitable = "isawaitable" in nearby

                    is_assignment_without_await = (
                        "=" in stripped and not has_await and not has_isawaitable
                    )

                    if is_assignment_without_await:
                        issues.append((f.relative_to(ROOT), i, method, stripped[:80]))

    if issues:
        for path, line, method, content in issues:
            _fail(f"Missing await: {path}:{line} — .{method}()", content)
    else:
        _ok("All exchange API calls properly awaited")


# =========================================================================
# CHECK 4: Order ID safety — comparisons must use str()
# =========================================================================
def check_order_id_safety() -> None:
    print("\n🔍 [4/8] Order ID Type Safety")
    py_files = list(CORE_DIR.glob("*.py"))

    # Pattern: o["id"] == some_var without str() wrapping
    issues = []
    for f in py_files:
        content = f.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines()

        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            # Match direct ID comparison without str()
            if re.search(r"o\[.id.\]\s*==\s*(?!str\()", stripped):
                issues.append((f.relative_to(ROOT), i, stripped[:80]))
            # Also check the reverse: var == o["id"]
            if re.search(r"==\s*o\[.id.\]", stripped) and "str(" not in stripped:
                issues.append((f.relative_to(ROOT), i, stripped[:80]))

    if issues:
        for path, line, content in issues:
            _fail(f"Unsafe order ID comparison: {path}:{line}", content)
    else:
        _ok("All order ID comparisons use str() conversion")


# =========================================================================
# CHECK 5: Config field coverage — used fields must exist in BotConfig
# =========================================================================
def check_config_parity() -> None:
    print("\n🔍 [5/8] Config Field Parity")

    config_file = CORE_DIR / "config.py"
    if not config_file.exists():
        _fail("config.py not found!")
        return

    config_content = config_file.read_text(encoding="utf-8", errors="replace")

    # Extract BotConfig field names from dataclass
    config_fields = set()
    in_botconfig = False
    for line in config_content.splitlines():
        if "class BotConfig" in line:
            in_botconfig = True
            continue
        if in_botconfig:
            if line.strip().startswith("def ") or line.strip().startswith("class "):
                if "@" not in line:
                    break
            match = re.match(r"\s+(\w+)\s*:\s*\w+", line)
            if match:
                config_fields.add(match.group(1))

    # Scan all core files for self.config.FIELD usage
    used_fields = set()
    missing = []
    py_files = list(CORE_DIR.glob("*.py"))
    py_files.extend(STRATEGY_DIR.glob("*.py"))

    for f in py_files:
        if f.name == "config.py":
            continue
        content = f.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(r"self\.config\.(\w+)", content):
            field = match.group(1)
            used_fields.add(field)
            if field not in config_fields:
                # Find line number
                line_num = content[: match.start()].count("\n") + 1
                missing.append((f.relative_to(ROOT), line_num, field))

    if missing:
        for path, line, field in missing:
            _fail(
                f"Missing config field: {path}:{line}",
                f"self.config.{field} — not in BotConfig",
            )
    else:
        _ok(
            f"Config parity OK — {len(used_fields)} fields used, all exist in BotConfig"
        )


# =========================================================================
# CHECK 6: Frozen research-paper candidate validation
# =========================================================================
def check_strategy_active() -> None:
    print("\n🔍 [6/8] Four-Sleeve Shadow Contract")

    import json

    registry_path = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
    audit_path = ROOT / "analysis" / "reports" / "shadow_paper_four_sleeve_readiness.json"
    runtime_path = ROOT / "analysis" / "reports" / "shadow_paper_runtime_readiness.json"
    freeze_path = ROOT / "config" / "pipeline_freeze.json"

    try:
        from live_trading.core.shadow_bundle import load_shadow_bundle, validate_shadow_registry

        entries = validate_shadow_registry(registry_path)
        active = [
            item for item in json.loads(registry_path.read_text(encoding="utf-8")).get("candidates", [])
            if item.get("status") == "SHADOW_OBSERVATION_ALLOWED"
        ]
        if len(entries) == 4 and len(active) == 4 and len({item["registry"].get("sleeve") for item in entries}) == 4:
            _ok("Dört aktif sleeve ve benzersiz registry lineage doğrulandı")
        else:
            _fail("Dört-sleeve registry sayısı/benzersizliği geçersiz")
        for entry in entries:
            candidate = entry["registry"]
            bundle = load_shadow_bundle(entry["bundle_path"], require_unfrozen=False, verify_manifest=True)
            profile = bundle.get("execution_profile") or {}
            if bundle.get("live_execution_enabled") is False and profile.get("profile_id"):
                _ok(f"Bundle contract PASS: {candidate.get('candidate_id')}")
            else:
                _fail(f"Bundle contract FAIL: {candidate.get('candidate_id')}")
    except Exception as exc:
        _fail("Four-sleeve registry/bundle contract okunamadı", str(exc))

    for path, validator, label in (
        (audit_path, lambda value: value.get("decision") == "SHADOW_READY_ALL_FOUR", "four-sleeve audit"),
        (runtime_path, lambda value: value.get("primary_strategy") == "no_trade" and value.get("live_orders_enabled") is False, "runtime no-trade"),
    ):
        if not path.exists():
            _fail(f"Required current report missing: {path.name}")
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            _ok(f"Current report PASS: {label}") if validator(value) else _fail(f"Current report FAIL: {label}")
        except Exception as exc:
            _fail(f"Current report unreadable: {path.name}", str(exc))

    if not freeze_path.exists():
        _fail("Safety freeze manifest missing", str(freeze_path))
    else:
        try:
            freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
            if not isinstance(freeze, dict):
                _fail("Safety freeze okunamadı", "manifest bir JSON object değil")
            elif freeze.get("allow_live_orders") is not False:
                # Shadow observation may be enabled, but real orders never are.
                _fail("Safety freeze canlı emirleri kapatmıyor")
            elif freeze.get("status") == "UNFROZEN_FOR_SHADOW_OBSERVATION" and freeze.get("allow_new_shadow_signals") is True:
                _ok("Safety boundary: shadow gözlemi açık, gerçek emirler kapalı")
            elif str(freeze.get("status", "")).startswith("FROZEN_") and freeze.get("allow_new_shadow_signals") is False:
                _ok("Safety boundary: shadow ve gerçek emirler kapalı")
            else:
                _fail("Safety freeze durumu geçersiz", str(freeze.get("status")))
        except Exception as exc:
            _fail("Safety freeze okunamadı", str(exc))


# =========================================================================
# CHECK 7: No hardcoded secrets
# =========================================================================
def check_no_secrets() -> None:
    print("\n🔍 [7/8] Hardcoded Secrets")
    py_files = list(LIVE_DIR.rglob("*.py"))
    py_files = [f for f in py_files if "__pycache__" not in str(f)]

    # NOTE: Keep this conservative to avoid false positives from long identifiers/paths.
    # Heuristic: quoted token-like strings of length >= 32 with only [A-Za-z0-9],
    # plus explicit api_key/secret/password assignments.
    secret_patterns = [
        (r'["\'][A-Za-z0-9]{32,}["\']', "possible API key"),
        (r'api_key\s*=\s*["\'][^"\']+["\']', "hardcoded api_key"),
        (r'secret\s*=\s*["\'][^"\']+["\']', "hardcoded secret"),
        (r'password\s*=\s*["\'][^"\']+["\']', "hardcoded password"),
    ]

    issues = []
    for f in py_files:
        content = f.read_text(encoding="utf-8", errors="replace")
        for pattern, desc in secret_patterns:
            for match in re.finditer(pattern, content):
                # Exclude obvious non-secrets
                val = match.group()
                # Extra guard: skip tokens that are not "key-like" (require digit+letter)
                inner = val.strip("\"'")
                if pattern == r'["\'][A-Za-z0-9]{32,}["\']':
                    if not (
                        any(c.isdigit() for c in inner)
                        and any(c.isalpha() for c in inner)
                    ):
                        continue
                if any(
                    x in val.lower()
                    for x in [
                        "test",
                        "example",
                        "placeholder",
                        "none",
                        "null",
                        "default",
                        "dry_run",
                        "cpython",
                        "wss://",
                        "http",
                        "solusdt",
                        "binance",
                        "kline",
                        "stream",
                        "discovery",
                        "strategy",
                        "indicator",
                        "config",
                        "interval",
                        "seconds",
                        "minutes",
                        "delay",
                        "notional",
                        "threshold",
                        "timeout",
                        "initial",
                    ]
                ):
                    continue
                line_num = content[: match.start()].count("\n") + 1
                issues.append((f.relative_to(ROOT), line_num, desc))

    if issues:
        for path, line, desc in issues[:3]:
            _fail(f"Possible secret: {path}:{line}", desc)
    else:
        _ok("No hardcoded secrets detected")


# =========================================================================
# CHECK 8: Traceback in error handlers
# =========================================================================
def check_traceback_logging() -> None:
    print("\n🔍 [8/8] Error Handler Traceback")

    bot_file = CORE_DIR / "bot.py"
    if not bot_file.exists():
        _warn("bot.py not found")
        return

    content = bot_file.read_text(encoding="utf-8", errors="replace")

    has_traceback_import = "import traceback" in content
    has_format_exc = "traceback.format_exc()" in content or "format_exc" in content

    if not has_traceback_import:
        _warn("bot.py: No `import traceback` — errors won't show full stack trace")
    elif not has_format_exc:
        _warn("bot.py: traceback imported but format_exc() not used in error handlers")
    else:
        _ok("Error handlers include traceback logging")


# =========================================================================
# MAIN
# =========================================================================
def main() -> int:
    print("=" * 60)
    print("  PREFLIGHT CHECK — Research-Paper Runtime Validation")
    print("=" * 60)

    check_syntax()
    check_python39_compat()
    check_await_audit()
    check_order_id_safety()
    check_config_parity()
    check_strategy_active()
    check_no_secrets()
    check_traceback_logging()

    # Summary
    print("\n" + "=" * 60)
    print("  📋 PREFLIGHT SUMMARY")
    print("=" * 60)
    print(f"  ✅ Passed: {len(_passed)}")
    print(f"  ⚠️  Warnings: {len(_warned)}")
    print(f"  ❌ Failed: {len(_failed)}")

    if _failed:
        print("\n  RUNTIME BLOCKED — fix the failures above!")
        return 1
    elif _warned:
        print("\n  PAPER RUNTIME OK with warnings — review above items")
        return 0
    else:
        print("\n  ALL CHECKS PASSED — safe for dry-run paper incubation; live execution remains disabled.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
