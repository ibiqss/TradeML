# -*- coding: utf-8 -*-
"""
Atomic deploy script for live bot to Oracle Cloud.

Usage:
    py deploy/deploy.py              → preflight + deploy + start (LIVE)
    py deploy/deploy.py --dry-run    → preflight + deploy + start (DRY-RUN check)
    py deploy/deploy.py --skip-preflight → skip preflight_check.py

Steps:
    1. Run preflight_check.py → stop if fails
    2. Kill existing bot on Oracle
    3. Delete old live_trading/ on Oracle (rm -rf)
    4. Upload fresh live_trading/ (excluding __pycache__)
    5. Upload strategy_active.json
    6. Clean __pycache__ on Oracle
    7. Upload & run verify_remote.py on Oracle → stop if fails
    8. Start bot in tmux
    9. Wait 15s, read logs, check for errors
"""

import os
import sys
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEPLOY_DIR = ROOT / "deploy"
LIVE_DIR = ROOT / "live_trading"
STRATEGY_PTR = ROOT / "strategies" / "active" / "active.json"

SSH_KEY = r"C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key"
ORACLE = "opc@193.122.51.92"

# ANSI colors
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RESET = "\033[0m"


def _print_step(n: int, total: int, msg: str) -> None:
    print(f"\n{CYAN}[{n}/{total}]{RESET} {msg}")


def _ssh(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run SSH command on Oracle."""
    full_cmd = [
        "ssh",
        "-i",
        SSH_KEY,
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=10",
        ORACLE,
        cmd,
    ]
    return subprocess.run(
        full_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _scp(local: str, remote: str) -> subprocess.CompletedProcess:
    """SCP file/dir to Oracle."""
    cmd = ["scp", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no"]
    if os.path.isdir(local):
        cmd.append("-r")
    cmd.extend([local, f"{ORACLE}:{remote}"])
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


def step_preflight() -> bool:
    """Run preflight checks."""
    _print_step(1, 9, "Running preflight checks...")
    result = subprocess.run(
        [sys.executable, str(DEPLOY_DIR / "preflight_check.py")],
        cwd=str(ROOT),
    )
    return result.returncode == 0


def step_kill_bot() -> None:
    """Kill existing bot process."""
    _print_step(2, 9, "Stopping existing bot...")
    _ssh(
        "tmux kill-session -t bot 2>/dev/null; pkill -f live_botv2 2>/dev/null; sleep 2",
        check=False,
    )
    print(f"  {GREEN}✅ Bot stopped{RESET}")


def step_delete_old() -> None:
    """Delete old live_trading/ on Oracle."""
    _print_step(3, 9, "Deleting old code on Oracle...")
    _ssh("rm -rf ~/live_trading ~/ml ~/strategy ~/strategies")
    print(f"  {GREEN}✅ Old files deleted{RESET}")


def step_upload_code() -> None:
    """Upload fresh live_trading/ excluding __pycache__."""
    _print_step(4, 9, "Uploading code...")

    # Create tar excluding __pycache__, upload, extract
    import tempfile

    tar_path = os.path.join(tempfile.gettempdir(), "live_trading_deploy.tar.gz")

    # Dirs to deploy: runtime code + project config
    DEPLOY_DIRS = {
        "live_trading": ROOT / "live_trading",
        "ml": ROOT / "ml",
        "strategy": ROOT / "strategy",
        "config": ROOT / "config",
    }

    import tarfile

    with tarfile.open(tar_path, "w:gz") as tar:
        for dir_label, dir_path in DEPLOY_DIRS.items():
            for root_dir, dirs, files in os.walk(str(dir_path)):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for f in files:
                    if f.endswith(".pyc"):
                        continue
                    full_path = os.path.join(root_dir, f)
                    arcname = os.path.relpath(full_path, str(ROOT))
                    tar.add(full_path, arcname=arcname)

    # Upload tar
    _scp(tar_path, "~/live_trading_deploy.tar.gz")

    # Extract on Oracle
    _ssh("cd ~ && tar -xzf live_trading_deploy.tar.gz && rm live_trading_deploy.tar.gz")

    # Count files
    result = _ssh("find ~/live_trading ~/ml ~/strategy ~/config -name '*.py' | wc -l")
    count = result.stdout.strip()
    print(f"  {GREEN}✅ {count} Python files uploaded (no __pycache__){RESET}")

    # Cleanup local tar
    try:
        os.remove(tar_path)
    except OSError:
        pass


def step_upload_strategy() -> None:
    """Upload strategy pointer + approved strategy file."""
    _print_step(5, 9, "Uploading strategy pointer...")

    if not STRATEGY_PTR.exists():
        print(f"  {RED}❌ strategy pointer not found: {STRATEGY_PTR}{RESET}")
        sys.exit(1)

    with open(STRATEGY_PTR, "r", encoding="utf-8") as f:
        ptr = json.load(f)
    rel = str(ptr.get("active_strategy", "")).strip()
    if not rel:
        print(f"  {RED}❌ active_strategy missing in pointer{RESET}")
        sys.exit(1)

    target = ROOT / rel
    if not target.exists():
        print(f"  {RED}❌ active strategy target missing: {target}{RESET}")
        sys.exit(1)

    _ssh("mkdir -p ~/strategies/active ~/strategies/approved")
    _scp(str(STRATEGY_PTR), "~/strategies/active/active.json")

    remote_target = "~/" + rel.replace("\\", "/")
    remote_dir = remote_target.rsplit("/", 1)[0]
    _ssh(f"mkdir -p {remote_dir}")
    _scp(str(target), remote_target)

    print(f"  {GREEN}✅ Strategy pointer + target uploaded{RESET}")


def step_verify_remote() -> None:
    """Upload and run verify_remote.py on Oracle."""
    _print_step(6, 9, "Running remote verification...")
    verify_script = DEPLOY_DIR / "verify_remote.py"

    if not verify_script.exists():
        print(f"  {YELLOW}⚠️ verify_remote.py not found, skipping{RESET}")
        return

    _scp(str(verify_script), "~/verify_remote.py")
    result = _ssh("cd ~ && python3 verify_remote.py", check=False)
    print(result.stdout)

    if result.returncode != 0:
        print(f"  {RED}❌ Remote verification FAILED!{RESET}")
        if result.stderr:
            print(f"  {result.stderr[:500]}")
        sys.exit(1)

    # Cleanup
    _ssh("rm -f ~/verify_remote.py", check=False)
    print(f"  {GREEN}✅ Remote verification passed{RESET}")


def step_clean_port() -> None:
    """Free metrics port 8787 if occupied."""
    _print_step(7, 9, "Cleaning port 8787...")
    _ssh("sudo fuser -k 8787/tcp 2>/dev/null", check=False)
    print(f"  {GREEN}✅ Port cleared{RESET}")


def step_start_bot(dry_run: bool = False) -> None:
    """Start bot in tmux session."""
    _print_step(8, 9, "Starting bot in tmux...")
    if dry_run:
        _ssh("tmux new-session -d -s bot 'cd ~ && python3 live_trading/live_botv2.py'")
        print(f"  {GREEN}✅ tmux session 'bot' started (DRY-RUN){RESET}")
    else:
        _ssh(
            "tmux new-session -d -s bot "
            "'cd ~ && python3 live_trading/live_botv2.py --live'"
        )
        print(f"  {GREEN}✅ tmux session 'bot' started (LIVE){RESET}")


def step_health_check() -> bool:
    """Wait and check bot startup logs for errors."""
    _print_step(9, 9, "Health check (15s)...")
    time.sleep(15)

    result = _ssh(
        "tmux capture-pane -pt bot 2>/dev/null || echo 'TMUX_SESSION_DEAD'",
        check=False,
    )
    output = result.stdout.strip()

    if not output or "TMUX_SESSION_DEAD" in output:
        print(f"  {RED}❌ Bot crashed! tmux session dead.{RESET}")
        # Try to get crash log
        crash = _ssh(
            "cd ~ && python3 live_trading/live_botv2.py --live 2>&1 | head -30",
            check=False,
        )
        print(f"\n  Crash output:\n{crash.stdout}")
        return False

    # Print the log
    print(f"\n  📋 Bot Startup Log:")
    for line in output.splitlines()[-20:]:
        if "ERROR" in line or "CRITICAL" in line:
            print(f"  {RED}{line}{RESET}")
        elif "WARNING" in line:
            print(f"  {YELLOW}{line}{RESET}")
        else:
            print(f"  {line}")

    # Check for fatal errors
    has_fatal = any(
        x in output
        for x in [
            "Fatal error",
            "Traceback",
            "SyntaxError",
            "ImportError",
            "ModuleNotFoundError",
        ]
    )
    has_loop = "Entering main loop" in output
    has_telegram = "Telegram: LIVE BOT V5 STARTED" in output

    if has_fatal:
        print(f"\n  {RED}❌ FATAL ERROR detected in startup logs!{RESET}")
        return False

    if has_loop and has_telegram:
        print(f"\n  {GREEN}✅ Bot healthy — main loop entered, Telegram sent{RESET}")
        return True

    if has_loop:
        print(f"\n  {GREEN}✅ Bot healthy — main loop entered{RESET}")
        return True

    print(f"\n  {YELLOW}⚠️ Bot started but main loop not confirmed yet{RESET}")
    return True


def main() -> int:
    skip_preflight = "--skip-preflight" in sys.argv
    dry_run = "--dry-run" in sys.argv

    print(f"\n{'=' * 60}")
    print(f"  🚀 LIVE BOT DEPLOY — Oracle Cloud")
    print(f"{'=' * 60}")

    # Step 1: Preflight
    if not skip_preflight:
        if not step_preflight():
            print(f"\n{RED}🔴 DEPLOY BLOCKED — fix preflight issues first!{RESET}")
            return 1
    else:
        print(f"\n{YELLOW}⚠️ Preflight skipped (--skip-preflight){RESET}")

    # Step 2-9: Deploy
    try:
        step_kill_bot()
        step_delete_old()
        step_upload_code()
        step_upload_strategy()
        step_verify_remote()
        step_clean_port()
        step_start_bot(dry_run=dry_run)
        healthy = step_health_check()
    except subprocess.CalledProcessError as e:
        print(f"\n{RED}❌ Deploy command failed: {e}{RESET}")
        if e.stderr:
            print(f"  {e.stderr[:500]}")
        return 1

    if healthy:
        print(f"\n{'=' * 60}")
        print(f"  {GREEN}🟢 DEPLOY SUCCESSFUL — bot is live!{RESET}")
        print(f"{'=' * 60}")
        print(f'\n  Monitor: ssh -i "{SSH_KEY}" {ORACLE} -t "tmux attach -t bot"')
        return 0
    else:
        print(f"\n{'=' * 60}")
        print(f"  {RED}🔴 DEPLOY FAILED — bot not healthy{RESET}")
        print(f"{'=' * 60}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
