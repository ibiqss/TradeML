# -*- coding: utf-8 -*-
"""
Bot process manager — SSH-based Oracle Cloud bot control.
Uses tmux sessions on remote server for start/stop/log.
"""

import subprocess
from dataclasses import dataclass

# =============================================================================
# Oracle Cloud SSH Config
# =============================================================================
ORACLE_IP = "193.122.51.92"
ORACLE_USER = "opc"
SSH_KEY = r"C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key"
REMOTE_BOT_DIR = "~/live_trading"
TMUX_SESSION = "bot"

_SSH_BASE = [
    "ssh",
    "-i",
    SSH_KEY,
    "-o",
    "StrictHostKeyChecking=no",
    "-o",
    "ConnectTimeout=10",
    f"{ORACLE_USER}@{ORACLE_IP}",
]


@dataclass(frozen=True)
class SSHResult:
    """Immutable result of an SSH command."""

    success: bool
    output: str
    error: str = ""


def _run_ssh(command: str, timeout: int = 15) -> SSHResult:
    """Execute a single command via SSH and return the result."""
    try:
        result = subprocess.run(
            [*_SSH_BASE, command],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode == 0:
            return SSHResult(success=True, output=result.stdout.strip())
        return SSHResult(
            success=False,
            output=result.stdout.strip(),
            error=result.stderr.strip(),
        )
    except subprocess.TimeoutExpired:
        return SSHResult(
            success=False, output="", error="SSH bağlantı zaman aşımı (timeout)"
        )
    except FileNotFoundError:
        return SSHResult(success=False, output="", error="SSH client bulunamadı")
    except Exception as e:
        return SSHResult(success=False, output="", error=str(e))


def check_bot_status() -> SSHResult:
    """Check if tmux 'bot' session is running on Oracle."""
    return _run_ssh(
        f"tmux has-session -t {TMUX_SESSION} 2>/dev/null && echo 'RUNNING' || echo 'STOPPED'"
    )


def start_bot(
    live_mode: bool = False,
    risk: float | None = None,
    leverage: int | None = None,
) -> SSHResult:
    """Start bot in tmux session on Oracle with given parameters."""
    # Kill existing session if any
    _run_ssh(f"tmux kill-session -t {TMUX_SESSION} 2>/dev/null")

    flags = " --live" if live_mode else ""
    if risk is not None:
        flags += f" --risk {risk}"
    if leverage is not None:
        flags += f" --leverage {leverage}"

    cmd = (
        f"tmux new-session -d -s {TMUX_SESSION} "
        f"'cd {REMOTE_BOT_DIR} && python3 live_botv2.py{flags}'"
    )
    result = _run_ssh(cmd)

    if not result.success:
        return result

    # Wait a moment and check if bot actually started
    import time

    time.sleep(3)
    log = get_bot_log(lines=15)
    return SSHResult(success=True, output=log.output or "Bot başlatıldı")


def stop_bot() -> SSHResult:
    """Stop bot tmux session on Oracle."""
    return _run_ssh(f"tmux kill-session -t {TMUX_SESSION}")


def get_bot_log(lines: int = 40) -> SSHResult:
    """Capture last N lines from tmux bot pane."""
    return _run_ssh(
        f"tmux capture-pane -pt {TMUX_SESSION} -S -{lines} 2>/dev/null | tail -{lines}",
        timeout=10,
    )


def deploy_bot_file() -> SSHResult:
    """Upload the local live_botv2.py to Oracle via SCP."""
    from dashboard.config import BASE_DIR

    local_file = str(BASE_DIR / "live_trading" / "live_botv2.py")
    remote_path = f"{ORACLE_USER}@{ORACLE_IP}:{REMOTE_BOT_DIR}/"

    try:
        result = subprocess.run(
            [
                "scp",
                "-i",
                SSH_KEY,
                "-o",
                "StrictHostKeyChecking=no",
                local_file,
                remote_path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode == 0:
            return SSHResult(success=True, output="live_botv2.py başarıyla yüklendi")
        return SSHResult(success=False, output="", error=result.stderr.strip())
    except Exception as e:
        return SSHResult(success=False, output="", error=str(e))


def sync_trade_history(local_path: str) -> SSHResult:
    """Download trade_history.json from Oracle to local path."""
    remote_candidates = [
        f"{ORACLE_USER}@{ORACLE_IP}:{REMOTE_BOT_DIR}/logs/runtime/trade_history.json",
        f"{ORACLE_USER}@{ORACLE_IP}:{REMOTE_BOT_DIR}/trade_history.json",
    ]

    last_error = "SCP failed"
    for remote_path in remote_candidates:
        cmd = [
            "scp",
            "-i",
            SSH_KEY,
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ConnectTimeout=10",
            remote_path,
            str(local_path),
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
                encoding="utf-8",
                errors="replace",
            )
            if result.returncode == 0:
                return SSHResult(success=True, output="Trade history synced")
            last_error = result.stderr.strip() or result.stdout.strip() or last_error
        except Exception as e:
            last_error = str(e)

    return SSHResult(success=False, output="", error=last_error)
