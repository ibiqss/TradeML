#!/usr/bin/env python3
"""LEGACY atomic release helper for the retired four-sleeve shadow runtime.

The historical ``deploy.py`` command is intentionally retained only for
legacy tmux rollback.  This helper is the current production path: stage a
complete source tree, validate the immutable registry/bundles in that staged
tree, switch ``current`` atomically, and roll back if systemd cannot become
healthy.  It is not the deployment path for the exact-three reference shadow
and never enables live orders.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_RELEASE_ROOT = Path("/opt/tradebot/releases")
DEFAULT_CURRENT = Path("/opt/tradebot/current")
DEFAULT_VENV = Path("/opt/tradebot/venv/bin/python")
UNITS = (
    "tradebot-shadow@1h.service",
    "tradebot-shadow@5m.service",
    "tradebot-liquidation-collector.service",
    "tradebot-shadow-healthcheck.timer",
    "tradebot-context-oi.timer",
)
UNIT_FILES = (
    "tradebot-shadow@.service",
    "tradebot-liquidation-collector.service",
    "tradebot-shadow-healthcheck.service",
    "tradebot-shadow-healthcheck.timer",
    "tradebot-context-oi.service",
    "tradebot-context-oi.timer",
    "tradebot-shadow-alert@.service",
)


def _run(command: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(command))
    return subprocess.run(command, cwd=cwd, text=True, check=check)


def _copy_tree(source: Path, target: Path) -> None:
    ignored = shutil.ignore_patterns(
        ".git",
        ".env",
        ".pytest_cache",
        "__pycache__",
        "*.pyc",
        "logs",
        "runtime.sqlite3",
        "stream_archive",
        "runtime_tail",
    )
    shutil.copytree(source, target, ignore=ignored, symlinks=True)


def _attach_persistent_runtime(target: Path, *, host_root: Path) -> None:
    """Keep runtime state and liquidation history outside versioned releases."""

    shared_logs = host_root / "logs"
    shared_data = host_root / "data"
    shared_run = host_root / "run"
    shared_logs.mkdir(parents=True, exist_ok=True)
    (shared_data / "stream_archive").mkdir(parents=True, exist_ok=True)
    (shared_data / "futures_context" / "runtime_tail").mkdir(parents=True, exist_ok=True)
    shared_run.mkdir(parents=True, exist_ok=True)
    for writable in (
        shared_logs,
        shared_data,
        shared_data / "stream_archive",
        shared_data / "futures_context",
        shared_data / "futures_context" / "runtime_tail",
        shared_run,
    ):
        shutil.chown(writable, user="tradebot", group="tradebot")
        writable.chmod(0o750)

    links = {
        target / "logs": shared_logs,
        target / "data" / "stream_archive": shared_data / "stream_archive",
        target / "data" / "futures_context" / "runtime_tail": shared_data / "futures_context" / "runtime_tail",
    }
    for link, destination in links.items():
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.exists():
            shutil.rmtree(link)
        link.symlink_to(destination, target_is_directory=True)


def _atomic_switch(current: Path, release: Path) -> Path | None:
    previous: Path | None = None
    if current.is_symlink():
        previous = current.resolve()
    elif current.exists():
        raise RuntimeError(f"refusing to replace non-symlink current path: {current}")
    temporary = current.with_name(f".{current.name}.next-{os.getpid()}")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(release, target_is_directory=True)
    temporary.replace(current)
    return previous


def _install_units(source: Path, *, dry_run: bool) -> None:
    systemd_dir = source / "deploy" / "systemd"
    if not systemd_dir.exists():
        raise RuntimeError(f"systemd unit directory missing: {systemd_dir}")
    if dry_run:
        return
    target = Path("/etc/systemd/system")
    for unit in UNIT_FILES:
        src = systemd_dir / unit
        if src.exists():
            destination = target / unit
            shutil.copy2(src, destination)
            destination.chmod(0o644)
    _run(["systemctl", "daemon-reload"])


def _validate_release(release: Path, python_bin: Path) -> None:
    preflight = release / "deploy" / "shadow_preflight_check.py"
    if not preflight.exists():
        raise RuntimeError("staged shadow preflight is missing")
    _run([str(python_bin), str(preflight)], cwd=release)


def _validate_install_only(release: Path, python_bin: Path) -> None:
    """Validate a staged code release without requiring runnable candidates.

    This boundary is deliberately narrower than the runtime preflight.  It is
    used while candidate bundles are still being assembled: imports and the
    live freeze must be sound, but no legacy/empty registry may be started just
    to make installation succeed.
    """

    if (release / ".env").exists():
        raise RuntimeError("release archive must not contain .env")
    freeze = release / "config" / "pipeline_freeze.json"
    if not freeze.exists():
        raise RuntimeError("pipeline freeze contract is missing")
    import json

    payload = json.loads(freeze.read_text(encoding="utf-8"))
    if payload.get("allow_live_orders") is not False:
        raise RuntimeError("install-only release requires allow_live_orders=false")
    required = (
        release / "live_trading" / "live_botv2.py",
        release / "live_trading" / "core" / "shadow_bundle.py",
        release / "analysis" / "pipeline_contracts.py",
    )
    missing = [str(path.relative_to(release)) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("install-only runtime files missing: " + ", ".join(missing))
    _run(
        [
            str(python_bin),
            "-c",
            (
                "import analysis.pipeline_contracts; "
                "import live_trading.core.shadow_bundle"
            ),
        ],
        cwd=release,
    )


def _restart_and_check(current: Path, python_bin: Path, *, dry_run: bool) -> None:
    if dry_run:
        return
    for unit in UNITS:
        _run(["systemctl", "enable", "--now", unit])
    _run(
        [
            "systemctl",
            "restart",
            "tradebot-shadow@1h.service",
            "tradebot-shadow@5m.service",
            "tradebot-liquidation-collector.service",
        ]
    )
    health = current / "deploy" / "shadow_healthcheck.py"
    _run(
        [
            str(python_bin),
            str(health),
            "--root",
            str(current),
            "--max-age-seconds",
            "300",
            "--max-runtime-db-mb",
            "512",
        ]
    )


def release(
    *,
    source: Path,
    release_root: Path,
    current: Path,
    python_bin: Path,
    release_id: str,
    dry_run: bool,
    install_only: bool = False,
) -> Path:
    source = source.resolve()
    release_root.mkdir(parents=True, exist_ok=True)
    target = release_root / release_id
    if target.exists():
        raise RuntimeError(f"release already exists: {target}")
    previous = current.resolve() if current.is_symlink() else None
    try:
        _copy_tree(source, target)
        # Never let a release switch erase shadow ledgers, stream archives, or
        # the runtime OI tail.  These directories are the durable source of
        # truth and live under /opt/tradebot, not under a versioned release.
        if not dry_run:
            _attach_persistent_runtime(target, host_root=current.parent)
        if install_only:
            _validate_install_only(target, python_bin)
        else:
            _validate_release(target, python_bin)
        _install_units(target, dry_run=dry_run)
        if dry_run:
            print(f"DRY_RUN_OK {target}")
            shutil.rmtree(target, ignore_errors=True)
            return target
        _atomic_switch(current, target)
        if install_only:
            # Installation is not activation.  Keep every execution-capable
            # unit disabled until an explicit runnable registry passes the
            # full shadow preflight in a later operation.
            for unit in UNITS:
                _run(["systemctl", "disable", "--now", unit], check=True)
            print(f"INSTALL_ONLY_OK {target}")
        else:
            _restart_and_check(current, python_bin, dry_run=dry_run)
            print(f"RELEASE_OK {target}")
        return target
    except Exception:
        if current.is_symlink() and current.resolve() == target:
            current.unlink()
            if previous is not None:
                current.symlink_to(previous, target_is_directory=True)
            if not dry_run and not install_only:
                _run(
                    [
                        "systemctl",
                        "restart",
                        "tradebot-shadow@1h.service",
                        "tradebot-shadow@5m.service",
                        "tradebot-liquidation-collector.service",
                    ],
                    check=False,
                )
        shutil.rmtree(target, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--release-root", type=Path, default=DEFAULT_RELEASE_ROOT)
    parser.add_argument("--current", type=Path, default=DEFAULT_CURRENT)
    parser.add_argument("--python", dest="python_bin", type=Path, default=DEFAULT_VENV)
    parser.add_argument(
        "--release-id",
        default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--install-only",
        action="store_true",
        help="stage and select the release but keep all shadow services disabled",
    )
    args = parser.parse_args()
    try:
        release(
            source=args.source,
            release_root=args.release_root,
            current=args.current,
            python_bin=args.python_bin,
            release_id=args.release_id,
            dry_run=args.dry_run,
            install_only=args.install_only,
        )
    except Exception as exc:
        print(f"RELEASE_BLOCKED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
