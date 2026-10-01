# -*- coding: utf-8 -*-
"""
Staged/rollback-safe deploy script for live bot to Oracle Cloud.

Usage:
    py deploy/deploy.py --legacy-tmux --environment testnet  → compatibility only
    py deploy/deploy.py --legacy-tmux --environment mainnet  → compatibility only
    py deploy/deploy.py --legacy-tmux --dry-run              → compatibility only
    py deploy/deploy.py                                    → blocked (use systemd)

The current release is never deleted during upload or verification.  A
network interruption leaves the old bot and code untouched; only a verified
staged release is activated, and an unhealthy start triggers rollback.
"""

import os
import sys
import json
import argparse
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
DEPLOY_DIR = ROOT / "deploy"
LIVE_DIR = ROOT / "live_trading"
SHADOW_REGISTRY = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"

# Never keep a baked-in host or private-key path here.  A stale fallback can
# silently deploy to a retired instance; operators must provide both values
# explicitly for each deployment session.  The deploy command validates the
# key path before any SSH/SCP write.
SSH_KEY = os.getenv(
    "TRADEBOTU_SSH_KEY",
    "",
).strip()
ORACLE = os.getenv("TRADEBOTU_SSH_TARGET", "").strip()
DEPLOY_ID = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{os.getpid()}"
REMOTE_RELEASE_ROOT = f"~/tradebot_releases/{DEPLOY_ID}"
REMOTE_CURRENT_POINTER = "~/tradebot_current"
REMOTE_ENV_FILE = "$HOME/.env"
REMOTE_SHARED_LOGS = "$HOME/logs"
REMOTE_SHARED_DATA = "$HOME/data"


@dataclass(frozen=True)
class RuntimeTarget:
    """Exact release and execution boundary used for fail-safe rollback."""

    release_root: str
    dry_run: bool
    environment: str


previous_runtime: RuntimeTarget | None = None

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
    if not SSH_KEY or not ORACLE:
        raise RuntimeError(
            "remote deploy target is not configured; set TRADEBOTU_SSH_KEY and "
            "TRADEBOTU_SSH_TARGET explicitly"
        )
    if not Path(SSH_KEY).is_file():
        raise RuntimeError(f"SSH key file not found: {SSH_KEY}")
    full_cmd = [
        "ssh",
        "-i",
        SSH_KEY,
        "-o",
        "StrictHostKeyChecking=yes",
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
    if not SSH_KEY or not ORACLE:
        raise RuntimeError(
            "remote deploy target is not configured; set TRADEBOTU_SSH_KEY and "
            "TRADEBOTU_SSH_TARGET explicitly"
        )
    if not Path(SSH_KEY).is_file():
        raise RuntimeError(f"SSH key file not found: {SSH_KEY}")
    cmd = ["scp", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=yes"]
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


def build_preflight_command(*, dry_run: bool, environment: str | None) -> list[str]:
    """Return the preflight for the requested deployment boundary.

    ``preflight_check.py`` validates the frozen paper/research contract.  A
    real deployment must instead pass the live approval boundary.  Keeping
    the choice explicit prevents a live deploy from accidentally treating a
    paper preflight as sufficient.
    """
    if dry_run:
        return [sys.executable, str(DEPLOY_DIR / "preflight_check.py")]
    if environment not in {"testnet", "mainnet"}:
        raise ValueError("live deployment requires explicit --environment testnet or mainnet")
    return [
        sys.executable,
        str(DEPLOY_DIR / "live_preflight_check.py"),
        "--environment",
        environment,
    ]


def step_preflight(*, dry_run: bool = False, environment: str | None = None) -> bool:
    """Run the preflight matching the deployment boundary."""
    _print_step(1, 9, "Running preflight checks...")
    try:
        command = build_preflight_command(dry_run=dry_run, environment=environment)
    except ValueError as exc:
        print(f"  {RED}❌ {exc}{RESET}")
        return False
    result = subprocess.run(command, cwd=str(ROOT))
    return result.returncode == 0


def step_prepare_release() -> None:
    """Create an isolated remote release directory (non-destructive)."""
    _print_step(2, 10, f"Preparing staged release {DEPLOY_ID}...")
    _ssh(f"mkdir -p {REMOTE_RELEASE_ROOT}")
    print(f"  {GREEN}✅ Isolated staging directory ready{RESET}")


def step_upload_code() -> None:
    """Upload the runtime code and its direct Python package dependencies.

    Historical parquet/report trees are not copied by the generic package
    walk.  The active registry and its immutable evidence are uploaded by
    ``step_upload_strategy`` below, so a clean release contains exactly the
    code/import surface and the declared runtime artifacts.
    """
    _print_step(3, 10, "Uploading code...")

    # Create tar excluding __pycache__, upload, extract
    import tempfile

    tar_path = os.path.join(tempfile.gettempdir(), "live_trading_deploy.tar.gz")

    build_deploy_archive(tar_path)

    # Upload tar
    remote_tar = f"{REMOTE_RELEASE_ROOT}/deploy.tar.gz"
    _scp(tar_path, remote_tar)

    # Extract only inside the isolated release.  No current/legacy directory
    # is removed or overwritten while the old bot is still running.
    _ssh(f"tar -xzf {remote_tar} -C {REMOTE_RELEASE_ROOT} && rm -f {remote_tar}")

    # Count files
    result = _ssh(f"find {REMOTE_RELEASE_ROOT} -type f -name '*.py' | wc -l")
    count = result.stdout.strip()
    print(f"  {GREEN}✅ {count} Python files uploaded (no __pycache__){RESET}")

    # Cleanup local tar
    try:
        os.remove(tar_path)
    except OSError:
        pass


def iter_deploy_files() -> list[Path]:
    """Return the minimal deterministic runtime package.

    Raw research/history JSON previously made the archive roughly 500 MiB.
    Runtime imports only a small set of project modules outside ``live_trading``;
    immutable strategy evidence is uploaded separately after hash validation.
    """
    files: set[Path] = set()
    for package in (ROOT / "live_trading", ROOT / "strategy"):
        files.update(path for path in package.rglob("*.py") if "__pycache__" not in path.parts)
    for suffix in ("*.json", "*.yaml", "*.yml"):
        files.update((ROOT / "config").glob(suffix))
    for relative in (
        "analysis/__init__.py",
        "analysis/pipeline_contracts.py",
        "analysis/strategy_factory/regime_contract.py",
        "analysis/strategy_factory/risk_contract.py",
        "analysis/spot_perp_flow_features.py",
        "data/__init__.py",
        "data/candle_clock.py",
        "data/historical_loader.py",
        "data/historical_snapshot_store.py",
        "data/historical_schema.py",
        "data/stream_archive.py",
        "data/liquidation_collector.py",
        # The shadow host refreshes the short-window OI context through a
        # systemd timer.  Package the updater with the release so the timer
        # never points at an unversioned ad-hoc script.
        "data/update_open_interest.py",
        # These are invoked by the installed shadow systemd units from the
        # release root.  Omitting them leaves a staged code release that
        # imports successfully but cannot pass its preflight/health hooks.
        "deploy/shadow_preflight_check.py",
        "deploy/shadow_healthcheck.py",
        "deploy/telegram_preflight.py",
        "deploy/telegram_alert.py",
        "deploy/server_acceptance_check.py",
        "deploy/verify_remote.py",
        "deploy/requirements-shadow.txt",
        "deploy/systemd/release_shadow.py",
        "deploy/systemd/tradebot-shadow@.service",
        "deploy/systemd/tradebot-shadow-healthcheck.service",
        "deploy/systemd/tradebot-shadow-healthcheck.timer",
        "deploy/systemd/tradebot-shadow-alert@.service",
        "deploy/systemd/tradebot-context-oi.service",
        "deploy/systemd/tradebot-context-oi.timer",
        "deploy/systemd/tradebot-liquidation-collector.service",
        "scripts/compact_runtime_store.py",
    ):
        path = ROOT / relative
        if not path.is_file():
            raise RuntimeError(f"required runtime module missing: {relative}")
        files.add(path)
    return sorted(files)


def build_deploy_archive(destination: str | Path) -> Path:
    """Build the deterministic code archive without contacting the host."""
    import tarfile

    target = Path(destination)
    with tarfile.open(target, "w:gz") as tar:
        for full_path in iter_deploy_files():
            arcname = full_path.relative_to(ROOT).as_posix()
            tar.add(full_path, arcname=arcname)
    return target


def step_link_shared_runtime() -> None:
    """Attach persistent state and host-maintained market data to the release."""
    _print_step(4, 10, "Linking persistent runtime state and market data...")
    data_dirs = (
        "historical",
        "microstructure",
        "microstructure_spot",
        "futures_context",
        "orderbook_context",
        "liquidation_labels",
        "stream_archive",
    )
    commands = [
        f"mkdir -p {REMOTE_SHARED_LOGS} {REMOTE_SHARED_DATA}",
        f"ln -sfn {REMOTE_SHARED_LOGS} {REMOTE_RELEASE_ROOT}/logs",
    ]
    for name in data_dirs:
        commands.append(
            f"if [ -e {REMOTE_SHARED_DATA}/{name} ]; then "
            f"ln -sfn {REMOTE_SHARED_DATA}/{name} {REMOTE_RELEASE_ROOT}/data/{name}; fi"
        )
    _ssh("; ".join(commands), check=True)
    print(f"  {GREEN}✅ Persistent logs and shared market-data links ready{RESET}")


def _project_relative(path: str | Path) -> Path:
    """Resolve a declared artifact and reject paths outside this checkout."""
    candidate = Path(path)
    target = candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()
    if not target.is_relative_to(ROOT.resolve()):
        raise RuntimeError(f"declared artifact escapes project root: {path}")
    if not target.is_file():
        raise RuntimeError(f"declared artifact missing: {path}")
    return target


def _declared_shadow_files() -> list[Path]:
    """Collect the registry and every immutable file it declares."""
    if not SHADOW_REGISTRY.exists():
        raise RuntimeError(f"shadow registry not found: {SHADOW_REGISTRY}")
    try:
        registry = json.loads(SHADOW_REGISTRY.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"shadow registry unreadable: {SHADOW_REGISTRY}") from exc
    candidates = registry.get("candidates") if isinstance(registry, dict) else None
    empty_reset = (
        isinstance(registry, dict)
        and registry.get("registry_status") == "RESEARCH_RESTART_EMPTY"
        and int(registry.get("active_candidate_count", 0) or 0) == 0
        and candidates == []
    )
    if not isinstance(candidates, list) or (not candidates and not empty_reset):
        raise RuntimeError("shadow registry has no candidates")

    # These immutable readiness snapshots are consumed by the current shadow
    # preflight.  Keeping them in the declared bundle set prevents a staged
    # release from passing registry/hash checks while failing runtime-context
    # readiness after activation.
    files: set[Path] = {SHADOW_REGISTRY.resolve()}
    for readiness in (
        ROOT / "analysis" / "reports" / "shadow_paper_runtime_readiness.json",
        ROOT / "analysis" / "reports" / "shadow_paper_four_sleeve_readiness.json",
    ):
        if not readiness.is_file():
            raise RuntimeError(f"shadow readiness artifact missing: {readiness}")
        files.add(readiness.resolve())
    if empty_reset:
        for path in (
            ROOT / "analysis" / "strategy_factory" / "research_direction.json",
            ROOT / "analysis" / "reports" / "regime_contract_audit_20260825_v1.json",
        ):
            if path.is_file():
                files.add(path.resolve())
        return sorted(files)
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        ref = candidate.get("shadow_bundle") or candidate.get("bundle_path")
        evidence = candidate.get("evidence_bundle")
        if isinstance(evidence, dict):
            ref = ref or evidence.get("path")
        if not ref:
            raise RuntimeError(f"shadow bundle missing for {candidate.get('candidate_id')}")
        bundle_path = _project_relative(str(ref))
        files.add(bundle_path)
        snapshot_path = bundle_path.parent / "validation_snapshot.json"
        if not snapshot_path.is_file():
            raise RuntimeError(f"shadow validation snapshot missing: {snapshot_path}")
        files.add(snapshot_path.resolve())
        manifest_path = bundle_path.parent / "artifact_manifest.json"
        if manifest_path.exists():
            files.add(manifest_path.resolve())
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"artifact manifest unreadable: {manifest_path}") from exc
            records = list(manifest.get("immutable_artifacts") or [])
            run = manifest.get("run") if isinstance(manifest, dict) else None
            records.extend((run or {}).get("artifacts") or [] if isinstance(run, dict) else [])
            for record in records:
                if not isinstance(record, dict) or not record.get("path"):
                    continue
                path = ROOT / str(record["path"])
                if not path.exists() and manifest.get("immutable_artifact_dir"):
                    path = ROOT / str(manifest["immutable_artifact_dir"]) / Path(str(record["path"])).name
                files.add(_project_relative(path))
        if isinstance(evidence, dict):
            for declared in evidence.get("files") or []:
                files.add(_project_relative(str(declared)))
    return sorted(files)


def step_upload_strategy() -> None:
    """Upload the current registry and its declared immutable shadow bundles.

    The old ``strategies/active/active.json`` pointer was removed from the
    project.  Treating its absence as a deploy failure made the verifier test
    a deleted architecture and could never produce a valid staged release.
    """
    _print_step(5, 10, "Uploading registry and immutable shadow evidence...")
    # Validate hashes before any remote mutation as well as in the isolated
    # remote verifier.  A locally replaced bundle must never be packaged and
    # discovered only after the old process has been stopped.
    try:
        from live_trading.core.shadow_bundle import validate_shadow_registry

        registry_payload = json.loads(SHADOW_REGISTRY.read_text(encoding="utf-8"))
        reset = (
            isinstance(registry_payload, dict)
            and registry_payload.get("registry_status") == "RESEARCH_RESTART_EMPTY"
            and not registry_payload.get("candidates")
        )
        if not reset:
            validate_shadow_registry(SHADOW_REGISTRY)
        else:
            print(f"  {YELLOW}⚠️ Research reset: no shadow bundle will be activated{RESET}")
    except Exception as exc:
        raise RuntimeError(f"local shadow registry/bundle validation failed: {exc}") from exc
    files = _declared_shadow_files()
    for local in files:
        relative = local.relative_to(ROOT).as_posix()
        remote_target = f"{REMOTE_RELEASE_ROOT}/{relative}"
        remote_dir = remote_target.rsplit("/", 1)[0]
        _ssh(f"mkdir -p {remote_dir}")
        _scp(str(local), remote_target)
    print(f"  {GREEN}✅ Registry + {len(files) - 1} declared evidence files uploaded{RESET}")


def _remote_env_prefix(*, required: bool) -> str:
    """Return a shell fragment that loads the host-managed secret file."""
    if required:
        return (
            f'test -r "{REMOTE_ENV_FILE}" && set -a && . "{REMOTE_ENV_FILE}" '
            "&& set +a && "
        )
    return (
        f'if [ -r "{REMOTE_ENV_FILE}" ]; then set -a; . "{REMOTE_ENV_FILE}"; '
        "set +a; fi; "
    )


def step_verify_remote(*, dry_run: bool, environment: str) -> None:
    """Run isolated imports plus the actual remote execution preflight."""
    _print_step(6, 10, "Running remote verification...")
    verify_script = DEPLOY_DIR / "verify_remote.py"

    if not verify_script.exists():
        raise RuntimeError(f"remote verifier missing: {verify_script}")

    remote_verify = f"{REMOTE_RELEASE_ROOT}/verify_remote.py"
    _scp(str(verify_script), remote_verify)
    result = _ssh(f"cd {REMOTE_RELEASE_ROOT} && python3 verify_remote.py", check=False)
    print(result.stdout)

    if result.returncode != 0:
        print(f"  {RED}❌ Remote verification FAILED!{RESET}")
        if result.stderr:
            print(f"  {result.stderr[:500]}")
        raise RuntimeError("isolated remote verification failed")

    if not dry_run:
        live_preflight = DEPLOY_DIR / "live_preflight_check.py"
        if not live_preflight.is_file():
            raise RuntimeError(f"live preflight missing: {live_preflight}")
        _ssh(f"mkdir -p {REMOTE_RELEASE_ROOT}/deploy", check=True)
        remote_live_preflight = f"{REMOTE_RELEASE_ROOT}/deploy/live_preflight_check.py"
        _scp(str(live_preflight), remote_live_preflight)
        command = (
            _remote_env_prefix(required=True)
            + f"cd {REMOTE_RELEASE_ROOT} && python3 deploy/live_preflight_check.py "
            f"--environment {environment}"
        )
        live_result = _ssh(command, check=False)
        print(live_result.stdout)
        if live_result.returncode != 0:
            if live_result.stderr:
                print(f"  {live_result.stderr[:500]}")
            raise RuntimeError(
                "remote live preflight failed; ensure $HOME/.env exists and contains the approved runtime credentials"
            )

    # Cleanup
    _ssh(f"rm -f {remote_verify}", check=False)
    print(f"  {GREEN}✅ Remote verification passed{RESET}")


def step_stop_old_bot() -> None:
    """Stop the old bot after staged verification, retaining old code."""
    _print_step(8, 10, "Stopping verified old bot for activation...")
    _ssh("tmux kill-session -t bot 2>/dev/null || true; sleep 2", check=True)
    remaining = _ssh("tmux has-session -t bot", check=False)
    if remaining.returncode == 0:
        raise RuntimeError("old bot tmux session is still running after stop")
    print(f"  {GREEN}✅ Old bot stopped; previous code retained for rollback{RESET}")


def _safe_remote_release(path: str) -> str:
    """Validate a release path returned by the remote host before shell use."""
    value = str(path or "").strip()
    if not value or not re.fullmatch(r"/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+", value):
        raise RuntimeError(f"unsafe remote release path: {value!r}")
    return value


def _parse_runtime_target(release_root: str, payload: str) -> RuntimeTarget:
    """Validate persisted execution metadata before it is used by rollback."""
    try:
        data = json.loads(payload)
    except Exception as exc:
        raise RuntimeError("previous runtime metadata is unreadable") from exc
    if not isinstance(data, dict) or not isinstance(data.get("dry_run"), bool):
        raise RuntimeError("previous runtime metadata must contain boolean dry_run")
    environment = str(data.get("environment") or "").strip().lower()
    if environment not in {"paper", "testnet", "mainnet"}:
        raise RuntimeError(f"previous runtime environment is invalid: {environment!r}")
    if data["dry_run"] != (environment == "paper"):
        raise RuntimeError("previous runtime metadata has inconsistent dry_run/environment")
    return RuntimeTarget(
        release_root=_safe_remote_release(release_root),
        dry_run=bool(data["dry_run"]),
        environment=environment,
    )


def step_record_previous_runtime() -> RuntimeTarget | None:
    """Remember the exact release and mode serving before activation."""
    global previous_runtime
    active = _ssh("tmux has-session -t bot", check=False)
    if active.returncode != 0:
        previous_runtime = None
        print(f"  {YELLOW}⚠️ No previous bot session; rollback target is unavailable{RESET}")
        return None
    result = _ssh(
        "if [ -L ~/tradebot_current ] || [ -d ~/tradebot_current ]; "
        "then readlink -f ~/tradebot_current; else printf '%s' \"$HOME\"; fi",
        check=True,
    )
    release_root = _safe_remote_release(result.stdout)
    metadata = _ssh(
        f"if [ -r {release_root}/deploy_runtime.json ]; then "
        f"cat {release_root}/deploy_runtime.json; "
        f"elif [ -r {release_root}/logs/runtime/heartbeat.json ]; then "
        f"cat {release_root}/logs/runtime/heartbeat.json; "
        "elif [ -r $HOME/logs/runtime/heartbeat.json ]; then "
        "cat $HOME/logs/runtime/heartbeat.json; else exit 44; fi",
        check=False,
    )
    if metadata.returncode != 0:
        raise RuntimeError("active bot mode cannot be determined; refusing an unsafe rollback guess")
    previous_runtime = _parse_runtime_target(release_root, metadata.stdout)
    print(
        f"  {GREEN}✅ Rollback target recorded: {previous_runtime.release_root} "
        f"({previous_runtime.environment}, dry_run={previous_runtime.dry_run}){RESET}"
    )
    return previous_runtime


def step_write_release_metadata(*, dry_run: bool, environment: str) -> None:
    """Persist the exact invocation contract used by future rollbacks."""
    import tempfile

    payload = {
        "schema_version": "tradebotu_deploy_runtime_v1",
        "deployment_id": DEPLOY_ID,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "environment": environment,
    }
    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="tradebot_runtime_", encoding="utf-8", delete=False
    )
    try:
        with handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        _scp(handle.name, f"{REMOTE_RELEASE_ROOT}/deploy_runtime.json")
    finally:
        try:
            os.remove(handle.name)
        except OSError:
            pass


def step_mark_current_release() -> None:
    """Publish the verified release pointer only after a healthy start."""
    _ssh(f"ln -sfn {REMOTE_RELEASE_ROOT} {REMOTE_CURRENT_POINTER}", check=True)
    print(f"  {GREEN}✅ Current release pointer updated{RESET}")


def build_start_command(*, release_root: str, dry_run: bool, environment: str) -> str:
    """Build the tmux command with an explicit execution environment."""
    release = _safe_remote_release(release_root) if release_root.startswith("/") else release_root
    if dry_run:
        args = f"--environment {environment}"
    else:
        if environment not in {"testnet", "mainnet"}:
            raise ValueError("live start requires explicit testnet or mainnet environment")
        args = f"--environment {environment} --live"
    env_prefix = _remote_env_prefix(required=not dry_run)
    return (
        "tmux new-session -d -s bot '"
        + env_prefix
        + f"cd {release} && exec python3 live_trading/live_botv2.py {args}'"
    )


def step_start_bot(
    *, dry_run: bool = False, environment: str = "paper", release_root: str = REMOTE_RELEASE_ROOT
) -> None:
    """Start bot in tmux session."""
    _print_step(9, 10, "Starting bot in tmux...")
    _ssh(build_start_command(release_root=release_root, dry_run=dry_run, environment=environment))
    if dry_run:
        print(f"  {GREEN}✅ tmux session 'bot' started (DRY-RUN){RESET}")
    else:
        print(f"  {GREEN}✅ tmux session 'bot' started ({environment.upper()}){RESET}")


def step_rollback_bot(
    *, target: RuntimeTarget | None = None
) -> None:
    """Restart the exact release that was serving before activation.

    Rollback is fail-closed: a failed tmux start or missing session raises and
    is reported as an unresolved deployment incident instead of claiming
    success.
    """
    _print_step(10, 10, "Rolling back to previous release...")
    selected = target or previous_runtime
    if selected is None:
        raise RuntimeError("rollback target was not recorded; refusing to guess a release or mode")
    command = "tmux kill-session -t bot 2>/dev/null || true; " + build_start_command(
        release_root=selected.release_root,
        dry_run=selected.dry_run,
        environment=selected.environment,
    )
    _ssh(command, check=True)
    health = _ssh("tmux has-session -t bot", check=False)
    if health.returncode != 0:
        raise RuntimeError(f"rollback tmux session did not start for {selected.release_root}")
    print(
        f"  {YELLOW}⚠️ Previous release restarted: {selected.release_root} "
        f"({selected.environment}, dry_run={selected.dry_run}); staged release retained{RESET}"
    )


def step_health_check() -> bool:
    """Wait and check bot startup logs for errors."""
    _print_step(10, 10, "Health check (15s)...")
    time.sleep(15)

    result = _ssh(
        "tmux capture-pane -pt bot 2>/dev/null || echo 'TMUX_SESSION_DEAD'",
        check=False,
    )
    output = result.stdout.strip()

    if not output or "TMUX_SESSION_DEAD" in output:
        print(f"  {RED}❌ Bot crashed! tmux session dead.{RESET}")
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

    print(f"\n  {RED}❌ Bot process exists but main loop was not confirmed{RESET}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="TradeBOTU staged remote deployment")
    parser.add_argument("--dry-run", action="store_true", help="Deploy paper/dry-run process")
    parser.add_argument(
        "--legacy-tmux",
        action="store_true",
        help="Explicitly use the retired tmux bot flow (unsafe/compatibility only)",
    )
    parser.add_argument("--skip-preflight", action="store_true", help="Skip local preflight (unsafe)")
    parser.add_argument(
        "--environment",
        choices=("testnet", "mainnet"),
        default=None,
        help="Explicit live execution environment; required unless --dry-run is used",
    )
    args = parser.parse_args()
    if not args.legacy_tmux:
        print(
            f"{YELLOW}DEPLOY BLOCKED — deploy.py contains the retired tmux flow. "
            "Use the current systemd shadow release procedure; pass --legacy-tmux "
            f"only for an explicit compatibility rollback.{RESET}"
        )
        return 3
    skip_preflight = args.skip_preflight
    dry_run = args.dry_run
    environment = "paper" if dry_run else args.environment

    print(f"\n{'=' * 60}")
    print(f"  🚀 LIVE BOT DEPLOY — Oracle Cloud")
    print(f"{'=' * 60}")

    if not dry_run and environment is None:
        print(f"\n{RED}🔴 DEPLOY BLOCKED — live deploy requires explicit --environment testnet|mainnet{RESET}")
        return 2

    # Step 1: Preflight
    if not skip_preflight:
        if not step_preflight(dry_run=dry_run, environment=environment):
            print(f"\n{RED}🔴 DEPLOY BLOCKED — fix preflight issues first!{RESET}")
            return 1
    else:
        print(f"\n{YELLOW}⚠️ Preflight skipped (--skip-preflight){RESET}")

    # Step 2-9: Deploy
    activated = False
    healthy = False
    rollback_attempted = False
    rollback_target: RuntimeTarget | None = None
    try:
        # Upload and verify while the old process remains untouched.
        step_prepare_release()
        step_upload_code()
        step_link_shared_runtime()
        step_upload_strategy()
        step_verify_remote(dry_run=dry_run, environment=environment or "paper")
        rollback_target = step_record_previous_runtime()
        step_write_release_metadata(dry_run=dry_run, environment=environment or "paper")
        # Activation is the first point at which the running process changes.
        # Set the flag before the stop command: a network failure after the
        # remote kill must still enter the rollback path.
        activated = True
        step_stop_old_bot()
        step_start_bot(dry_run=dry_run, environment=environment or "paper")
        healthy = step_health_check()
        if healthy:
            step_mark_current_release()
        else:
            if rollback_target is not None:
                rollback_attempted = True
                step_rollback_bot(target=rollback_target)
    except (subprocess.CalledProcessError, RuntimeError, ValueError) as e:
        print(f"\n{RED}❌ Deploy command failed: {e}{RESET}")
        stderr = getattr(e, "stderr", None)
        if stderr:
            print(f"  {stderr[:500]}")
        if activated and not rollback_attempted and rollback_target is not None:
            rollback_attempted = True
            try:
                step_rollback_bot(target=rollback_target)
            except Exception as rollback_exc:
                print(f"  {RED}❌ Rollback also failed: {rollback_exc}{RESET}")
        elif activated and rollback_attempted:
            print(f"  {RED}❌ Rollback attempt failed; manual remote reconciliation is required{RESET}")
        elif activated and rollback_target is None:
            print(f"  {RED}❌ No previous runtime existed; no rollback was possible{RESET}")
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
