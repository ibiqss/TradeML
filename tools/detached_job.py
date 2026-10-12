"""Run a long pipeline command detached from the launching session (survives a closed terminal/agent session).

usage:
  python tools/detached_job.py start <name> [--env KEY=VALUE ...] -- <command ...>
  python tools/detached_job.py status [<job_dir_or_name>]
  python tools/detached_job.py list

Each job gets ``.runtime/jobs/<name>-<UTC stamp>/`` with ``job.json`` (command, cwd, env overrides,
pids), ``stdout.log``/``stderr.log`` and, when the command ends, ``exit.json`` (return code, finish time).
While the command runs, the runner holds a per-process "system required" power request so Windows
does not sleep mid-run; it is released automatically when the runner exits (no persistent setting).

This only keeps the process alive. Registered control runs still claim each case before computing,
and a slot that was claimed without an outcome is never re-executed.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / ".runtime" / "jobs"
_DETACHED = 0x00000008 | 0x00000200 | 0x01000000  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB
_ES_CONTINUOUS, _ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _alive(pid):
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def start(name, command, env_overrides):
    if not name.replace("_", "").replace("-", "").isalnum():
        raise SystemExit("job name must be alphanumeric (with - or _)")
    if not command:
        raise SystemExit("a command is required after --")
    executable = ROOT / command[0]
    if not Path(command[0]).is_absolute() and executable.exists():
        command = [str(executable.resolve()), *command[1:]]  # CreateProcess does not resolve against the child cwd
    directory = JOBS / f"{name}-{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "job.json", dict(name=name, command=command, cwd=str(ROOT), env=env_overrides, created_at=_now()))
    flags = _DETACHED if os.name == "nt" else 0
    runner = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_run", str(directory)], cwd=ROOT,
                              creationflags=flags, close_fds=True, start_new_session=os.name != "nt",
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(json.dumps(dict(job=str(directory), runner_pid=runner.pid), ensure_ascii=False))


def _run(directory):
    directory = Path(directory)
    job = json.loads((directory / "job.json").read_text(encoding="utf-8"))
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    env = dict(os.environ, **job["env"])
    try:
        with open(directory / "stdout.log", "ab") as out, open(directory / "stderr.log", "ab") as err:
            process = subprocess.Popen(job["command"], cwd=job["cwd"], env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
            _write(directory / "job.json", dict(job, runner_pid=os.getpid(), pid=process.pid, started_at=_now()))
            code = process.wait()
    except Exception as exc:  # the command could not be started: record it instead of vanishing
        _write(directory / "exit.json", dict(returncode=None, error=f"{type(exc).__name__}: {exc}", finished_at=_now()))
        raise
    _write(directory / "exit.json", dict(returncode=code, finished_at=_now()))


def _resolve(target):
    if target is None:
        jobs = sorted(JOBS.glob("*/job.json"), key=lambda p: p.stat().st_mtime)
        if not jobs:
            raise SystemExit("no jobs")
        return jobs[-1].parent
    path = Path(target)
    if path.is_dir():
        return path
    matches = sorted(JOBS.glob(f"{target}-*"))
    if not matches:
        raise SystemExit(f"no job named {target}")
    return matches[-1]


def status(target):
    directory = _resolve(target)
    job = json.loads((directory / "job.json").read_text(encoding="utf-8"))
    finished = directory / "exit.json"
    state = "FINISHED" if finished.exists() else "RUNNING" if job.get("pid") and _alive(job["pid"]) else \
        "STARTING" if job.get("pid") is None and job.get("runner_pid") is None else "DIED_WITHOUT_EXIT_RECORD"
    tail = []
    for log in ("stdout.log", "stderr.log"):
        path = directory / log
        if path.exists():
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail += [f"{log}: {line}" for line in lines[-5:]]
    print(json.dumps(dict(job=str(directory), state=state, exit=json.loads(finished.read_text(encoding="utf-8")) if finished.exists() else None,
                          pid=job.get("pid"), started_at=job.get("started_at"), command=job["command"], tail=tail), indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    starting = sub.add_parser("start")
    starting.add_argument("name")
    starting.add_argument("--env", action="append", default=[], help="KEY=VALUE override for the command's environment")
    sub.add_parser("_run").add_argument("directory")
    sub.add_parser("status").add_argument("target", nargs="?")
    sub.add_parser("list")
    argv = sys.argv[1:]
    command = []
    if "--" in argv:  # everything after the first -- is the command, verbatim
        split = argv.index("--")
        argv, command = argv[:split], argv[split + 1:]
    args = parser.parse_args(argv)
    if args.action == "start":
        env = dict(item.split("=", 1) for item in args.env)
        start(args.name, command, env)
    elif args.action == "_run":
        _run(args.directory)
    elif args.action == "status":
        status(args.target)
    else:
        for path in sorted(JOBS.glob("*/job.json")):
            state = "FINISHED" if (path.parent / "exit.json").exists() else "RUNNING_OR_DIED"
            print(path.parent.name, state)


if __name__ == "__main__":
    main()
