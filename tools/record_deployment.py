"""Deployment record (2026-10-23 architecture decision): after an installer runs, compare the sha256 of every installed server file with
the local file it came from and append one line to deploy/deployments.jsonl (UTC time, git commit, dirty flag, files, match).
Exit 1 when any server file differs from the local source. Uses the Windows ssh.exe and the shadow-host key (reads only).
Usage: python tools/record_deployment.py NAME LOCAL=REMOTE [LOCAL=REMOTE ...]
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY = r"C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907"
TARGET = "ubuntu@129.159.25.138"


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def remote_sha(paths):
    cmd = ["ssh.exe", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-i", KEY, "-p", "48222", TARGET, "sudo -n sha256sum " + " ".join(paths)]
    for attempt in range(3):  # the host often refuses the connection opened right after an installer's session
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            break
        time.sleep(10)
    if r.returncode != 0:  # no record from a failed check
        raise SystemExit(f"ssh sha256sum failed ({r.returncode}): {r.stderr.strip()[:300]}")
    return {line.split()[1]: line.split()[0] for line in r.stdout.splitlines() if len(line.split()) == 2}


def main():
    name, pairs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    local = {r: hashlib.sha256((ROOT / l).read_bytes()).hexdigest() for l, r in pairs}
    remote = remote_sha([r for _, r in pairs])
    files = {r: dict(local=l, sha256=local[r], server=remote.get(r), match=remote.get(r) == local[r]) for l, r in pairs}
    rec = dict(at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), name=name, commit=git("rev-parse", "HEAD"),
               dirty=bool(git("status", "--porcelain", "--", *[l for l, _ in pairs])), all_match=all(f["match"] for f in files.values()), files=files)
    with (ROOT / "deploy" / "deployments.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(dict(name=name, commit=rec["commit"][:8], dirty=rec["dirty"], all_match=rec["all_match"],
                          mismatched=[r for r, f in files.items() if not f["match"]])))
    return 0 if rec["all_match"] else 1


if __name__ == "__main__":
    sys.exit(main())
