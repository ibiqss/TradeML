"""Daily snapshot of the server's runtime evidence (2026-10-23 audit U8). Standard library only.

Archives each SOURCE directory into OUT/tradebot_state_<UTC stamp>.tar.gz, writes a JSON manifest (file count, bytes, sha256 of the archive),
verifies the archive by reading it back, and keeps the newest KEEP archives. Secrets are never included: sources are state directories only
(no /etc/tradebot). While archiving the CROWD paper state the recorder's lock (STATE/.lock) is held, so no half-written file is copied.
Usage: python3 state_backup.py --out DIR --source NAME=PATH [--source NAME=PATH ...] [--lock PATH] [--keep 14]
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tarfile
import time
from pathlib import Path


@contextlib.contextmanager
def held(lock_path):
    if not lock_path:
        yield
        return
    try:
        import fcntl
    except ImportError:  # not POSIX (tests on Windows): no locking
        yield
        return
    with open(lock_path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)  # waits for a running recorder to finish
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def snapshot(out, sources, lock=None, keep=14, stamp=None):
    out.mkdir(parents=True, exist_ok=True)
    stamp = stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    final = out / f"tradebot_state_{stamp}.tar.gz"
    tmp = final.with_suffix(".gz.tmp")
    files = 0
    with held(lock), tarfile.open(tmp, "w:gz") as tar:
        for name, path in sources.items():
            path = Path(path)
            if not path.exists():
                raise FileNotFoundError(f"source {name}: {path} missing")
            for p in sorted(path.rglob("*")):
                if p.is_file() and not p.name.endswith(".tmp") and p.name != ".lock":
                    tar.add(p, arcname=f"{name}/{p.relative_to(path).as_posix()}")
                    files += 1
    with tarfile.open(tmp, "r:gz") as tar:  # read back: a truncated or corrupt archive fails here
        n = sum(1 for m in tar.getmembers() if m.isfile())
    if n != files:
        raise RuntimeError(f"archive check failed: {n} != {files} files")
    os.replace(tmp, final)
    man = dict(archive=final.name, created_utc=stamp, files=files, bytes=final.stat().st_size, sha256=sha256(final),
               sources={k: str(v) for k, v in sources.items()})
    (out / (final.name + ".json")).write_text(json.dumps(man, indent=1), encoding="utf-8")
    archives = sorted(out.glob("tradebot_state_*.tar.gz"))
    for old in archives[:-keep] if keep > 0 else []:
        old.unlink()
        Path(str(old) + ".json").unlink(missing_ok=True)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--lock")
    ap.add_argument("--keep", type=int, default=14)
    a = ap.parse_args()
    sources = dict(s.split("=", 1) for s in a.source)
    man = snapshot(Path(a.out), sources, a.lock, a.keep)
    print(json.dumps(man))
    return 0


if __name__ == "__main__":
    sys.exit(main())
