#!/usr/bin/env python3
"""Server-only acceptance gate for the three-reference systemd deployment.

This intentionally does not start, stop, promote, or place orders.  It is the
last command run on the Oracle host after an atomic release.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(command: list[str], *, cwd: Path, timeout_seconds: int = 120) -> None:
    print("+", " ".join(command))
    result = subprocess.run(command, cwd=cwd, text=True, check=False, timeout=timeout_seconds)
    if result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/opt/tradebot/reference-current"))
    parser.add_argument("--python", type=Path, default=Path("/usr/bin/python3"))
    parser.add_argument("--state-dir", type=Path, default=Path("/var/lib/tradebot/reference-shadow"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        # The former preflight/healthcheck pair validates the retired
        # shadow_paper_* runtime.  The authoritative acceptance boundary is
        # now the reference release plus its read-only localhost APIs.
        _run(
            [str(args.python), str(root / "deploy" / "reference_acceptance_check.py"),
             "--root", str(root), "--state-dir", str(args.state_dir),
             "--port", str(args.port)], cwd=root)
    except Exception as exc:
        print(f"SERVER_ACCEPTANCE_BLOCKED: {exc}", file=sys.stderr)
        return 2
    print("SERVER_ACCEPTANCE_OK: paper shadow only; live orders remain disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
