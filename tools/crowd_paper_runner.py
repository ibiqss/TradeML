"""Hourly paper chain on the server: crowd_paper -> legs -> ext -> lots -> k2c4_paper (stdlib only).

Every step runs even when an earlier one failed (later steps read the last good state of the earlier ones), so one failing script no longer
blocks the rest of the hour (2026-10-19 audit F0/F3). Exit code 1 when any step failed or timed out, so systemd marks the unit failed and its
OnFailure alert fires. Per-step results go to STATE/run_status.json.
Usage: python3 crowd_paper_runner.py --state DIR [--code DIR] [--venv-python PATH] [--timeout S]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def steps(code, venv_python):
    py = sys.executable
    return [("crowd_paper", py, code / "crowd_paper.py"), ("legs", py, code / "crowd_paper_legs.py"), ("ext", py, code / "crowd_paper_ext.py"), ("lots", py, code / "crowd_paper_lots.py"),
            ("k2c4", venv_python, code / "k2c4_paper.py")]


def run(chain, state, timeout, extra=()):
    out = []
    for name, py, script in chain:
        t0 = time.time()
        try:
            p = subprocess.run([str(py), str(script), "--state", str(state), *extra], capture_output=True, text=True, timeout=timeout)
            rc, tail = p.returncode, (p.stderr or p.stdout)[-600:]
            sys.stdout.write(p.stdout)
            sys.stderr.write(p.stderr)
        except subprocess.TimeoutExpired:
            rc, tail = "TIMEOUT", f"timed out after {timeout} s"
        except OSError as e:
            rc, tail = "OSERROR", repr(e)[:600]
        out.append(dict(step=name, rc=rc, seconds=round(time.time() - t0, 1), tail=None if rc == 0 else tail))
    return out


NOISE = ("Paper kayit: emir yok, anahtar yok.", "Karsilastirma:")


def digest(texts):
    """One paper message from the run's step messages: 'TradeBOTU ' prefixes and repeated footers / comparison-only lines dropped."""
    parts = []
    for t in texts:
        lines = [x for x in t.strip().splitlines() if x.strip() and not x.startswith(NOISE)]
        if len(lines) > 1 or (lines and "UYARI" in lines[0]):
            lines[0] = "▸ " + lines[0].removeprefix("TradeBOTU ")
            parts.append("\n".join(lines))
    if not parts:
        return None
    return f"📄 PAPER (gercek emir yok) | {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC\n\n" + "\n\n".join(parts)


def send_digest(box, send=None):
    """Send the collected messages as one; on failure keep them for the next run. Returns True / False / None (nothing to send)."""
    if not box.exists():
        return None
    texts = [x for x in box.read_text(encoding="utf-8").split("\x1e") if x.strip()]
    text = digest(texts)
    if text is None:
        box.unlink()
        return None
    if send is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import crowd_paper
        send = crowd_paper.telegram
    ok = send(text[:4000])
    if ok or ok is None:  # sent, or Telegram not configured on this host
        box.unlink()
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--code", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--venv-python", default="/opt/tradebot/venv/bin/python")
    ap.add_argument("--timeout", type=int, default=240)
    a = ap.parse_args()
    state = Path(a.state)
    box = state / "telegram_outbox.txt"
    os.environ["TELEGRAM_OUTBOX"] = str(box)  # children append their messages here instead of sending them one by one
    res = run(steps(Path(a.code), a.venv_python), state, a.timeout)
    os.environ.pop("TELEGRAM_OUTBOX", None)
    send_digest(box)
    failed = [r["step"] for r in res if r["rc"] != 0]
    status = dict(run_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), steps=res, failed=failed)
    tmp = state / "run_status.json.tmp"
    tmp.write_text(json.dumps(status, indent=1), encoding="utf-8")
    os.replace(tmp, state / "run_status.json")
    if failed:
        print("failed steps: " + ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
