"""Dry-run fleet: one simulated crowd_live account per paper leg (A, B, C, D, E, F) and account size (200, 1000 USD). Standard library only.

Each account is a separate crowd_live.py process with its own state directory. The child environment is built here, not inherited: mode is always dry and no exchange key is passed, so
this service cannot place an order. Accounts start flat on --first-day (00:00 UTC). Summary: ROOT/fleet.json and one Telegram message per day after 02:00 UTC. Exit 1 when any account failed.
Usage: python3 crowd_dry_fleet.py --root DIR --paper DIR --first-day YYYY-MM-DD [--code DIR] [--timeout S]
"""
from __future__ import annotations

import argparse
import calendar
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import crowd_live as cl

LEGS = ("A", "B", "C", "D", "E", "F")
SIZES = (200, 1000)


def instances():
    return [(leg, size) for leg in LEGS for size in SIZES]


def child_env(leg, size):
    return dict(PATH=os.environ.get("PATH", "/usr/bin:/bin"), CROWD_LIVE_MODE="dry", CROWD_LIVE_LEG=leg, CROWD_LIVE_DRY_EQUITY=str(size), CROWD_LIVE_SCALE="1.0", CROWD_LIVE_KILL_DD="0.35", CROWD_LIVE_EQUITY_CAP="0")


def run_one(script, root, paper, leg, size, timeout):
    """(return code, stderr tail) of one account's run."""
    try:
        p = subprocess.run([sys.executable, str(script), "--state", str(root / f"{leg}_{size}"), "--paper-state", str(paper), "--no-telegram"],
                           capture_output=True, text=True, timeout=timeout, env=child_env(leg, size))
        return p.returncode, None if p.returncode == 0 else (p.stderr or p.stdout)[-400:]
    except subprocess.TimeoutExpired:
        return "TIMEOUT", f"timed out after {timeout} s"
    except OSError as e:
        return "OSERROR", repr(e)[:400]


def account(root, leg, size):
    p = root / f"{leg}_{size}" / "status.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text(encoding="utf-8"))
    return dict(equity=round(s["equity"], 2), total_pct=round((s["equity"] / size - 1) * 100, 2), peak=round(s["peak"], 2), killed=s["killed"], day=s["day"])


def message(day, table):
    lines = [f"TradeBOTU kuru hesaplar | {day}", "bacak: 200$ | 1000$ (bakiye, toplam %)"]
    for leg in LEGS:
        cells = [f"{table[f'{leg}_{z}']['equity']:.2f} ({table[f'{leg}_{z}']['total_pct']:+.2f}%)" + (" KILL" if table[f"{leg}_{z}"]["killed"] else "") if table.get(f"{leg}_{z}") else "-" for z in SIZES]
        lines.append(f"{leg}: " + " | ".join(cells))
    lines.append("Kuru mod: gercek emir yok.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--first-day", required=True)
    ap.add_argument("--code", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--no-telegram", action="store_true")
    a = ap.parse_args()
    now = time.time()
    if now < calendar.timegm(time.strptime(a.first_day, "%Y-%m-%d")):
        return 0
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    runs = {f"{leg}_{size}": run_one(Path(a.code) / "crowd_live.py", root, a.paper, leg, size, a.timeout) for leg, size in instances()}
    failed = {k: dict(rc=rc, tail=tail) for k, (rc, tail) in runs.items() if rc != 0}
    table = {f"{leg}_{size}": account(root, leg, size) for leg, size in instances()}
    today = time.strftime("%Y-%m-%d", time.gmtime(now))
    done = root / "notified.txt"
    tg = None
    if time.gmtime(now).tm_hour >= 2 and not a.no_telegram and (not done.exists() or done.read_text(encoding="utf-8") != today):
        tg = cl.telegram(message(today, table))
        if tg:
            cl.atomic_write(done, today)
    cl.atomic_write(root / "fleet.json", json.dumps(dict(schema_version="crowd_dry_fleet_v1", now=cl.iso(int(now * 1000)), first_day=a.first_day, accounts=table, failed=failed, telegram=tg), indent=1))
    if failed:
        print("failed accounts: " + json.dumps(failed)[:1500], file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
