"""Dry-run fleet: one simulated crowd_live account per paper leg (A, B, C, D, E, F) and account size (200, 1000 USD), plus leg F at 2x and 3x size. Standard library only.

Each account is a separate crowd_live.py process with its own state directory. The child environment is built here, not inherited: mode is always dry and no exchange key is passed, so
this service cannot place an order. Accounts start flat on --first-day (00:00 UTC); the scaled accounts on --scaled-first-day. Summary: ROOT/fleet.json and one Telegram message per day
after 02:00 UTC. Exit 1 when any account failed. The dry exchange does not model margin or liquidation: the scaled accounts show the leverage only through returns, stops and the kill-switch.
Usage: python3 crowd_dry_fleet.py --root DIR --paper DIR --first-day YYYY-MM-DD [--scaled-first-day YYYY-MM-DD] [--code DIR] [--timeout S]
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

LEGS = ("A", "B", "C", "D", "E", "F", "G")
SIZES = (200, 1000)
SCALED = (("F", 2.0), ("F", 3.0))
# 2026-12-06: BTC/ETH/SOL $1000 side-by-side paper tracks for H vs H+SPIKE30_VOLCAP10 vs H+SPK30_VC10_PB15
QUANT_PAPER = (
    ("H_1000", "H", 1000, 1.0, "NONE"),
    ("H_SPK_1000", "H", 1000, 1.0, "SPIKE30_VOLCAP10"),
    ("H_PB15_1000", "H", 1000, 1.0, "SPIKE30_VOLCAP10_PB15"),
)


def name(leg, size, scale=1.0):
    return f"{leg}_{size}" if scale == 1.0 else f"{leg}x{scale:g}_{size}"


def instances():
    """(leg, size, scale) for every standard fleet account."""
    return [(leg, size, 1.0) for leg in LEGS for size in SIZES] + [(leg, size, k) for leg, k in SCALED for size in SIZES]


def child_env(leg, size, scale=1.0, exit_mode="NONE"):
    env = dict(PATH=os.environ.get("PATH", "/usr/bin:/bin"), CROWD_LIVE_MODE="dry", CROWD_LIVE_LEG=leg,
               CROWD_LIVE_DRY_EQUITY=str(size), CROWD_LIVE_SCALE=str(scale), CROWD_LIVE_KILL_DD="0.35", CROWD_LIVE_EQUITY_CAP="0")
    if exit_mode != "NONE":
        env["CROWD_LIVE_EXIT_MODE"] = exit_mode
    return env


def run_one(script, root, paper, leg, size, timeout, scale=1.0, key=None, exit_mode="NONE"):
    """(return code, stderr tail) of one account's run."""
    acct_key = key or name(leg, size, scale)
    try:
        p = subprocess.run([sys.executable, str(script), "--state", str(root / acct_key), "--paper-state", str(paper), "--no-telegram"],
                           capture_output=True, text=True, timeout=timeout, env=child_env(leg, size, scale, exit_mode=exit_mode))
        return p.returncode, None if p.returncode == 0 else (p.stderr or p.stdout)[-400:]
    except subprocess.TimeoutExpired:
        return "TIMEOUT", f"timed out after {timeout} s"
    except OSError as e:
        return "OSERROR", repr(e)[:400]


def account(root, key, size):
    p = root / key / "status.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text(encoding="utf-8"))
    return dict(equity=round(s["equity"], 2), total_pct=round((s["equity"] / size - 1) * 100, 2), peak=round(s["peak"], 2), killed=s["killed"], day=s["day"])


def message(day, table):
    lines = [f"📄 KURU hesaplar, haftalik (gercek emir yok) | {day}", "bacak: 200$ | 1000$ (bakiye, toplam %)"]
    rows = [(leg, leg, 1.0) for leg in LEGS] + [(f"{leg} x{k:g}", leg, k) for leg, k in SCALED]
    for label, leg, k in rows:
        cells = []
        for z in SIZES:
            a = table.get(name(leg, z, k))
            cells.append(f"{a['equity']:.2f} ({a['total_pct']:+.2f}%)" + (" KILL" if a["killed"] else "") if a else "-")
        lines.append(f"{label}: " + " | ".join(cells))
    q_cells = []
    for key, _, _, _, _ in QUANT_PAPER:
        a = table.get(key)
        lbl = key.replace("_1000", "")
        q_cells.append(f"{lbl} {a['equity']:.2f} ({a['total_pct']:+.2f}%)" if a else f"{lbl} -")
    lines.append("H quant (1000$ BTC/ETH/SOL): " + " | ".join(q_cells))
    lines.append("Kuru mod: gercek emir yok. x2 / x3: tasfiye modellenmiyor.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--first-day", required=True)
    ap.add_argument("--scaled-first-day")
    ap.add_argument("--code", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--no-telegram", action="store_true")
    a = ap.parse_args()
    now = time.time()
    start = lambda d: calendar.timegm(time.strptime(d, "%Y-%m-%d"))
    if now < start(a.first_day):
        return 0
    scaled_open = now >= start(a.scaled_first_day or a.first_day)
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    live = [(leg, size, k) for leg, size, k in instances() if k == 1.0 or scaled_open]
    runs = {name(leg, size, k): run_one(Path(a.code) / "crowd_live.py", root, a.paper, leg, size, a.timeout, k) for leg, size, k in live}
    for key, leg, size, k, exit_mode in QUANT_PAPER:
        runs[key] = run_one(Path(a.code) / "crowd_live.py", root, a.paper, leg, size, a.timeout, k, key=key, exit_mode=exit_mode)
    failed = {key: dict(rc=rc, tail=tail) for key, (rc, tail) in runs.items() if rc != 0}
    table = {name(leg, size, k): account(root, name(leg, size, k), size) for leg, size, k in instances()}
    for key, _, size, _, _ in QUANT_PAPER:
        table[key] = account(root, key, size)
    today = time.strftime("%Y-%m-%d", time.gmtime(now))
    done = root / "notified.txt"
    tg = None
    # 2026-11-15: weekly table (Mondays) instead of daily, plus at once when a dry account hits its kill-switch
    kills_p = root / "notified_kills.json"
    kills_known = set(json.loads(kills_p.read_text(encoding="utf-8"))) if kills_p.exists() else set()
    kills = {k for k, v in table.items() if v and v["killed"]}
    new_kills = sorted(kills - kills_known)
    weekly = time.gmtime(now).tm_wday == 0 and time.gmtime(now).tm_hour >= 2 and (not done.exists() or done.read_text(encoding="utf-8") != today)
    if (weekly or new_kills) and not a.no_telegram:
        text = message(today, table) + (f"\nYENI KILL: {', '.join(new_kills)}" if new_kills else "")
        tg = cl.telegram(text)
        if tg:
            if weekly:
                cl.atomic_write(done, today)
            cl.atomic_write(kills_p, json.dumps(sorted(kills | kills_known)))
    cl.atomic_write(root / "fleet.json", json.dumps(dict(schema_version="crowd_dry_fleet_v2", now=cl.iso(int(now * 1000)), first_day=a.first_day, scaled_first_day=a.scaled_first_day,
                                                         accounts=table, failed=failed, telegram=tg), indent=1))
    if failed:
        print("failed accounts: " + json.dumps(failed)[:1500], file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
