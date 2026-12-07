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

LEGS = ("F", "G")
SIZES = (1000,)
SCALED = ()
# Active clean comparison tracks (2026-12-07):
# - BTC/ETH/SOL $1000: F_1000, G_1000, H_1000, H_SPK_1000, H_PB15_1000
# - SOL-only $25 live mirror (scale=3.0, gross_cap=1.5, lev=2, kill_dd=0.5): H_SOL_25 vs H_SOL_SPK_25
QUANT_PAPER = (
    ("H_1000",       dict(leg="H", size=1000, scale=1.0, exit_mode="NONE")),
    ("H_SPK_1000",   dict(leg="H", size=1000, scale=1.0, exit_mode="SPIKE30_VOLCAP10")),
    ("H_PB15_1000",  dict(leg="H", size=1000, scale=1.0, exit_mode="SPIKE30_VOLCAP10_PB15")),
    ("H_SOL_25",     dict(leg="H", size=25, scale=3.0, symbols="SOL", leverage=2, gross_cap=1.5, kill_dd=0.5, exit_mode="NONE")),
    ("H_SOL_SPK_25", dict(leg="H", size=25, scale=3.0, symbols="SOL", leverage=2, gross_cap=1.5, kill_dd=0.5, exit_mode="SPIKE30_VOLCAP10")),
)


def name(leg, size, scale=1.0):
    return f"{leg}_{size}" if scale == 1.0 else f"{leg}x{scale:g}_{size}"


def instances():
    """(leg, size, scale) for every standard fleet account."""
    return [(leg, size, 1.0) for leg in LEGS for size in SIZES] + [(leg, size, k) for leg, k in SCALED for size in SIZES]


def child_env(leg, size, scale=1.0, exit_mode="NONE", symbols=None, leverage=None, gross_cap=None, kill_dd=0.35):
    env = dict(PATH=os.environ.get("PATH", "/usr/bin:/bin"), CROWD_LIVE_MODE="dry", CROWD_LIVE_LEG=leg,
               CROWD_LIVE_DRY_EQUITY=str(size), CROWD_LIVE_SCALE=str(scale), CROWD_LIVE_KILL_DD=str(kill_dd), CROWD_LIVE_EQUITY_CAP="0")
    if exit_mode != "NONE":
        env["CROWD_LIVE_EXIT_MODE"] = exit_mode
    if symbols:
        env["CROWD_LIVE_SYMBOLS"] = str(symbols)
    if leverage is not None:
        env["CROWD_LIVE_LEVERAGE"] = str(leverage)
    if gross_cap is not None:
        env["CROWD_LIVE_GROSS_CAP"] = str(gross_cap)
    return env


def run_one(script, root, paper, leg, size, timeout, scale=1.0, key=None, exit_mode="NONE", symbols=None, leverage=None, gross_cap=None, kill_dd=0.35):
    """(return code, stderr tail) of one account's run."""
    acct_key = key or name(leg, size, scale)
    try:
        p = subprocess.run([sys.executable, str(script), "--state", str(root / acct_key), "--paper-state", str(paper), "--no-telegram"],
                           capture_output=True, text=True, timeout=timeout,
                           env=child_env(leg, size, scale, exit_mode=exit_mode, symbols=symbols, leverage=leverage, gross_cap=gross_cap, kill_dd=kill_dd))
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
    def fmt(key, label):
        a = table.get(key)
        return f"{label} {a['equity']:.2f}$ ({a['total_pct']:+.2f}%)" + (" KILL" if a["killed"] else "") if a else f"{label} -"

    lines = [
        f"📄 KURU hesaplar, haftalik (gercek emir yok) | {day}",
        "1000$ BTC/ETH/SOL: " + " | ".join([
            fmt("F_1000", "F"), fmt("G_1000", "G"), fmt("H_1000", "H"), fmt("H_SPK_1000", "H_SPK"), fmt("H_PB15_1000", "H_PB15"),
        ]),
        "25$ SOL canli ayna: " + " | ".join([fmt("H_SOL_25", "H_SOL"), fmt("H_SOL_SPK_25", "H_SOL_SPK")]),
        "Kuru mod: gercek emir yok.",
    ]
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
    for key, cfg in QUANT_PAPER:
        runs[key] = run_one(
            Path(a.code) / "crowd_live.py", root, a.paper,
            cfg["leg"], cfg["size"], a.timeout, cfg.get("scale", 1.0),
            key=key, exit_mode=cfg.get("exit_mode", "NONE"),
            symbols=cfg.get("symbols"), leverage=cfg.get("leverage"),
            gross_cap=cfg.get("gross_cap"), kill_dd=cfg.get("kill_dd", 0.35),
        )
    failed = {key: dict(rc=rc, tail=tail) for key, (rc, tail) in runs.items() if rc != 0}
    table = {name(leg, size, k): account(root, name(leg, size, k), size) for leg, size, k in instances()}
    for key, cfg in QUANT_PAPER:
        table[key] = account(root, key, cfg["size"])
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
