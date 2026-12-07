"""Hourly staleness check of the running system (2026-10-19 audit F7). Standard library only.

A crashed unit alerts through OnFailure; this catches what OnFailure cannot: a timer that stopped, a service that "succeeds" without writing,
a dead collector, a missed backup, a full disk. Exit 1 (-> OnFailure Telegram alert) when any check fails; results in OUT (JSON).
Usage: python3 ops_health.py --out FILE [--now-ms MS] [--root /]
"""
from __future__ import annotations

import argparse
import calendar
import json
import os
import shutil
import sys
import time
from pathlib import Path

H = 3600


def iso_age(text, now):
    return now - calendar.timegm(time.strptime(text[:19], "%Y-%m-%dT%H:%M:%S"))


def newest_mtime(d, pattern="*"):
    files = [p for p in Path(d).glob(pattern) if p.is_file()]
    return max(p.stat().st_mtime for p in files) if files else None


def checks(root, now):
    r = Path(root)
    out = {}

    def add(name, ok, detail):
        out[name] = dict(ok=bool(ok), detail=detail)

    rs = r / "var/lib/tradebot/crowd_paper/run_status.json"
    if rs.exists():
        st = json.loads(rs.read_text(encoding="utf-8"))
        age = iso_age(st["run_at"], now)
        add("paper_ran", age <= 2 * H, f"last run {age / 60:.0f} min ago")
        add("paper_steps", not st.get("failed"), f"failed steps: {st.get('failed')}")
    else:
        add("paper_ran", False, "run_status.json missing")
    for name, rel in (("xsm_paper", "var/lib/tradebot/crowd_paper/xsm_paper/run_status.json"),
                      ("nl_paper", "var/lib/tradebot/crowd_paper/nl_paper/run_status.json"),
                      ("unlock_paper", "var/lib/tradebot/crowd_paper/unlock_paper/run_status.json")):
        p = r / rel
        if p.exists():
            st = json.loads(p.read_text(encoding="utf-8"))
            age = iso_age(st["now"], now)
            add(f"{name}_ran", age <= 2 * H, f"last run {age / 60:.0f} min ago")
            add(f"{name}_errors", not st.get("errors"), f"errors: {st.get('errors')}")
        else:
            add(f"{name}_ran", False, "run_status.json missing")
    fl = r / "var/lib/tradebot/crowd_live/fleet/fleet.json"
    if fl.exists():
        st = json.loads(fl.read_text(encoding="utf-8"))
        age = iso_age(st["now"], now)
        add("dry_fleet_ran", age <= 2 * H, f"last run {age / 60:.0f} min ago")
        add("dry_fleet_failed", not st.get("failed"), f"failed: {list((st.get('failed') or {}).keys())}")
    else:
        add("dry_fleet_ran", False, "fleet.json missing")
    ls = r / "var/lib/tradebot/crowd_live/status.json"
    if ls.exists():
        age = iso_age(json.loads(ls.read_text(encoding="utf-8"))["now"], now)
        add("live_ran", age <= 2 * H, f"last run {age / 60:.0f} min ago")
    else:
        add("live_ran", False, "status.json missing")
    x = newest_mtime(r / "var/lib/tradebot/xex_crowd", "*.jsonl")
    add("xex_recorder", x is not None and now - x <= 2 * H, "no file" if x is None else f"last write {(now - x) / 60:.0f} min ago")
    hb = r / "opt/tradebot/data/stream_archive/liquidation_collector_heartbeat.json"
    add("liquidation_collector", hb.exists() and now - hb.stat().st_mtime <= 0.5 * H,
        "heartbeat missing" if not hb.exists() else f"heartbeat {(now - hb.stat().st_mtime) / 60:.0f} min ago")
    b = newest_mtime(r / "var/lib/tradebot-backup", "tradebot_state_*.tar.gz")
    add("backup", b is not None and now - b <= 26 * H, "no snapshot" if b is None else f"last snapshot {(now - b) / H:.1f} h ago")
    du = shutil.disk_usage(str(r))
    add("disk", du.used / du.total <= 0.85, f"{du.used / du.total * 100:.0f} % used")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="/")
    ap.add_argument("--now-ms", type=int)
    a = ap.parse_args()
    now = a.now_ms / 1000 if a.now_ms else time.time()
    res = checks(a.root, now)
    bad = {k: v["detail"] for k, v in res.items() if not v["ok"]}
    status = dict(at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), ok=not bad, checks=res)
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(status, indent=1), encoding="utf-8")
    os.replace(tmp, a.out)
    print(json.dumps(status))
    if bad:
        print("STALE / FAILING: " + "; ".join(f"{k}: {v}" for k, v in bad.items()), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
