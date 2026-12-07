"""F7 (2026-10-23 audit): the hourly staleness check passes a fresh system and names what is stale."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ops_health as oh  # noqa: E402

NOW = 1792760400.0  # 2026-10-23T13:00:00Z


def _iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _system(root, age=600):
    t = NOW - age
    paper = root / "var/lib/tradebot/crowd_paper"
    paper.mkdir(parents=True)
    (paper / "run_status.json").write_text(json.dumps(dict(run_at=_iso(t), failed=[])), encoding="utf-8")
    for sub in ("xsm_paper", "nl_paper", "unlock_paper"):
        d = paper / sub
        d.mkdir(parents=True)
        (d / "run_status.json").write_text(json.dumps(dict(now=_iso(t), errors=[])), encoding="utf-8")
    live = root / "var/lib/tradebot/crowd_live"
    live.mkdir(parents=True)
    (live / "status.json").write_text(json.dumps(dict(now=_iso(t))), encoding="utf-8")
    fleet = live / "fleet"
    fleet.mkdir(parents=True)
    (fleet / "fleet.json").write_text(json.dumps(dict(now=_iso(t), failed={})), encoding="utf-8")
    for d, name in (("var/lib/tradebot/xex_crowd", "2026-10-23.jsonl"), ("opt/tradebot/data/stream_archive", "liquidation_collector_heartbeat.json"),
                    ("var/lib/tradebot-backup", "tradebot_state_20261023T023000Z.tar.gz")):
        p = root / d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x", encoding="utf-8")
        os.utime(p, (t, t))


def test_fresh_system_passes(tmp_path):
    _system(tmp_path)
    res = oh.checks(tmp_path, NOW)
    assert all(v["ok"] for k, v in res.items() if k != "disk"), res


def test_stale_timer_and_failed_step_are_reported(tmp_path):
    _system(tmp_path, age=3 * 3600)                      # everything 3 h old
    (tmp_path / "var/lib/tradebot/crowd_paper/run_status.json").write_text(
        json.dumps(dict(run_at=_iso(NOW - 600), failed=["k2c4"])), encoding="utf-8")
    res = oh.checks(tmp_path, NOW)
    assert not res["paper_steps"]["ok"] and res["paper_ran"]["ok"]
    assert not res["xsm_paper_ran"]["ok"] and not res["nl_paper_ran"]["ok"] and not res["unlock_paper_ran"]["ok"]
    assert not res["dry_fleet_ran"]["ok"]
    assert not res["live_ran"]["ok"] and not res["xex_recorder"]["ok"] and not res["liquidation_collector"]["ok"]
    assert res["backup"]["ok"]                             # a 3 h old snapshot is fine


def test_xsm_and_unlock_errors_and_missing_are_reported(tmp_path):
    _system(tmp_path)
    (tmp_path / "var/lib/tradebot/crowd_paper/xsm_paper/run_status.json").write_text(
        json.dumps(dict(now=_iso(NOW - 300), errors=["funding: timeout"])), encoding="utf-8")
    (tmp_path / "var/lib/tradebot/crowd_paper/unlock_paper/run_status.json").unlink()
    res = oh.checks(tmp_path, NOW)
    assert res["xsm_paper_ran"]["ok"] and not res["xsm_paper_errors"]["ok"]
    assert not res["unlock_paper_ran"]["ok"] and "missing" in res["unlock_paper_ran"]["detail"]
    (tmp_path / "var/lib/tradebot/crowd_live/fleet/fleet.json").write_text(
        json.dumps(dict(now=_iso(NOW - 300), failed={"H_SOL_25": {"rc": 1}})), encoding="utf-8")
    res2 = oh.checks(tmp_path, NOW)
    assert res2["dry_fleet_ran"]["ok"] and not res2["dry_fleet_failed"]["ok"]
