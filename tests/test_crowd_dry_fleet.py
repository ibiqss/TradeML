"""Dry-run fleet (2026-11-09): every leg at both sizes, always dry, no exchange key reaches an account; legs C / D / E size with the ext multipliers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_dry_fleet as fl  # noqa: E402
from test_crowd_live import CFG, D, paper, run  # noqa: E402
from test_crowd_live_dry import Sim  # noqa: E402


def test_fleet_accounts_are_always_dry_and_get_no_keys(monkeypatch):
    assert len(fl.instances()) == 2 and fl.instances() == [("F", 1000, 1.0), ("G", 1000, 1.0)]
    assert fl.name("F", 200, 3.0) == "Fx3_200"
    assert float(fl.child_env("F", 200, 3.0)["CROWD_LIVE_SCALE"]) == 3.0
    monkeypatch.setenv("BINANCE_API_KEY", "x")
    monkeypatch.setenv("BINANCE_API_SECRET", "y")
    monkeypatch.setenv("CROWD_LIVE_MODE", "live")
    monkeypatch.setenv("CROWD_LIVE_CONFIRM", "I_ACCEPT_REAL_ORDERS")
    env = fl.child_env("C", 1000)
    assert env["CROWD_LIVE_MODE"] == "dry" and env["CROWD_LIVE_LEG"] == "C" and env["CROWD_LIVE_DRY_EQUITY"] == "1000"
    assert not {k for k in env if "BINANCE" in k or k == "CROWD_LIVE_CONFIRM"}
    env_pb = fl.child_env("H", 1000, 1.0, exit_mode="SPIKE30_VOLCAP10_PB15")
    assert env_pb["CROWD_LIVE_MODE"] == "dry" and env_pb["CROWD_LIVE_LEG"] == "H" and env_pb["CROWD_LIVE_EXIT_MODE"] == "SPIKE30_VOLCAP10_PB15"
    assert not {k for k in env_pb if "BINANCE" in k or k == "CROWD_LIVE_CONFIRM"}
    assert [x[0] for x in fl.QUANT_PAPER] == ["H_1000", "H_SPK_1000", "H_PB15_1000", "H_SOL_25", "H_SOL_SPK_25"]
    # Live SOL mirror env matches live authorization exactly (always dry, zero keys!)
    sol_cfg = dict(fl.QUANT_PAPER)["H_SOL_SPK_25"]
    env_sol = fl.child_env(
        sol_cfg["leg"], sol_cfg["size"], sol_cfg["scale"], exit_mode=sol_cfg["exit_mode"],
        symbols=sol_cfg["symbols"], leverage=sol_cfg["leverage"], gross_cap=sol_cfg["gross_cap"], kill_dd=sol_cfg["kill_dd"],
    )
    assert env_sol["CROWD_LIVE_MODE"] == "dry" and env_sol["CROWD_LIVE_SYMBOLS"] == "SOL"
    assert env_sol["CROWD_LIVE_SCALE"] == "3.0" and env_sol["CROWD_LIVE_GROSS_CAP"] == "1.5"
    assert env_sol["CROWD_LIVE_LEVERAGE"] == "2" and env_sol["CROWD_LIVE_KILL_DD"] == "0.5"
    assert env_sol["CROWD_LIVE_EXIT_MODE"] == "SPIKE30_VOLCAP10"
    assert not {k for k in env_sol if "BINANCE" in k or k == "CROWD_LIVE_CONFIRM"}


def test_failed_account_is_reported(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import sys; print('boom', file=sys.stderr); sys.exit(3)", encoding="utf-8")
    rc, tail = fl.run_one(bad, tmp_path, tmp_path, "A", 200, 30)
    assert rc == 3 and "boom" in tail


def test_leg_c_uses_the_ext_multiplier_and_waits_for_it(tmp_path):
    p = paper(tmp_path, w=dict(BTC=1.0, ETH=-1.0, SOL=0.5))
    (tmp_path / "live").mkdir()
    now = D + 3 * 60_000
    s = run(Sim(tmp_path / "live", now, equity=1000.0), tmp_path, now, dict(CFG, leg="C"))
    assert s["coins"] == {}                                   # ext.json not written yet: no plan
    (p / "ext").mkdir()
    day = fl.cl.iso(D)
    (p / "ext" / "ext.json").write_text(json.dumps(dict(days=[dict(time=day, mult={c: dict(C=m, D=1.0, E=1.0) for c, m in dict(BTC=1.5, ETH=0.5, SOL=1.0).items()})])), encoding="utf-8")
    s = run(Sim(tmp_path / "live", now, equity=1000.0), tmp_path, now, dict(CFG, leg="C"))
    assert s["coins"]["BTC"]["w"] == pytest.approx(1.5 / 3) and s["coins"]["ETH"]["w"] == pytest.approx(-0.5 / 3) and s["coins"]["SOL"]["w"] == pytest.approx(0.5 / 3)
