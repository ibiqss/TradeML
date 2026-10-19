"""F3 paper runtime (2026-10-19 audit): late / backdated decisions are booked from when they could have traded."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_paper as cp  # noqa: E402
import crowd_paper_legs as lg  # noqa: E402
import k2c4_paper as kp  # noqa: E402

D0 = "2026-10-15T00:00:00Z"
D1 = "2026-10-16T00:00:00Z"


def _dec(t, delay_min):
    ms = cp.ms_iso(t) + int(delay_min * 60000)
    return dict(time=t, decided_at=cp.iso(ms), decision_delay_min=delay_min)


def test_on_time_decision_books_the_decision_bar_to_the_next_decision():
    t0, t1 = cp.ms_iso(D0), cp.ms_iso(D1)
    assert cp.span(_dec(D0, 4.2), _dec(D1, 3.0), t1 + cp.H) == (t0, t1, True, False)


def test_late_decision_enters_at_the_first_bar_close_after_recording_and_extends_the_previous_day():
    t0, t1 = cp.ms_iso(D0), cp.ms_iso(D1)
    late = _dec(D1, 5 * 60 + 10)                      # recorded 05:10 -> books from the 06:00 close
    assert cp.entry_ms(late) == (t1 + 6 * cp.H, True)
    assert cp.span(_dec(D0, 3.0), late, t1 + 7 * cp.H) == (t0, t1 + 6 * cp.H, True, False)
    assert cp.span(late, None, t1 + 7 * cp.H)[:2] == (t1 + 6 * cp.H, t1 + cp.DAY)


def test_previous_day_is_not_final_until_the_next_decision_exists_or_cannot_appear():
    t1 = cp.ms_iso(D1)
    assert cp.span(_dec(D0, 3.0), None, t1 + 30 * 60000)[2] is False
    assert cp.span(_dec(D0, 3.0), None, t1 + 2 * cp.H)[2] is True


def test_late_leg_entry_pays_taker_without_the_maker_window():
    assert lg.cost(0.5, 100.0, None) == 0.5 * lg.FALLBACK
    assert lg.cost(0.5, 100.0, [99.0, 101.0, 100.0]) == 0.5 * lg.MAKER   # filled: low 99 < 100 * (1 - 1 bp)


def test_k2c4_late_decision_enters_at_discovery_bar_and_stale_ones_are_dropped():
    idx = pd.date_range("2026-10-18 00:00", periods=400, freq="h", tz="UTC")
    data = {"BTC": dict(_index=idx, close=np.ones(len(idx)))}
    sig = "2026-10-18T10:00:00Z"
    on_time = dict(playbook="C4", symbol="BTC", time=sig, side=1.0, exec_time=sig)
    late = dict(on_time, exec_time="2026-10-18T13:00:00Z")
    legacy = {k: v for k, v in on_time.items() if k != "exec_time"}
    stale = dict(on_time, exec_time="2026-10-21T10:00:00Z")   # 72h later: past the C4 hold
    items = kp.execution_items([on_time, late, legacy, stale], data)
    assert [d["j"] for d, _ in items] == [10, 13, 10]


def test_runner_keeps_going_after_a_failed_step_and_reports_failure(tmp_path):
    import crowd_paper_runner as rn
    ok = tmp_path / "ok.py"
    ok.write_text("import sys, pathlib\nst = pathlib.Path(sys.argv[sys.argv.index('--state') + 1])\n"
                  "(st / (pathlib.Path(sys.argv[0]).stem + '.ran')).write_text('x')\n", encoding="utf-8")
    bad = tmp_path / "bad.py"
    bad.write_text("raise SystemExit(3)\n", encoding="utf-8")
    later = tmp_path / "later.py"
    later.write_text(ok.read_text(encoding="utf-8"), encoding="utf-8")
    res = rn.run([("a", sys.executable, ok), ("b", sys.executable, bad), ("c", sys.executable, later)], tmp_path, 60)
    assert [r["rc"] for r in res] == [0, 3, 0]
    assert (tmp_path / "ok.ran").exists() and (tmp_path / "later.ran").exists()
