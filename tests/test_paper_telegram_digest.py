"""Paper Telegram message (2026-11-20): one clear daily message from the state files per decision day; alerts and K2C4 trades as extra lines."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_paper as cp  # noqa: E402
import crowd_paper_runner as runner  # noqa: E402
import paper_digest as pd  # noqa: E402


def w(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj, encoding="utf-8")


def fixture(tmp_path, legs_through="2026-11-19"):
    st, live = tmp_path / "paper", tmp_path / "live"
    latest = {c: dict(time="2026-11-20T00:00:00Z", z24=z, CROWD_MA200=m) for c, z, m in (("BTC", 1.9, -1.0), ("ETH", -0.66, 0.5), ("SOL", 1.59, -1.0))}
    w(st / "status.json", dict(latest=latest, summary=dict(CROWD_MA200=dict(days=37, total_pct=21.6, max_dd_pct=-4.1))))
    ds = [d for d in ("2026-11-17", "2026-11-18", "2026-11-19") if d <= legs_through]
    w(st / "legs/legs.json", dict(
        days=[dict(time=d + "T00:00:00Z", status="DONE", A=0.01, B=0.015, F=0.008, G=0.012) for d in ds],
        summary={k: dict(days=37, total_pct=v, max_dd_pct=-4.0) for k, v in dict(A=21.9, B=39.1, F=19.9, G=34.4).items()},
        ledger=dict(G=[dict(symbol="SOL", time=d + "T00:00:00Z", weight=-0.36, status="DONE", net_pct=0.2) for d in ds]
                    + [dict(symbol="SOL", time="2026-11-20T00:00:00Z", weight=-0.36, status="PENDING", net_pct=None)])))
    w(st / "ext/ext.json", dict(days=[dict(time=d + "T00:00:00Z", status="DONE", C=0.004, D=0.012, E=0.009) for d in ("2026-11-17", "2026-11-18", "2026-11-19")],
                                summary={k: dict(days=37, total_pct=v, max_dd_pct=-3.0) for k, v in dict(C=10.1, D=27.7, E=32.4).items()}))
    w(st / "k2c4/k2c4.json", dict(summary=dict(PORTFOLIO_F1=dict(days=37, total_pct=14.2, max_dd_pct=-2.9), K2C4=dict(days=0, total_pct=0.0, max_dd_pct=0.0))))
    w(live / "state.json", dict(equity_open=22.70, equity_day=20.0))
    w(live / "status.json", dict(day="2026-11-20T00:00:00Z", coins=dict(SOL=dict(w=-0.54))))
    w(live / "events.jsonl", json.dumps(dict(kind="PLAN", day="2026-11-17T00:00:00Z")) + "\n")
    w(live / "equity.jsonl", "\n".join(json.dumps(x) for x in (dict(equity=22.9, day="2026-11-16T00:00:00Z"), dict(equity=22.5, day="2026-11-17T00:00:00Z"))) + "\n")
    return st, live


THU_3UTC = time.strptime("2026-11-20 03:00", "%Y-%m-%d %H:%M")


def test_daily_message_has_positions_live_line_and_every_leg(tmp_path):
    st, live = fixture(tmp_path)
    msg = pd.build(st, live=live, now=THU_3UTC)
    assert msg.startswith("📄 PAPER") and "19 Kas gunu bitti" in msg and "20 Kas karari" in msg
    assert "BTC: SHORT 1/3 | z +1.90 | G'de var" in msg and "ETH: LONG 1/6 (trend tersi) | z -0.66 | G'de yok" in msg
    for k in "BDEAFC":
        assert f"  {k}: gun " in msg
    assert "  G (canli): gun " in msg
    assert "gun +1.20% | toplam +34.4% | DD -4.0%" in msg  # G line
    # live: 22.70 - 22.50 = +0.20 USD; paper: 3 SOL rows x 0.2 % x (0.54 / 0.36) x 20 USD = +0.18 USD
    assert "canli +0.20 USD | paper G ayni boyutta +0.18 USD | fark +0.02 (3 gun" in msg
    assert "F1 + K2C4 +14.2%" in msg and "Hafta" not in msg


def test_monday_adds_weekly_ranking(tmp_path):
    st, live = fixture(tmp_path)
    msg = pd.build(st, live=live, now=time.strptime("2026-11-23 03:00", "%Y-%m-%d %H:%M"))
    lines = msg.splitlines()
    i = next(j for j, x in enumerate(lines) if x.startswith("Hafta"))
    assert lines[i + 1].startswith("  1. B +4.6%") and "(3 gun)" in lines[i + 1]  # B: 3 x 1.5 % is the best leg in the fixture
    assert lines[i + 7].startswith("  7. C ")


def test_sent_once_per_decision_day_and_events_kept(tmp_path, monkeypatch):
    st, live = fixture(tmp_path)
    box = st / "telegram_outbox.txt"
    monkeypatch.setenv("TELEGRAM_OUTBOX", str(box))
    cp.telegram("TradeBOTU CROWD bacaklar | 2026-11-19 gunu bitti\nA limit emir: gun +1.00%\nPaper kayit: emir yok, anahtar yok.")
    cp.telegram("TradeBOTU K2C4 + portfoy (paper)\nK2 SOL LONG acildi @ 73.00 | yapisal stop 70.00\nPaper kayit: emir yok, anahtar yok.")
    monkeypatch.delenv("TELEGRAM_OUTBOX")
    sent = []
    assert runner.send_digest(box, send=lambda t: sent.append(t) or True, state=st, live=live, now=THU_3UTC) is True
    assert len(sent) == 1 and not box.exists() and "Olaylar:" in sent[0] and "K2 SOL LONG acildi" in sent[0]
    assert "A limit emir" not in sent[0] and "Paper kayit" not in sent[0]  # step texts are replaced by the built message
    assert runner.send_digest(box, send=lambda t: sent.append(t) or True, state=st, live=live, now=THU_3UTC) is None and len(sent) == 1
    w(box, "TradeBOTU CROWD_MA200 paper | UYARI: 2026-11-21 00:00 karari yazilamadi\n\x1e\n")
    assert runner.send_digest(box, send=lambda t: sent.append(t) or True, state=st, live=live, now=THU_3UTC) is True
    assert len(sent) == 2 and "UYARI" in sent[1] and "Bacaklar" not in sent[1]


def test_waits_for_legs_until_fallback_hour_and_retries_after_failure(tmp_path):
    st, live = fixture(tmp_path, legs_through="2026-11-18")
    box = st / "telegram_outbox.txt"
    early = time.strptime("2026-11-20 00:30", "%Y-%m-%d %H:%M")
    assert runner.send_digest(box, send=lambda t: 1 / 0, state=st, live=live, now=early) is None
    assert runner.send_digest(box, send=lambda t: False, state=st, live=live, now=THU_3UTC) is False
    assert not (st / "digest_sent.json").exists()
    sent = []
    assert runner.send_digest(box, send=lambda t: sent.append(t) or True, state=st, live=live, now=THU_3UTC) is True
    assert json.loads((st / "digest_sent.json").read_text()) == ["2026-11-20"]


def test_missing_live_dir_drops_only_the_live_line(tmp_path):
    st, _ = fixture(tmp_path)
    msg = pd.build(st, live=tmp_path / "nope", now=THU_3UTC)
    assert "Canli vs paper" not in msg and "  G (canli)" in msg


def test_account_size_table_from_lots(tmp_path):
    st, live = fixture(tmp_path)
    b = lambda v: dict(total_pct=v)  # noqa: E731
    w(st / "lots/lots.json", dict(unlimited=dict(G=b(34.36), F_X2=b(41.97)), legs=dict(G={"200": b(35.58), "1000": b(34.56)}, F_X2={"200": b(41.8), "1000": b(41.75)})))
    msg = pd.build(st, live=live, now=THU_3UTC)
    assert "Hesap boyu (toplam): sinirsiz | 200$ | 1000$" in msg and "  G: +34.4% | +35.6% | +34.6%" in msg and "  F_X2: +42.0% | +41.8% | +41.8%" in msg
