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


def test_new_legs_xsm_and_unlock_in_digest_and_runner_wait(tmp_path):
    st, live = fixture(tmp_path)
    w(st / "xsm_paper/ledger.json", dict(
        now="2026-11-20T00:08:00Z", last_final_day="2026-11-19",
        books=dict(
            XSM_ENS=dict(days=3, equity=1.038, max_dd=0.0, daily=[
                dict(day="2026-11-17", net=0.01, equity=1.01),
                dict(day="2026-11-18", net=0.015, equity=1.025),
                dict(day="2026-11-19", net=0.0127, equity=1.038),
            ]),
            XSM_7D_K4=dict(days=0, equity=1.0, max_dd=0.0, daily=[]),
        ),
    ))
    w(st / "xsm_paper/decisions.jsonl", json.dumps(dict(
        sub="K4_W3", day=20777, date="2026-11-20",
        legs=dict(BTWUSDT=dict(w=0.125), ARIAUSDT=dict(w=0.125), WLFIUSDT=dict(w=-0.125), MEGAUSDT=dict(w=-0.125)),
    )) + "\n")
    w(st / "xsm_paper/stops.jsonl", "\n".join(json.dumps(dict(sub=s, day0=20777, sym="EVAAUSDT", slip_bps=12.6, at="2026-11-20T09:03:34Z"))
                                              for s in ("K5_W3", "K6_W3")) + "\n")
    w(st / "unlock_paper/run_status.json", dict(now="2026-11-19T23:45:00Z", errors=[], calendar=[176, 176]))
    w(st / "unlock_paper/ledger.json", dict(
        summary=dict(open=1, closed=1, mean_v0=0.025, mean_v1=0.018, hit=1.0),
        books=dict(V0=dict(days=4, equity=1.012, max_dd=-0.005), V1=dict(days=4, equity=1.009, max_dd=-0.004)),
        events=[dict(sym="PUMP", T="2026-12-12", closed=False), dict(sym="ARB", T="2026-11-19", closed=True)],
    ))
    w(st / "unlock_paper/decisions.jsonl", "\n".join(json.dumps(x) for x in (
        dict(sym="PUMP", status="entered", decided_at="2026-11-20T00:15:01Z"),
        dict(sym="BIGTIME", status="skip_liquidity", decided_at="2026-11-20T00:15:02Z"),
    )) + "\n")

    # Before unlock_paper runs for 2026-11-20, runner waits during 00 UTC hour
    early = time.strptime("2026-11-20 00:11", "%Y-%m-%d %H:%M")
    assert runner.daily_due(st, early) is None
    # Once unlock_paper finishes for 2026-11-20, runner is ready immediately
    w(st / "unlock_paper/run_status.json", dict(now="2026-11-20T00:16:00Z", errors=[], calendar=[176, 176]))
    ready_t = time.strptime("2026-11-20 00:21", "%Y-%m-%d %H:%M")
    assert runner.daily_due(st, ready_t) == "2026-11-20"

    msg = pd.build(st, live=live, now=THU_3UTC)
    assert "Yeni bacaklar (0 agirlik):" in msg
    assert "XSM_ENS (3g): gun +1.27% | toplam +3.8% | DD 0.0%" in msg
    assert "XSM_7D_K4: 0 gun (ilk Pazar bekleniyor)" in msg
    assert "XSM 20 Kas (K4): L BTW/ARIA | S WLFI/MEGA" in msg
    assert "XSM stop: EVAA (2 alt-kitap, kayma +12.6 bps)" in msg
    assert "UNLOCK (1 acik, 1 kapali): V0 +1.2% (DD -0.5%) | V1 +0.9% | takvim 176/176" in msg
    assert "UNLOCK kapanan: ort V0 +2.50% | V1 +1.80% | isabet 100%" in msg
    assert "UNLOCK acik: PUMP (T 12 Ara)" in msg
    assert "UNLOCK son karar: girdi: PUMP | atlandi: 1 liquidity" in msg
    # Monday ranking includes XSM_ENS
    mon_msg = pd.build(st, live=live, now=time.strptime("2026-11-23 03:00", "%Y-%m-%d %H:%M"))
    assert "XSM_ENS +3.8%" in mon_msg


def test_xsm_shadow_books_and_btc_brake_in_digest(tmp_path):
    st, live = fixture(tmp_path)
    w(st / "xsm_paper/ledger.json", dict(
        now="2026-11-20T00:08:00Z", last_final_day="2026-11-19",
        btc_regime=dict(date="2026-11-20", btc_r30=-0.123, btc_v20=0.448, btc_brake=True, bh_mult=0.25),
        books=dict(
            XSM_ENS=dict(days=3, equity=1.038, max_dd=0.0, daily=[dict(day="2026-11-19", net=0.0127, equity=1.038)]),
            XSM_7D_K4=dict(days=0, equity=1.0, max_dd=0.0, daily=[]),
            XSM_SBTC_BH=dict(days=2, equity=1.015, max_dd=-0.002, daily=[dict(day="2026-11-19", net=0.004, equity=1.015)]),
            XSM_LCAP_BH=dict(days=2, equity=1.021, max_dd=-0.003, daily=[dict(day="2026-11-19", net=0.006, equity=1.021)]),
            XSM_SBTC=dict(days=2, equity=1.052, max_dd=-0.008, daily=[dict(day="2026-11-19", net=0.016, equity=1.052)]),
            XSM_LCAP=dict(days=0, equity=1.0, max_dd=0.0, daily=[]),
        ),
    ))
    w(st / "xsm_paper/decisions.jsonl", "\n".join(json.dumps(x) for x in (
        dict(sub="K4_W3", day=20777, date="2026-11-20", legs=dict(EVAAUSDT=dict(w=0.125), WLFIUSDT=dict(w=-0.125))),
        dict(sub="LCAP_W3", day=20777, date="2026-11-20", legs=dict(ARIAUSDT=dict(w=0.125), WLFIUSDT=dict(w=-0.125))),
    )) + "\n")
    msg = pd.build(st, live=live, now=THU_3UTC)
    assert "XSM_SBTC_BH (2g): gun +0.40% | toplam +1.5% | DD -0.2%" in msg
    assert "XSM_LCAP_BH (2g): gun +0.60% | toplam +2.1% | DD -0.3%" in msg
    assert "XSM_SBTC (2g): gun +1.60% | toplam +5.2% | DD -0.8%" in msg
    assert "XSM_LCAP: 0 gun (yeni)" in msg
    assert "XSM BTC freni: ACIK (0.25x) | r30 -12.3% | v20 44.8%" in msg
    assert "XSM 20 Kas (LCAP): L ARIA" in msg
    mon_msg = pd.build(st, live=live, now=time.strptime("2026-11-23 03:00", "%Y-%m-%d %H:%M"))
    assert "XSM_SBTC_BH +0.4%" in mon_msg and "XSM_LCAP_BH +0.6%" in mon_msg


def test_account_size_table_includes_xsm_unlock_and_k2c4(tmp_path):
    st, live = fixture(tmp_path)
    b = lambda v, **kw: dict(total_pct=v, **kw)  # noqa: E731
    w(st / "lots/lots.json", dict(unlimited=dict(G=b(34.36)), legs=dict(G={"200": b(35.58), "1000": b(34.56)})))
    w(st / "xsm_paper/ledger.json", dict(
        now="2026-11-20T00:08:00Z", last_final_day="2026-11-19",
        books=dict(
            XSM_ENS=dict(days=5, equity=1.13, max_dd=-0.02, daily=[]),
            XSM_7D_K4=dict(days=5, equity=1.112, max_dd=-0.015, daily=[]),
            XSM_LCAP_BH=dict(days=2, equity=0.997, max_dd=-0.003, daily=[]),
        ),
        lots=dict(
            XSM_ENS={"200": b(12.1, skipped_sym_days=4, total_sym_days=20), "1000": b(12.9, skipped_sym_days=0, total_sym_days=20)},
            XSM_7D_K4={"200": b(11.4, skipped_sym_days=0, total_sym_days=40), "1000": b(11.2, skipped_sym_days=0, total_sym_days=40)},
            XSM_LCAP_BH={"200": b(0.0, skipped_sym_days=16, total_sym_days=16), "1000": b(-0.2, skipped_sym_days=2, total_sym_days=16)},
        ),
    ))
    w(st / "unlock_paper/ledger.json", dict(
        summary=dict(open=0, closed=1, mean_v0=0.02, mean_v1=0.015, hit=1.0),
        books=dict(V0=dict(days=6, equity=1.02, max_dd=0.0), V1=dict(days=6, equity=1.015, max_dd=0.0)),
        lots=dict(
            UNLOCK_V0={"200": b(0.0, skipped_event_days=6, total_event_days=6), "1000": b(2.0, skipped_event_days=0, total_event_days=6)},
            UNLOCK_V1={"200": b(0.0, skipped_event_days=6, total_event_days=6), "1000": b(1.5, skipped_event_days=0, total_event_days=6)},
        ),
    ))
    w(st / "k2c4/k2c4.json", dict(
        summary=dict(PORTFOLIO_F1=dict(days=37, total_pct=14.2, max_dd_pct=-2.9), K2C4=dict(days=5, total_pct=2.4, max_dd_pct=-1.0)),
        lots=dict(K2C4={"200": b(2.3, skipped_trades=0, total_trades=2), "1000": b(2.4, skipped_trades=0, total_trades=2)}),
    ))
    msg = pd.build(st, live=live, now=THU_3UTC)
    assert "  XSM_ENS: +13.0% | +12.1% | +12.9%" in msg
    assert "  XSM_7D_K4: +11.2% | +11.4% | +11.2%" in msg
    assert "  XSM_LCAP_BH: -0.3% | +0.0% (lot alti) | -0.2%" in msg
    assert "  UNLOCK_V0: +2.0% | +0.0% (lot alti) | +2.0%" in msg
    assert "  K2C4: +2.4% | +2.3% | +2.4%" in msg
