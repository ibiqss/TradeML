"""Daily Telegram digest (2026-12-07 clean 3-engine layout): concise, mobile-friendly, zero obsolete A/B/C/D/E/K2C4 noise."""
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


def fixture(tmp_path, legs_through="2026-12-06"):
    st, live = tmp_path / "paper", tmp_path / "live"
    latest = {c: dict(time="2026-12-07T00:00:00Z", z24=z, CROWD_MA200=m)
              for c, z, m in (("BTC", 1.9, -1.0), ("ETH", -0.66, 0.5), ("SOL", 1.59, -1.0))}
    w(st / "status.json", dict(latest=latest, summary=dict(CROWD_MA200=dict(days=53, total_pct=21.6, max_dd_pct=-4.1))))
    ds = [d for d in ("2026-12-04", "2026-12-05", "2026-12-06") if d <= legs_through]
    w(st / "legs/legs.json", dict(
        days=[dict(time=d + "T00:00:00Z", status="DONE", A=0.01, B=0.015, F=0.008, G=0.012) for d in ds],
        summary={k: dict(days=53, total_pct=v, max_dd_pct=-3.6) for k, v in dict(A=21.9, B=39.1, F=19.9, G=45.2).items()},
    ))
    w(st / "ext/ext.json", dict(
        days=[dict(time=d + "T00:00:00Z", status="DONE", C=0.004, D=0.012, E=0.009, H=0.020) for d in ds],
        summary={k: dict(days=53, total_pct=v, max_dd_pct=-2.7) for k, v in dict(C=10.1, D=27.7, E=32.4, H=80.4).items()},
    ))
    w(live / "status.json", dict(
        day="2026-12-07T00:00:00Z", equity=24.53, killed=False,
        coins=dict(SOL=dict(w=-1.20, tp_price=55.5, volcap=0.80)),
    ))
    w(live / "fleet/fleet.json", dict(
        now="2026-12-07T00:10:00Z", failed={},
        accounts=dict(
            F_1000=dict(equity=1273.1, total_pct=27.31, killed=False),
            G_1000=dict(equity=1192.8, total_pct=19.28, killed=False),
            H_1000=dict(equity=994.0, total_pct=-0.60, killed=False),
            H_SPK_1000=dict(equity=997.1, total_pct=-0.29, killed=False),
            H_PB15_1000=dict(equity=992.0, total_pct=-0.80, killed=False),
            H_SOL_25=dict(equity=25.10, total_pct=0.40, killed=False),
            H_SOL_SPK_25=dict(equity=25.45, total_pct=1.80, killed=False),
        ),
    ))
    return st, live


THU_3UTC = time.strptime("2026-12-07 03:00", "%Y-%m-%d %H:%M")  # Monday!
TUE_3UTC = time.strptime("2026-12-08 03:00", "%Y-%m-%d %H:%M")  # Tuesday


def test_clean_daily_message_covers_live_and_all_3_motors_without_legacy_noise(tmp_path):
    st, live = fixture(tmp_path)
    w(st / "xsm_paper/ledger.json", dict(
        now="2026-12-07T00:08:00Z", last_final_day="2026-12-06",
        books=dict(
            XSM_7D_K4=dict(days=8, equity=1.0981, max_dd=-0.1137, daily=[dict(day="2026-12-06", net=-0.01)]),
            XSM_7D_K4_SPK30=dict(days=8, equity=1.2690, max_dd=-0.0301, daily=[dict(day="2026-12-06", net=0.02)]),
            XSM_ALL7_SPK30=dict(days=13, equity=1.2527, max_dd=-0.0241, daily=[dict(day="2026-12-06", net=0.015)]),
            XSM_ALL7_SPK30_50BP=dict(days=13, equity=1.2524, max_dd=-0.0241, daily=[]),
        ),
    ))
    w(st / "xsm_paper/decisions.jsonl", json.dumps(dict(
        sub="K4_W6", date="2026-12-07", legs=dict(AAAUSDT=dict(w=0.125), BBBUSDT=dict(w=-0.125)),
    )) + "\n")
    w(st / "xsm_paper/tp_touches.jsonl", json.dumps(dict(at="2026-12-06T14:00:00Z", sym="AAAUSDT")) + "\n")
    w(st / "nl_paper/ledger.json", dict(active_decisions=0, books=dict(NL_TP50_VT20_BTC=dict(days=0, equity=1.0, max_dd=0.0))))
    w(st / "nl_paper/run_status.json", dict(now="2026-12-07T00:11:00Z", upcoming=[dict(symbol="NEWUSDT", days_left=3)]))
    w(st / "unlock_paper/ledger.json", dict(
        summary=dict(open=1, closed=0),
        books=dict(V0=dict(equity=1.0154, max_dd=0.0), V1=dict(equity=1.0137, max_dd=0.0)),
        events=[dict(sym="APT", T="2026-12-12", closed=False)],
    ))

    msg = pd.build(st, live=live, now=TUE_3UTC)
    assert msg.startswith("📊 GUNLUK OZET | 6 Ara bitti · 7 Ara karari")
    assert "🔴 CANLI (SOL · H+SPK30): 24.53$ | SHORT 1.20x · TP 55.5 · vc 0.80" in msg
    assert "25$ ayna: H_SOL 25.10$ (+0.4%) | H_SOL_SPK 25.45$ (+1.8%)" in msg
    assert "Sinyal: BTC S · ETH duz · SOL S" in msg
    assert "H_SPK 997$ (-0.3%)" in msg and "H_PB15 992$ (-0.8%)" in msg
    assert "7D_K4 (8g): +9.8% (DD -11.4%) → SPK30 +26.9% (DD -3.0%)" in msg
    assert "ALL7_SPK30 (13g): +25.3% (DD -2.4%) | 50bp stres +25.2%" in msg
    assert "TP: AAA" in msg
    assert "Aktif: 0 · Siradaki: NEW (3g)" in msg
    assert "📌 UNLOCK (1 acik, 0 kapali): V0 +1.5% (DD 0.0%) | V1 +1.4% · APT (12 Ara)" in msg
    # Zero legacy noise!
    for junk in ("XSM_SBTC", "XSM_LCAP", "F1 + K2C4", "TREND_LONG", "Hesap boyu", "G (canli)", "Hafta"):
        assert junk not in msg


def test_monday_adds_concise_active_weekly_ranking(tmp_path):
    st, live = fixture(tmp_path)
    msg = pd.build(st, live=live, now=THU_3UTC)  # 2026-12-07 is Monday
    assert "🏆 Hafta" in msg
    assert "1.H " in msg and "G " in msg and "F " in msg
    # Obsolete A/B/C/D/E excluded from weekly ranking
    assert ".A " not in msg and ".B " not in msg and ".C " not in msg


def test_sent_once_per_decision_day_and_uyari_alerts_kept(tmp_path, monkeypatch):
    st, live = fixture(tmp_path)
    box = st / "telegram_outbox.txt"
    monkeypatch.setenv("TELEGRAM_OUTBOX", str(box))
    cp.telegram("TradeBOTU CROWD bacaklar | 2026-12-06 gunu bitti\nA limit emir: gun +1.00%\nPaper kayit: emir yok, anahtar yok.")
    cp.telegram("TradeBOTU CROWD_MA200 paper | UYARI: 2026-12-07 00:00 gecikti")
    monkeypatch.delenv("TELEGRAM_OUTBOX")
    sent = []
    assert runner.send_digest(box, send=lambda t: sent.append(t) or True, state=st, live=live, now=TUE_3UTC) is True
    assert len(sent) == 1 and not box.exists() and "⚠️ Olaylar:" in sent[0] and "UYARI" in sent[0]
    assert "A limit emir" not in sent[0]
    # Idempotent second call on same day
    assert runner.send_digest(box, send=lambda t: sent.append(t) or True, state=st, live=live, now=TUE_3UTC) is None
    assert len(sent) == 1


def test_waits_for_legs_until_fallback_hour_and_retries_after_failure(tmp_path):
    st, live = fixture(tmp_path, legs_through="2026-12-05")
    box = st / "telegram_outbox.txt"
    early = time.strptime("2026-12-07 00:30", "%Y-%m-%d %H:%M")
    assert runner.send_digest(box, send=lambda t: 1 / 0, state=st, live=live, now=early) is None
    assert runner.send_digest(box, send=lambda t: False, state=st, live=live, now=THU_3UTC) is False
    assert not (st / "digest_sent.json").exists()
    sent = []
    assert runner.send_digest(box, send=lambda t: sent.append(t) or True, state=st, live=live, now=THU_3UTC) is True
    assert json.loads((st / "digest_sent.json").read_text()) == ["2026-12-07"]
