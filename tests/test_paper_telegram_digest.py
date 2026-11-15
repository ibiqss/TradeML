"""Paper Telegram digest (2026-11-15): the hourly paper chain sends one message per run, without repeated footers or comparison-only lines."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_paper as cp  # noqa: E402
import crowd_paper_runner as runner  # noqa: E402


def test_children_write_to_outbox_and_runner_sends_one_digest(tmp_path, monkeypatch):
    box = tmp_path / "telegram_outbox.txt"
    monkeypatch.setenv("TELEGRAM_OUTBOX", str(box))
    assert cp.telegram("TradeBOTU CROWD bacaklar | 2026-11-14 gunu bitti\nF1 esik 0.75: gun +0.50%\nPaper kayit: emir yok, anahtar yok.") is True
    assert cp.telegram("TradeBOTU K2C4 + portfoy (paper)\nKarsilastirma: CROWD-A + K2C4 toplam +1.00%\nPaper kayit: emir yok, anahtar yok.") is True
    assert cp.telegram("TradeBOTU CROWD_MA200 paper | UYARI: 2026-11-15 00:00 karari yazilamadi") is True
    monkeypatch.delenv("TELEGRAM_OUTBOX")
    sent = []
    assert runner.send_digest(box, send=lambda t: sent.append(t) or True) is True
    assert len(sent) == 1 and not box.exists()
    msg = sent[0]
    assert msg.startswith("📄 PAPER") and "▸ CROWD bacaklar" in msg and "F1 esik 0.75: gun +0.50%" in msg and "UYARI" in msg
    assert "Paper kayit" not in msg and "Karsilastirma" not in msg and "K2C4 + portfoy" not in msg  # nothing left but the header: dropped


def test_failed_digest_is_kept_for_the_next_run(tmp_path, monkeypatch):
    box = tmp_path / "telegram_outbox.txt"
    monkeypatch.setenv("TELEGRAM_OUTBOX", str(box))
    cp.telegram("TradeBOTU paper hesap boyu | 2026-11-14 gunu bitti\nF: +1.00% | +0.90% | +1.00%")
    assert runner.send_digest(box, send=lambda t: False) is False and box.exists()
    sent = []
    assert runner.send_digest(box, send=lambda t: sent.append(t) or True) is True and len(sent) == 1 and not box.exists()


def test_no_outbox_means_nothing_sent(tmp_path):
    assert runner.send_digest(tmp_path / "missing.txt", send=lambda t: 1 / 0) is None
