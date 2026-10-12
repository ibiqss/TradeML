# Çoklu zaman dilimi sıkışan kalabalık — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit 6dc0958e, sonuçtan önce). Araç `tools/mtf_trap_wf.py`; ham mtf_trap.json. **Geçen: 0 / 3.**

| playbook | seçilen | eğitim n / bps | test n / bps / t | ızgara test medyanı | zamanlama null | sonuç |
|---|---|---|---|---:|---:|---|
| F1 hızlı C4 (4h trend, 18h) | uygun nokta yok | | | −68 | | kaldı |
| F2 hızlı K2 (4h trend, 18h) | (0.5, 0, 12, 24h) | 38 / +65 | 49 / −35 / −0.91 | −12 | 0.68 | kaldı |
| F3 günlük trend + 4h geri çekilme bitişi | (0.5, 0, 6, 168h) | 52 / +90 | 62 / +36 / 0.32 | −29 | 0.28 | kaldı |

Mekanizma hızlı ölçekte (4h trend, 18h karşı hareket, 2h tetik) tutmuyor; K2/C4'ün çalıştığı ölçek günlük trend / 72h karşı hareket.
