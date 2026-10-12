# Likidasyon haritası — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit 972309d7, sonuçtan önce). Araç `tools/liq_map_wf.py`; ham liq_map.json. **Geçen: 0 / 3.**

| playbook | seçilen | eğitim n / bps | test n / bps / t | q | ızgara test medyanı | zamanlama null | sonuç |
|---|---|---|---|---:|---:|---:|---|
| M1 likidite mıknatısı | (%5, |z|≥2, trend yönünde, 48h) | 222 / +78 | 242 / +40 / 1.05 | 0.22 | −11 | 0.108 | kaldı (yakın) |
| M2 süpürme ve geri alma | (1.5, 4h, trende karşı, 24h) | 383 / +4 | 393 / −48 / −2.64 | 1.00 | −12 | 0.98 | kaldı (testte negatif) |
| M3 zarardaki kalabalık + trend + akış | (0.6, 0.5, 24, 72h) | 32 / +63 | 12 / +246 / 1.29 | 0.22 | **+288** | 0.05 | kaldı (test < 20 işlem) |

Model sağlığı: ortalama short kitap payı BTC 0.46 / ETH 0.50 / SOL 0.49; zarardaki long/short payı 0.21–0.29.
M3 ızgarasının test medyanı +288 bps (K2/C4 ile aynı mekanizma ailesi), ama seçilen nokta seyrek.
