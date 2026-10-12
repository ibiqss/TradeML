# Piyasa yapısı / seviyeler — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit daacf5ab, sonuçtan önce). Araç `tools/levels_wf.py`; ham levels.json. **Geçen: 0 / 4.**

| playbook | seçilen | eğitim n / bps | test n / bps / t | q | ızgara test medyanı | zamanlama null | sonuç |
|---|---|---|---|---:|---:|---:|---|
| V1 trendde AVWAP testi | (δ %0.5, L 60 g, OI 24h z ≤ 0, 168h) | 42 / +181 | 60 / +103 / 0.99 | 0.42 | +31 | 0.078 | kaldı (q) |
| V2 range'de başarısız müzayede | (N 30, W 4, 0.5, 24h) | 31 / +17 | 22 / −6 / −0.15 | 0.56 | +3 | 0.48 | kaldı |
| V3 trendde kabul gören value kırılımı | (N 30, A 2, OI z ≥ 1, 72h) | 106 / +166 | 79 / +76 / 0.80 | 0.42 | +35 | 0.078 | kaldı (q) |
| V4 haftalık seviye süpürmesi | (W 6, 1, trendle, 24h) | 31 / +5 | 19 / +7 / 0.15 | 0.56 | +7 | 0.42 | kaldı |

Trend ailesi seviye playbook'ları (V1, V3) testte pozitif ve null'u geçiyor ama istatistiksel güç yetmiyor; range/süpürme (V2, V4) ~0.
