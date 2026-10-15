# Coinler arası göreli kalabalık (piyasa-nötr) — sonuç (2026-10-15)

Plan: PLAN_cross_section.md (6e6cf9a1). Araç `tools/alt_cross_section.py`; ham `alt_cross_section.json`. 16 coin, P3 oynaklığına risk eşitli.

| kural | net beta | seçim yıllık % / Sharpe / DD | 1. yarı (2022-03 → 2024-06) | 2. yarı (2024-07 → 2026-10) | son 11 ay % / Sharpe / DD | P3 korelasyon / kalan alfa t |
|---|---|---|---|---|---|---|
| XS_K3 | +0.01 | 26.9 / 0.88 / −29 | +122% | −35% | −40 / −1.80 / −52 | 0.10 / 1.52 |
| XS_K5 | +0.01 | 22.4 / 0.78 / −41 | +65% | −9% | −29 / −1.02 / −44 | 0.08 / 1.26 |
| XS_K3_BETA | 0.00 | 13.5 / 0.55 / −38 | +59% | −45% | −45 / −2.32 / −54 | 0.05 / 0.98 |

Karar: hiçbiri geçmedi. Etki 2024 ortasına kadar güçlü (göreli olarak en kalabalık-long coinler geride kaldı), sonra tersine döndü: son iki yılda
en kalabalık coinler daha iyi gitti. P3 ile korelasyonu ~0 (gerçekten farklı bir bahis) ama işareti kararsız → kullanılamaz.
