# K2 + C4 bizim motorda (2026-10-12, keşif, kanıt değil)

Araç `tools/k2_c4_engine_run.py`; ham k2_c4_engine.json. run_economic_engine (P1 profili + SCREEN_PROFILE): 10 000 USDT cüzdan (her taraf ayrı),
400 × 5 = 2 000 USDT pozisyon, 5+5 bps, gerçek funding, 5m mark stop modeli. Motorda giriş başına yapısal stop yok: sabit stop =
eğitim girişlerinin medyan yapısal stop mesafesi (K2 2.96%, C4 3.07%). K2 168 saat, C4 72 saat tutma.

| set | pencere | işlem | net USDT | net bps/işlem | kazanma | maks DD % | stop payı | funding USDT | yıllar (USDT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| K2_SHORT | A | 28 | 1388.3 | 247.9 | 0.5 | 4.07 | 0.5 | 16.3 | {'2023': -55.4, '2024': 699.4, '2025': 22.3, '2026': 722.1} |
| K2_SHORT | B | 24 | 3341.6 | 696.2 | 0.417 | 7.9 | 0.542 | -294.1 | {'2022': 3868.3, '2023': -526.7} |
| C4_SHORT | A | 24 | 441.8 | 92.0 | 0.5 | 4.83 | 0.458 | 1.3 | {'2023': 5.7, '2024': -185.0, '2025': 643.9, '2026': -22.8} |
| C4_SHORT | B | 14 | -577.2 | -206.1 | 0.214 | 12.6 | 0.714 | 0.1 | {'2022': -70.0, '2023': -507.2} |
| C4_LONG | A | 17 | 637.9 | 187.6 | 0.471 | 6.07 | 0.412 | -29.3 | {'2023': 695.4, '2024': -397.2, '2025': 290.0, '2026': 49.7} |
| C4_LONG | B | 0 | 0.0 |  |  |  |  |  |  |

A = 2023-09 → 2026-10 gerçek mark; B = 2022-01 → 2023-09 mark yerine işlem fiyatı.
Stop duyarlılığı (%2 ve %10) ham dosyada: K2 A %2 +1 164 / %10 +1 953; C4 LONG A %2 +674 / %10 +1 016; C4 SHORT B her stopta negatif.
