# Gerçek likidasyon verisiyle zorunlu akış testleri — sonuç (2026-10-18)

Plan: `PLAN_liquidations.md` (9e29640a; ek LQ1b 9bc84d83). Araç `tools/liquidations_edge.py`; ham `raw/liquidations_edge.json`.
Veri: cryptohftdata Binance USD-M likidasyonları 2025-06-28 → 2026-10-14 (33.990 saatlik dosya, 354 saat sitede yok); toplam tasfiye BTC long 6.19 G $ /
short 5.52 G $, ETH 6.33 / 5.49, SOL 1.55 / 1.13. KURMA 2025-06-28 → 2026-02-28, TEST 2026-03-01 → 2026-10-14. **Kabul: 0.**

| test | KURMA | TEST | sonuç |
|---|---|---|---|
| LQ1 kaskad dönüşü (log z ≥ 3 + 1.5σ) | 2 işlem | 0 işlem | yetersiz örnek (eşik fiilen ulaşılamaz; BTC en yüksek z 2.96) |
| **LQ1b** (tasfiye > 30 günlük %99 + 1.5σ), 24 s | 152 işlem, **−19.6 bps** (rastgele −9.1, p 0.66) | 173 işlem, **−29.9 bps** (rastgele −14.9, p 0.79) | red |
| LQ1b, 4 s (rapor) | 186, −28.0 bps (p 0.97) | 237, +5.7 bps (rastgele −12.5, p 0.003) | dönemler tutarsız |
| LQ2 CROWD-F1 likidasyon katmanı, Sharpe | 1.29 vs F1 1.00 | 1.89 vs F1 2.00 | red |
| LQ3 K2C4 en kötü günler (31 işlem, 98 pozisyon günü) | en kötü 5 günde kendi tarafımızdaki tasfiye z medyanı 1.64, diğer günler 1.43; z ≥ 3 hiç yok | | erken uyarı yok |

Okuma: gerçek likidasyon verisiyle de "kaskad sonrası dönüş" 2025–26'da çalışmıyor; 24 saatte aynı aydaki rastgele girişten kötü. Bu, daha önce OI düşüşüyle
tahmin edilen tasfiye sonrası dönüşün 2024'ten sonra sönmesiyle (money_flow OUT_FLUSH) tutarlı. 4 saatlik TEST'teki +5.7 bps (p 0.003) KURMA'da −28
olduğu için tek dönem gürültüsü sayıldı. CROWD'a likidasyon katmanı ve K2C4 için uyarı da değer katmıyor.
