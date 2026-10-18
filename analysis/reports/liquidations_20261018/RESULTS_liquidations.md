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

## Likidasyon × kalabalık × funding birleşimleri (plan `PLAN_liquidation_combos.md`, commit 0dcd72ea; araç `tools/liquidation_combos.py`, ham `raw/liquidation_combos.json`)
Olaylar (LQ1b tetikleyici, 16 ay): long tasfiye + düşüş BTC 88 / ETH 84 / SOL 95; short tasfiye + yükseliş 78 / 69 / 78. Tutma 24 s. **Kabul: 0 / 3.**

| kural | KURMA n / bps / rastgele | TEST n / bps / rastgele | birleşik t / şans p / Holm |
|---|---|---|---|
| C1 perakende yeniden yükleniyor → devam (kalabalığa karşı) | 66 / **+55.4** / +15.4 (isabet %64) | 91 / **+36.5** / +11.9 (%55) | 1.08 / 0.07 / 0.21 |
| C2 perakende teslim oldu → dönüş | 52 / +5.1 / +21.3 | 65 / +6.8 / +7.3 | 0.38 / 0.68 / 0.68 |
| C3 sıkışma yakıtı (funding) → devam | 93 / +25.6 / −11.2 | 100 / +2.6 / −15.8 | 0.33 / 0.09 / 0.21 |
Okuma: C1 iki dönemde de pozitif ve rastgeleyi ~+25–40 bps geçiyor — tek başına kaskad dönüşünün kaybetmesinin sebebi büyük ölçüde bu: tasfiyeden sonra
perakende aynı tarafa yeniden yüklenirse hareket sürüyor (CROWD mantığıyla aynı yön: kalabalığa karşı). Ama istatistik zayıf (t 1.08, Holm 0.21) →
kabul edilmedi. C2 (teslimiyet sonrası dönüş) çalışmıyor; C3 KURMA'da var, TEST'te ~0. C1'in CROWD ile örtüşmesi (aynı yön mantığı) ayrıca ölçülmedi.
