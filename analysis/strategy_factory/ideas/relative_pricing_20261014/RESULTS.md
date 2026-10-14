# Göreli fiyatlama — sonuçlar (2026-10-14; görülmüş tarih, betimleyici)

Plan: PLAN.md (commit 0f6c39d0). Araç `tools/relative_pricing.py`; ham `relative_pricing.json`.
Plandan tek sapma: çakışmayan dönemler takvim ayı başı değil, ilk geçerli günden itibaren ardışık 30 günlük adımlar (57 dönem, 2022-01-29 → 2026-09-12).

## R1 — Oynaklık risk primi (sentetik kısa varyans swap, vega nosyoneli 1; ücret/hedge/teminat yok)
| | BTC | ETH |
|---|---|---|
| çakışmayan 30 g, ort. kâr (vol puanı) | +5.85 (medyan +7.45) | +3.00 (medyan +6.47) |
| ort. IV − RV_ileri | +7.3 | +4.8 |
| pozitif dönem | %75 | %67 |
| Sharpe (yıllık, 12 dönem) | 1.99 | 0.65 |
| günlük çakışan seri NW t (30 gecikme) | 4.25 | 1.38 |
| en kötü dönem | −24.6 (2022-04 → Luna) | −43.2 (2022-04), −39.6 (2022-05) |

- Yıl kırılımı BTC: 2022 +9.4, 2023 +8.2, 2024 +5.7, 2025 +2.8, 2026 +2.3 (Sharpe 2.1 → 1.0). Prim **her yıl pozitif ama belirgin şekilde daralıyor**.
- ETH: 2024 +1.0, 2025 −2.2 (Sharpe −0.5), 2026 +4.8. İstatistiksel olarak sıfırdan ayrışmıyor.
- Ön kayıtlı kural (yalnız IV > RV_geçmiş iken sat): BTC 6.52 / Sharpe 2.20 (koşulsuz 5.85 / 1.99), günlük NW t 3.93; ETH 2.74 / 0.61
  (koşulsuz 3.00 / 0.65). **Kural anlamlı bir şey eklemiyor.**
- Koşullu (betimleyici, seçilmez): IV yüzdeliği orta üçte birlik iki coinde de en iyi (BTC +10.3, ETH +7.6); düşük IV döneminde prim zayıf
  (BTC +2.4, ETH +0.3). Önceki ay yükseliş/düşüş BTC'de fark yaratmıyor.
- Okuma: BTC'de klasik oynaklık risk primi bu veride açıkça var (kuyruk riskiyle birlikte). Ancak (a) mid-DVOL üzerinden ölçüldü; gerçek opsiyon
  alış-satış farkı, Deribit ücretleri, delta hedge ve vega teminatı vol puanı cinsinden 1–3 puan götürebilir, son iki yılın 2–3 puanlık primi
  bunun içinde eriyebilir; (b) Binance perp araç evreninin dışında (opsiyon altyapısı gerekir). Uygulanabilir backtest değil.

## R2 — Vade yapısı bazı (BTC coin-M çeyreklikler, 10 kontrat, 1750 günlük gözlem)
- S1: gerçekleşen funding = 1.65 + 0.662 × baz (kontrat kümeli SE 1.34 / 0.134). Eğim 1'den ~2.5 SE düşük (10 küme, zayıf). Ortalama baz %8.78,
  gerçekleşen funding %7.46 → baz funding'i yıllık **yalnız ~1.3 puan** fazla fiyatlıyor.
- S2 (çeyreklik short + perp long, vadeye 60 gün kala, 30 bps): 10 girişte ort. **−1.23 %/yıl**, 5/10 pozitif. Ön kayıtlı kural
  (baz − son 30 g funding ≥ 2 puan): 6 giriş, ort. +0.81 %/yıl, 3/6 pozitif. 60 bps streste daha kötü. **Kenar yok.**
- S3 (cash-and-carry, 30 bps): kilitli ort. %6.06 (aralık −0.04 … 9.9); USD risksiz %4.5 varsayımına göre +1.6 puan. Baz yıllar içinde çöküyor
  (yıllık ort. 2024 %12.7 → 2025 %7.0 → 2026 %2.5); son kontrat (2026-06) maliyet sonrası ~0 → şu an risksiz faizin altında.
- Okuma: çeyreklik bazı perp funding'in makul bir tahmincisi; iki ürün arasında maliyeti aşan sistematik yanlış fiyatlama yok. Carry primi
  2024 boğasındaki kaldıraç talebiyle geldi ve kayboldu.

## Sonuç
- R1 BTC: gerçek ve istikrarlı işaretli bir prim (t ≈ 4), ama daralıyor ve araç evrenimiz dışında; gerçek kotasyon ve ücretlerle ölçülmeden aday değil.
- R1 ETH, R2 S2, R2 S3: maliyet sonrası kenar yok.
