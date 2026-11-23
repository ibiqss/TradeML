# XSM parametre sağlamlığı + H + 0.5 × XSM Monte Carlo — sonuç (2026-11-23)

Plan: [PLAN_xsm_robust.md](PLAN_xsm_robust.md) (commit 49badcd3, sonuçlardan önce; DATA_SEEN). Araç `tools/xsm_robust.py`
(ağırlıklar `build_xs_momentum_weights`'in numpy kopyası, çalışma anında iki yapıda birebir eşit doğrulandı); test `tests/test_xsm_robust.py` (2/2).
Ham: `raw/xsm_robust.json`, `raw/grid_daily.parquet` (147 yapı günlük net, tahakkuk günü). Defter: `XSM_GRID_PBO`.

## Hüküm: XSM_7D_K4 seçimi aşırı uyumlu — 1 / 3 test geçti → kural gereği **XSM sıfır ağırlıkla izlenir**

| test (önceden sabit) | sonuç | eşik | |
|---|---|---|---|
| PBO (CSCV, 147 yapı) | **0.70** | ≤ 0.25 | KALDI |
| Plato: 7D_K4'ün 7 dengeleme günü medyanı | **0.79** | ≥ 1.0 | KALDI |
| Plato: 7D Pazar k ∈ {3..6} medyanı | 1.18 | ≥ 1.0 | geçti |
| DSR (N = 168 deneme) | 0.909 | ≥ 0.90 | geçti (sınırda) |

PBO > 0.50 → planın kuralı: **XSM_ZERO_WEIGHT_WATCH** (paper'da kayıt, portföy ağırlığı 0; 1.0'a geçiş kapalı).

## Ne buldu
- **Aile çalışıyor, seçilen nokta şanslı.** 147 yapının hepsi Sharpe > 0 (medyan 0.84, %10–%90 aralığı 0.44–1.27). Ama 7D_K4_Pazar 147 içinde
  **2. sırada** (1.45). Momentum kenarı gerçek görünüyor; 1.45 ise üst kuyruk.
- **Dengeleme günü en büyük kırılganlık.** Aynı kural (7D, k = 4) gün değişince: Pzt 1.04 · Sal 0.71 · Çar **0.19** · Per 0.60 · Cum 1.01 ·
  Cmt 0.79 · **Paz 1.45**. Haftanın gününün ekonomik bir nedeni yok → bu fark gürültü.
- **Walk-forward (betimleyici):** her yıl başında o güne kadarki en iyi yapıyı seçmek 2023–2026'da Sharpe **0.67** verdi (sabit 7D_K4: 1.76).
  Seçimler 14D_K3_Çar, 14D_K4_Çar, 7_21_K5_Per, 14D_K3_Sal — her yıl başka bir yapı. CPCV yol Sharpe'ları medyan 0.47 (−0.28 … 1.01).
- **Topluluk (betimleyici, sonradan bakıldı):** 147 yapının eşit ortalaması Sharpe 1.19, DD −%44.6; yıllık −0.86 / 0.05 / 1.62 / 2.50 / 1.64.
  Yani kenar 2024'ten beri var, 2022–2023'te yok. H + 0.5 × topluluk: Sharpe **2.41**, DD −%21.2 (H yalnız 2.15 / −%18; H + 0.5 × 7D_K4 2.50 / −%24.9).

## Monte Carlo (H + 0.5 × XSM_STOP50, ortak durağan blok bootstrap, 14 gün, 10 000 yol)

| ufuk / senaryo | P(portföy < 0) | portföy %5 / %50 | portföy DD %99 | XSM kolu P(< 0) | XSM kolu DD %99 |
|---|---|---|---|---|---|
| 91 g, gerçek ort. | 0.10 | −7 / +31 | −27 | 0.26 | −24 |
| 91 g, sıfır ort. | 0.24 | −17 / +17 | −33 | 0.55 | −30 |
| 182 g, gerçek ort. | 0.03 | +6 / +73 | −33 | 0.17 | −30 |
| 182 g, yarı ort. | 0.07 | −5 / +55 | −37 | 0.35 | −35 |
| 182 g, sıfır ort. | 0.14 | −15 / +39 | −40 | 0.56 | −41 |

- **Paper Sharpe ile karar veremez:** XSM için Sharpe > 0'a %95 güven `min_trl` = **407 gün**; portföy için 117 gün.
  26 haftada XSM kolunun negatif çıkma olasılığı gerçek kenarla %17, sıfır kenarla %56 — çakışıyor.
- **Durdurma eşikleri (önceden yazılan yöntemle):** XSM kolu düşüşü **−%30**, portföy alarmı **−%35**.
- **Şok:** tek short bacak gün içinde 4 kat → STOP50 + p90 kayma: portföyde **−3.3 puan**; stopsuz −18.8 puan.

## Karar
- XSM_7D_K4 **portföye ağırlıkla girmez**; paper'da sıfır ağırlıkla kaydedilir. H paper'ı aynen sürer.
- Topluluk sürümü (7 dengeleme günü × k aralığı) sonradan bakılmış bir fikirdir; kabul edilemez. Ancak dengeleme-günü şansını yapısal olarak
  ortadan kaldırdığı için paper'da **yan yana, sıfır ağırlıkla** kaydedilmesi önerilir; karar ileri veriyle (yeni ön kayıtla) verilir.
