# Üç araştırma yönü — sonuçlar (2026-10-14; görülmüş tarih, yalnız keşif)

Plan: PLAN.md (commit 73324fb5, sonuçlardan önce). Araç `tools/three_directions.py`; ham `three_directions.json`.
Eğitim 2022-03 → 2024-07 (seçim), görülmüş test 2024-07 → 2026-10, walk-forward yıllık yeniden seçim. 20 bps (40 bps stres) + funding.

## D1 — Dinamik fiyat etkisi: tek başına strateji olarak REDDEDİLDİ
- Eğitim platosu negatif (Sharpe −0.19); seçilen (W 336, L 24, 0.2/0.8): eğitim −%22.7 / Sharpe −0.07 / DD −%58; görülmüş test +%49.5 / 0.78;
  tam +%15.6 / 0.26; 40 bps'te tam −%47. Staged: ECONOMICALLY_UNVIABLE. Yıllar: 2022 −36, 2023 +54, 2024 −22, 2025 +6, 2026 +41 → rejim gürültüsü.
- Bacaklar: yüksek etkide geri dönüş (fade) iki dönemde de negatif; düşük etkide devam (follow) eğitimde ~0 (0.08), testte 1.43 — sonradan bakış,
  seçilmedi, kanıt değil.
- D1b (CROWD koşulu): CROWD yalnız düşük etkide Sharpe 1.32 (maruziyet 0.29), yalnız yüksek etkide 0.63 (0.23); taban 1.42 (0.51).
  CROWD'un kazancı ağırlıkla düşük etki rejiminde; ama koşullamak tabanı iyileştirmiyor.

## D2 — Dinamik beta artığı (ETH, SOL ~ BTC): REDDEDİLDİ
- Artık geri dönüşü eğitimde açıkça negatif (plato −1.15); devam yönü seçildi (W 720, L 72, k 2): eğitim +%21 / 0.60, görülmüş test −%12 / −0.87,
  walk-forward −%8.7 / −0.23; ızgaranın görülmüş testte pozitif payı %0. Sıra IC'si (z → sonraki 24 saatlik artık) her yıl −0.13 … +0.02;
  beta kararsızlığına göre ayrım bir şey değiştirmiyor. Sabit hedge çiftlerinin önceki sonucuyla tutarlı: bu üç varlıkta artık öngörülebilir değil.

## D3 — Tahmin hedefi (sonraki 24 saatin dağılımı)
Panel 2023-01 → 2026-10 (top-trader özelliği 2023'te başlıyor; walk-forward 2024–2026).
| hedef | walk-forward AUC / Brier beceri | eğitimle fit, görülmüş test |
|---|---|---|
| büyük hareket (|r24| ≥ σ̂) | 0.563 / +0.009 | 0.552 / −0.009 |
| devam mı geri dönüş mü | 0.514 / −0.032 | 0.515 / −0.045 |
| oynaklık (log oran) R² | 0.143 | 0.123 |
- Yön dağılımı (devam/geri dönüş) öngörülemiyor; büyük hareket olasılığında küçük ama tutarlı bir sıralama becerisi var (AUC ~0.56, kalibrasyon kazancı ~0);
  oynaklık gerçekten tahmin edilebiliyor (R² 0.12–0.17, her yıl).
- M1 (devam/ters tahminiyle işlem): tam −%47 / −0.53; 40 bps'te −%68 → REDDEDİLDİ.
- M2 (CROWD_MA200'ü tahmin edilen oynaklıkla boyutlamak, eğitimde aynı brüt maruziyete ölçekli, çarpan 0.98):
  | | eğitim | görülmüş test | tam |
  |---|---|---|---|
  | CROWD_MA200 taban | +%325 / 1.89 / DD −18.0 | +%65 / 0.86 / −25.3 | +%602 / 1.42 / −25.3 |
  | oynaklıkla boyutlanmış | +%335 / 1.92 / −17.7 | +%89 / 1.03 / −25.7 | +%723 / 1.50 / −25.7 |
  Tek olumlu sonuç: aynı maruziyetle Sharpe 1.42 → 1.50, getiri +%602 → +%723, DD değişmiyor. Yeni alpha değil, CROWD'un risk boyutlaması;
  önceki ters-oynaklık bulgusuyla tutarlı. Görülmüş veride; CROWD'un kendi seçim penceresiyle çakışıyor.

## Özet
Üç yönden hiçbiri bağımsız maliyet sonrası alpha üretmedi. Değer taşıyan tek bulgu: oynaklık tahmin edilebilir ve CROWD'un boyutlamasını
biraz iyileştiriyor (Sharpe +0.08). Bu bir forward kilit varyantı olabilir; mevcut CROWD forward kuralının yerine geçemez (o dondurulmuş).
