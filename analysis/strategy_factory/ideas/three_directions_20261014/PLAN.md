# Üç araştırma yönü — ön kayıt (2026-10-14, sonuçlar hesaplanmadan)

Kaynak: dış eleştiri (dinamik fiyat etkisi, dinamik çapraz varlık betası, tahmin hedefini değiştirmek). Kapı mimarisi değişmez; staged
kapı kullanılır. Veri refresh_20261011 (+ newdata/usdtusd) BTC/ETH/SOL 1 saatlik, 2022-01 → 2026-10-11; hepsi önceden incelenmiş →
sonuçlar en fazla DISCOVERED / VALIDATION etiketi, asla teyit. Araç `tools/three_directions.py`, tohum 20261014.

Ortak: karar her gün 00:00 UTC (bilinme zamanı ızgarası, combo_context_study), 24 saat tutma; muhasebe crowd_basket.daily_book ile aynı
(coin başı ağırlık × 1/3 özsermaye, ağırlık değişiminde taraf başı 10 bps + gerçek funding); stres 20 bps/taraf (40 bps gidiş-dönüş).
Seçim yalnız eğitimde (2022-03-01 → 2024-07-01): ızgarada eğitim Sharpe'ının plato ortancası (nokta + ±1 komşular). Görülmüş test
2024-07-01 → 2026-10-11. Walk-forward: her yıl (2023–2026) yalnız önceki verilerle yeniden seçim. Raporlanan: toplam/yıllık/Sharpe/DD,
günlük ortalamanın Newey-West t'si, staged discovery (eğitim, NW SE), CROWD_MA200 ile korelasyon, coin kırılımı, 20/40 bps.

## D1 — Dinamik fiyat etkisi (etki katsayısı bir durum değişkeni)
φ = saatlik delta_volume / son 720 saatin hacim medyanı (imzalı normalize akış). λ_W = saatlik log getirinin φ'ye eğimi, son W saatte
(W ∈ {72, 168, 336}); λ_pct = λ'nın son 90 gündeki yüzdeliği. F_L = son L saatin φ toplamı (L ∈ {4, 24}).
- D1a (tek başına): λ_pct ≥ üst → −işaret(F_L) (yüksek etki: akış fiyatı aşırı iter, geri döner); λ_pct ≤ alt → +işaret(F_L) (düşük etki:
  bilgili akış, devam); arası düz. (alt, üst) ∈ {(0.2, 0.8), (0.3, 0.7)}. 12 hücre. Sönümleme ve devam bacakları ayrıca raporlanır.
- D1b (CROWD koşulu, seçim yok, iki önceden sabit varyant): CROWD_MA200 yalnız λ_pct(168) ≥ 0.5 iken; yalnız < 0.5 iken. Tabanla
  Sharpe, toplam, DD ve ortalama brüt maruziyet karşılaştırılır.

## D2 — Dinamik beta artığı (ETH, SOL ~ BTC)
β_W = coin saatlik log getirisinin BTC'ninkine eğimi, son W saat (W ∈ {168, 720}); ε = r_coin − β·r_BTC; e_L = son L saatin ε toplamı
(L ∈ {24, 72}); z = e_L / e_L'nin son 90 gün std'si. |z| ≥ k (k ∈ {1.5, 2.0}) → coin ağırlığı s, BTC ağırlığı −s·β (piyasa nötr çift);
s = −işaret(z) (artık geri dönüşü). 8 hücre. Yön (geri dönüş / devam = işaret ters) eğitim platosuna göre seçilir. Maliyet iki bacakta da
uygulanır. Tanı: z'nin sonraki 24 saatlik artıkla sıra korelasyonu yıl bazında ve |Δβ (7 g)| yüksek/düşük ayrımında.

## D3 — Tahmin hedefi: sonraki 24 saatin dağılımı
Etiketler (her coin, 00:00 UTC): büyük hareket = |r_24| ≥ σ̂_24 (σ̂: son 30 g saatlik vol × √24); devam = işaret(r_24) = işaret(önceki 24h)
(yalnız |önceki 24h| ≥ 0.5 σ̂ günlerde); oynaklık = log(sonraki 24h gerçekleşen vol / σ̂).
Özellikler (sabit): rv24_rv30, rv7_rv90, dvol_pct90, funding_z, oi_24h_z, oi_72h_z, global_ls_z 24h ort., toptrader_z, taker_buy_24h,
premium_z, basis_z, ret_24h_z, ret_72h_z, tsmom, volume_z, dist_hi20, dist_lo20. Model: standartlaştırılmış lojistik (L2, C = 1) ve
oynaklık için ridge (α = 1); yıllık genişleyen walk-forward (2023–2026) + yalnız eğitimle fit edilip görülmüş testte tahmin.
Beceri: AUC, Brier beceri skoru (iklimsel ortalamaya göre), oynaklık için R²; yıl bazında.
Paraya çevirme (önceden sabit): M1 — |önceki 24h| ≥ 0.5 σ̂ günlerde P(devam) ≥ 0.55 → önceki yönü takip, ≤ 0.45 → ters, arası düz;
M2 — CROWD_MA200 ağırlığı × clip(medyan tahmin vol / tahmin vol, 0.5, 2), eğitimde tabanla aynı ortalama brüt maruziyete ölçeklenir.
Büyük hareket olasılığı opsiyonsuz yönsel paraya çevrilemez; yalnız beceri raporlanır.

## Etiket (yalnız keşif)
"Forward'a aday": staged DISCOVERED (eğitim) + walk-forward Sharpe > 0.5 + 40 bps'te pozitif + |CROWD korelasyonu| < 0.5.
