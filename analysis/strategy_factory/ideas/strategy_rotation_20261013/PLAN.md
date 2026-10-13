# Strateji kütüphanesi + rotasyon (factor momentum) — plan (2026-10-13, sonuç hesaplanmadan)

Kullanıcı isteği: her dönemde iyi olmak zorunda olmayan, şu anki piyasada (ör. son 11 ay) çalışan ve daha kârlı işler.
Doğru hali: son dönemde iyi çalışan stratejilere aylık rotasyon; her ayın seçimi yalnız o aydan önceki veriyle yapılır
(walk-forward, doğal olarak örneklem dışı). Keşif seviyesi.

## Kütüphane (günlük net getiri akışları; BTC/ETH/SOL eşit ağırlık; 20 bps gidiş-dönüş + funding dahil)
- A: `tools/indicator_sweep.py`'deki 18 kural × 1h/4h/1d × {LONG bacak, SHORT bacak, L/S} = 162 akış (coin başına 1x notional).
- B: `tools/regime_matrix_study.py` arketipleri: TREND, TREND_LONG, MEAN_REV, BREAKOUT, CARRY (%15 vol hedefli).
- C: Tek bakış TSMOM 7/14/28/56 gün × {L/S, yalnız long, yalnız short} = 12 akış (günlük, coin başına %15 vol hedefi).
- D: K2 (72h), K2 (168h), C4 (72h): `tools/k2c4_core` kararları + yürütme, işlem başı 1x notional / coin sayısı, günlük MTM.
Araç: `tools/strategy_library.py` → `analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet`.

## Rotasyon (`tools/strategy_rotation.py`)
Her ayın ilk günü: her akışın son N ayındaki günlük net Sharpe'ı (en az N·20 gözlem) → en yüksek K akış seçilir; her biri son 60 günlük
oynaklığıyla yıllık %15'e ölçeklenir (en çok 3x), K akış eşit ağırlık; bir ay tutulur. Akışa giriş/çıkışta ölçek × 10 bps geçiş maliyeti.
Izgara (hepsi raporlanır, seçim yok): N ∈ {3, 6, 12} ay × K ∈ {3, 5, 10}. **Ana kural: N = 6, K = 5.**
Değerlendirme: 2023-01-01 → 2026-10-11 (ilk seçim 2023-01; 12 aylık geçmiş için 2022'den başlar). Ayrıca son 11 ay
(2025-11-01 → 2026-10-11) ayrı raporlanır.

## Raporlanacaklar
- Her ızgara noktası: yıllık %, Sharpe, maks DD, yıllar, son 11 ay; seçilen akışların aylık listesi (ana kural).
- Strateji momentumu var mı: her ay akışların son N ay Sharpe sırası ile sonraki ay getirisi arasındaki sıra korelasyonu (aylık IC
  ortalaması ve t).
- Karşılaştırma: tüm akışlar eşit risk, TREND_LONG, al-tut 1x.
- Null (ana kural): her ay rastgele K akış seçimi, aynı ölçekleme ve maliyet, 1000 çekiliş (seed 20261013); gerçek toplam getiriye
  ulaşan pay.
Önceden sabit okuma: ana kuralın OOS Sharpe'ı eşit-risk tüm akışlardan yüksek VE null payı ≤ 0.10 VE aylık IC ortalaması > 0 ise
"rotasyon bilgi taşıyor"; değilse taşımıyor.
