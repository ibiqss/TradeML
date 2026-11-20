# E2 ve Binance — üç kontrol — sonuç (2026-11-20)

Plan `PLAN_e2_binance.md` (commit 33d1512f, sonuçlardan önce). Araç `tools/e2_binance.py`, testler `tests/test_e2_binance.py`.
Ham `raw/e2_binance.json`, `raw/e2_binance_k1_books.csv`, `raw/e2_binance_k2_daily.csv`. Veri yerel `data/snapshots/xcoins*` (52 alt coin;
bu bilgisayardan Binance'e SSL bağlantısı kurulamıyor, indirme yapılmadı). Pencere Binance verisinin sonu 2026-10-14.

## K1 — E2 Binance fiyatı ve funding ile: **TUTUYOR**
E2 evreninden Binance verisi olan 42 coin, 2025-10-01 → 2026-10-14, 300 gün, yarılar 2026-05-20.
| aynı 42 coin | net Sharpe | brüt | yıllık | DD | P(≤0) | yarılar |
|---|---|---|---|---|---|---|
| Hyperliquid fiyatı | 1.18 | 2.08 | +20.0 % | −14.1 % | 0.19 | 0.73 / 1.55 |
| Binance fiyatı | 1.11 | 2.02 | | | 0.20 | 0.74 / 1.42 |
| **Binance fiyatı + funding** | **1.11** | 2.02 | +18.8 % | −14.2 % | 0.20 | 0.67 / 1.48 |
- Günlük getiri korelasyonu Hyperliquid ↔ Binance 0.993; mutlak fark medyanı 21 bps (saat başı hizalaması). Funding etkisi ≈ 0 (hedgeli
  defterde long ve short funding'i birbirini götürüyor).
- 1.11 ≥ 0.75 × 1.18 → plan kuralıyla "Binance'te tutuyor". Not: bu alt kümede E2 tam evrene göre zayıf (1.18 vs 1.74, 72 coin ve
  2026-11-18'e kadar): Hyperliquid'e özgü coinler (CASHCAT, LAUNCHCOIN, PUMP öncesi vb.) ve son ay dışarıda.

## K2 — Binance'in kendi verisiyle E2 benzeri (kalabalık hesap oranı − üst trader pozisyon oranı): **RED**
52 coin, gün başına medyan 29, 2022-03 → 2026-10-14.
| | seçim | yarı 1 | yarı 2 | test | P(seçim) |
|---|---|---|---|---|---|
| **x = (zc − zp)/2** | 0.83 | 0.49 | 1.08 | **−1.00** | 0.058 |
| brüt | 1.34 | 1.08 | 1.57 | −0.52 | |
| yalnız hesap oranı zc | 1.24 | 0.19 | 1.89 | −1.38 | |
| üst trader pozisyonunu takip | −1.38 | −1.03 | −1.66 | −1.30 | |
| gecikme 1 | 1.22 | 1.36 | 1.23 | −1.15 | |
| 20 bps | 0.33 | −0.10 | 0.58 | −1.48 | |
Yıllık: 2022 −1.12, 2023 0.73, 2024 1.20, 2025 0.28, 2026 −0.72. Test toplamı −21 %. G ile ρ 0.01; G + K2 testte G'yi bozuyor
(Sharpe 2.37 → 1.58, DD −13.6 → −20.4 %). Bu `weekly_xs_20261018`'deki "kesitsel göreli kalabalık 2024 ortasından sonra ters döndü"
bulgusuyla aynı: Binance'in toplu oranları altlarda 2025-11 sonrasında çalışmıyor, E2'nin Hyperliquid ölçüsü aynı dönemde çalışıyor.

## K3 — İki borsada kalabalık aynı mı? **Kısmen.**
27 ortak coin, coin başına ~329 gün. Spearman medyanı: Hyperliquid küçük notional z ↔ Binance hesap oranı z seviyede 0.26, günlük değişimde
0.13; ↔ Binance üst trader pozisyon oranı z seviyede 0.31, değişimde 0.11. Coin'e göre çok değişken (FIL 0.72, ENA 0.52 … XRP −0.02, TIA −0.11).
E2 bölüm günlerinin %61.5'inde Binance kalabalığı da aynı yönde (rastgele %50).

## Okuma
- Hyperliquid'deki para Binance'tekinden farklı bir örneklem (majörlerde OI'nin ~1/5'i), kalabalık ölçüleri zayıf ilişkili (ρ ~0.2–0.3).
  Ama fiyat aynı (ρ 0.993): Hyperliquid'den okunan sinyal Binance'te uygulanınca kazanç neredeyse aynen kalıyor (1.18 → 1.11).
- Binance'in kendi toplu verisi bu bilgiyi vermiyor (K2 testte −1.0). E2'nin değeri Hyperliquid'in hesap bazında para verisinde;
  Binance'te karşılığı yok. Uygulama: sinyal Hyperliquid arşivinden, işlem Binance'te — yalnız Binance'te listeli coinlerle.
