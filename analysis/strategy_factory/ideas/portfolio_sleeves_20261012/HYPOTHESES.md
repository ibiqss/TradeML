# Portföy kolları — önceden sabitlenen hipotezler (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi (kayıtlı deney değil). Araç: `tools/portfolio_sleeves_study.py`; tanımlar `tools/regime_matrix_study.py`
(commit 5579a4ac) ile birebir: günlük kapanış, karar t kapanışında, getiri t+1; coin başına %15 vol hedefi, maks 2x,
10 bps/taraf, gerçek funding; 3 coin eşit ağırlık.

Pencereler: W0 2022-03-01 → 2022-12-31, W1 2023-01-01 → 2024-12-31, W2 2025-01-01 → 2026-10-11, tam = W0..W2.

## P1 — Trend-long + stablecoin likidite kapısı
- Kapı: likidite rejimi CONTRACTING iken (toplam stablecoin arzının 30 g büyümesi, son 365 g içinde alt üçte bir;
  D günü değeri D+1 kapanışından itibaren) TREND_LONG pozisyonu 0. Diğer günler değişmez.
- Karşılaştırma: kapısız TREND_LONG.
- Geçme şartları (hepsi):
  1. Sharpe(kapılı) > Sharpe(kapısız) W0, W1 ve W2'nin üçünde de.
  2. Tam pencere maks DD(kapılı) ≤ maks DD(kapısız) (mutlak değer).
  3. Gecikme: kapıyı 7 gün geciktirince de tam pencere Sharpe kapısızdan yüksek (yavaş rejim, tam zamanlamaya bağlı olmamalı).
  4. Random null: aynı kapalı-gün payıyla, 30 günlük bloklar halinde rastgele kapı, 1000 çekiliş (seed 20261012);
     kapılı tam pencere Sharpe'ı null'un %90'lık dilimini aşmalı.

## P2 — Carry, funding eşiği ve histerezis
- Aç: son 7 g funding toplamı yıllık ≥ %5; kapat: son 7 g toplamı < 0; arada önceki durum korunur.
- Karşılaştırma: temel CARRY (7 g toplam > 0 iken açık).
- Geçme şartı: tam pencere net getirisi daha yüksek VE W2 net getirisi daha yüksek.

## P3 — İki kollu portföy (betimleyici, geçme şartı yok)
- %50 sermaye trend kolu (P1 geçerse kapılı, yoksa kapısız TREND_LONG) + %50 carry kolu (P2 geçerse eşikli, yoksa temel).
- Raporlanır: yıllık getiri, Sharpe, maks DD, yıllık kırılım, iki kolun korelasyonu; TREND_LONG tek başına ve al-tut ile.

Not: carry spot bacağı ister; bizim motor yalnız perp. Motor adımı yalnız trend kolu içindir.
