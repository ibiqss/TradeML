# Yeni veri hipotezleri — sonuçlara bakılmadan sabitlendi (2026-10-12)

Veri: `data/snapshots/newdata_20261012/` (manifest sha256'lı). Bu belge yazılırken yeni veriyle
yalnız kalite kontrolü yapıldı (satır sayısı, boşluk, NaN); hiçbir getiri/sonuç hesaplanmadı.
Durum: KEŞİF, kayıt değil. Evren yalnız BTC/ETH/SOL. Eşikler literatür-standart, aranmadı.

Ölçüm (bugünkü çerçeve): sinyal bar kapanışında bilinir; giriş sonraki açılış; H saat tut;
olay excess'i (aynı yön kaymasına göre), olay ortalaması / güne göre kümelenmiş t, gecikme
profili (0/4/12/24 bar), 500 çekilişlik rastgele zamanlama null'u; hepsi BH ile birlikte.
Geçenler bizim fonlanmış motorumuzdan da geçirilir (P1 profili, 5m stop, gerçek funding).
Pencere: veri izin verdiği kadar 2022-01 → 2026-10; ETF 2024-01 (BTC) / 2024-07 (ETH) sonrası.
Bölünme: ilk yarı / ikinci yarı aynı işaret şartı (replikasyon yerine; veri kısa).

## Erişilebilirlik (geleceğe bakma yasağı)

- Deribit DVOL, Coinbase ve Bybit saatlik barları: bar kapanışında bilinir.
- Stablecoin arzı (DefiLlama günlük, gün etiketi D): D+1 00:00 UTC'den sonra kullanılır,
  ilk karar D+1 23:00 kapanışı (bir tam gün gecikme, temkinli).
- ETF akışı (Farside, ABD işlem günü D): D+1 23:00 UTC kapanışından sonra kullanılır.

## Hipotezler

| ID | Fikir | Sinyal (sabit) | Yön | Ufuk |
|---|---|---|---|---|
| N1a | Coinbase primi = ABD spot talebi | prim = Coinbase X-USD / Binance X-USDT − 1; 24 s ortalamasının 30 günlük z'si ≥ +2 | LONG | 24, 72 |
| N1b | Prim negatif aşırılık = ABD satışı | aynı z ≤ −2 | SHORT | 24, 72 |
| N2a | IV sıçraması sonrası kapitülasyon dönüşü | DVOL 90 günlük %90 üstünde ve 24 s zirvesinden ≥ %10 aşağı (korku sönüyor) | LONG (BTC/ETH) | 72 |
| N2b | Opsiyon risk primi | DVOL − gerçekleşen 30 g vol (yıllık) 180 günlük %90 üstü (opsiyon pahalı) | LONG | 168 |
| N2c | Rehavet | aynı fark %10 altı | SHORT | 168 |
| N3a | Stablecoin likidite girişi | toplam stablecoin arzının 7 g değişimi 180 günlük %80 üstü | LONG (3 coin) | 168 |
| N3b | Likidite çıkışı | 7 g değişim %20 altı | SHORT (3 coin) | 168 |
| N4a | ETF güçlü giriş | günlük toplam akışın 60 günlük z'si ≥ +2 | LONG (BTC için BTC ETF, ETH için ETH ETF) | 72 |
| N4b | ETF güçlü çıkış | z ≤ −2 | SHORT | 72 |
| N5a | Borsalar arası kaldıraç birikimi | Bybit+Binance toplam OI 24 s değişimi z ≥ 2 ve fiyat 24 s yukarı | SHORT (fade) | 24 |
| N5b | Ayna | OI z ≥ 2 ve fiyat aşağı | LONG (fade) | 24 |
| N5c | Funding ayrışması | Bybit − Binance son funding farkının 90 g z'si ≥ 2 (Bybit tarafı kalabalık long) | SHORT | 24 |
| N5d | Ayna | z ≤ −2 | LONG | 24 |
| N6 | DVOL ile trend filtresi | yalnız long trend (TSMOM 7/14/28/56, günlük): yalnız DVOL kendi 90 g medyanının altındayken pozisyon | LONG | günlük rebalans |

N6, trend primi çalışmasının (trend_premium_20261012) aynı spesifikasyonunun DVOL filtreli
hali; karşılaştırma filtresiz yalnız-long trend ile yapılır.
