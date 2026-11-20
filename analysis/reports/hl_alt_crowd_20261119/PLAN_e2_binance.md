# E2 ve Binance — üç kontrol (PLAN, 2026-11-20)

Sonuçlardan önce yazıldı ve commit edildi. Kullanıcı sorusu: Hyperliquid'deki para Binance'teki para değil; E2 Binance'te işlem yapınca
tutar mı, Binance'in kendi verisiyle aynı şey yapılabilir mi, iki borsadaki kalabalık aynı mı?
Araç `tools/e2_binance.py`, testler `tests/test_e2_binance.py`. Çıktı `raw/e2_binance.json` + `RESULTS_e2_binance.md`.

## Veri (yerel, indirme yok — bu bilgisayardan Binance'e SSL bağlantısı kurulamıyor)
`data/snapshots/xcoins*_2026101*/` : USDT-M saatlik mum (timestamp = açılış), funding (8 saatlik), metrics 5 dk (hesap oranı, üst trader
hesap / pozisyon oranı, OI). Coin başına bitişi en geç olan dosya kullanılır. ~50 coin, BTC / ETH / SOL hariç; çoğu 2026-10-14'e kadar.
Binance fiyatı t anında = t'yi içeren saatin değil, t'ye en yakın saat başındaki mumun açılışı.

## K1 — E2 Binance fiyat + funding ile (betimleyici kıyas, karar değil)
- E2 kuralı birebir (`hl_alt_episodes`: Hyperliquid küçük notional z, |z| ≥ 1 gir / < 0.5 çık, gecikme 2, eşit ağırlıklı hedge, 10 bps).
- Evren: E2 evreni ∩ yerel Binance verisi olan coinler. Pencere: 2026-10-14'e kadar.
- Üç satır, aynı coin alt kümesinde: (a) Hyperliquid fiyatı, funding yok; (b) Binance fiyatı, funding yok; (c) Binance fiyatı + Binance funding
  (long pozitif funding öder). Getiri iki ardışık Hyperliquid görüntü zamanı arasında Binance fiyatıyla.
- Okuma: (c) net Sharpe > 0 ve (a)'nın en az 0.75 katıysa "Binance'te tutuyor", değilse "tutmuyor".

## K2 — Binance'in kendi verisiyle E2 benzeri (karar testi)
- Mekanizma: kalabalık (hesap sayısı) bir yöne yığılırken büyük paranın (üst trader pozisyon oranı) aynı yöne gitmemesi.
- Günlük değer (D 00:00 kararında bilinen): son 24 saatin ortalaması, log oran. zc = z(log count_long_short_ratio), zp = z(log
  sum_toptrader_long_short_ratio), pencere önceki 90 gün (en az 30). **Skor x = (zc − zp) / 2**; yüksek = kalabalık long, büyük para değil.
- E2 bölüm kuralı ve hedge aynen (|x| ≥ 1 gir, < 0.5 çık, yön −işaret(x), ±1 / max(n, 10), eşit ağırlıklı sepetle hedge); gecikme 0
  (D 00:00'da gir, D+1 00:00'da çık), Binance fiyatı + funding, 10 bps.
- Evren: o gün verisi olan coin, son 30 günün medyan OI değeri ≥ 5 M USD, ≥ 60 gün geçmiş; gün başına en az 10 coin.
- Dönemler (protokol): seçim 2022-03 → 2025-10 (yarılar 2024-01), test 2025-11 → 2026-10-14.
- **PAPER-İZLEME:** seçim net Sharpe > 0, iki yarı > 0, test > 0, seçimde 10 günlük blok bootstrap P(Sharpe ≤ 0) ≤ 0.10. Aksi RED.
- Betimleyici: yalnız zc (Binance F1 ölçüsü kesitte, bölüm kuralıyla) ve yalnız −zp; gecikme 1; 20 bps; G ile korelasyon ve
  G + K2 üstüne (ham getiri, DD) 2026-10-14'e kadar.

## K3 — İki borsada kalabalık aynı mı? (betimleyici)
- Ortak coinlerde günlük: Hyperliquid küçük notional payı z (zE) ile Binance zc ve zp; seviye ve 1 günlük değişim; Spearman, coin
  başına ve havuzlanmış. Aynı günün değerleri (zaman hizası: Hyperliquid görüntü günü = Binance günü).
- Ayrıca E2 bölüm günlerinde Binance kalabalığı aynı yönde mi (pay).
