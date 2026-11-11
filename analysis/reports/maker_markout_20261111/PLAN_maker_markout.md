# Plan — gün içi maker fizibilitesi: pasif dolumların markout'u (2026-11-11; sonuçlardan önce yazıldı)

**Soru.** Binance USDⓈ-M perp'te (BTC, ETH, SOL) limit emirle pasif tarafta dolmak, sonraki fiyat hareketine göre maker ücretini karşılayacak kadar kazandırıyor mu? Karşılamıyorsa gün içi maker simülatörü yazılmaz.

**Mekanizma.** Maker spread'in yarısını kazanır, ama bilgili taker'lar ona ters seçimle kaybettirir. Markout = dolum fiyatından h süre sonraki fiyata, maker yönünde getiri. Ortalama markout ücretin altındaysa sıradan bir maker zarar eder.

**Veri.** `data.binance.vision/data/futures/um/daily/aggTrades/{SYMBOL}/`, BTCUSDT / ETHUSDT / SOLUSDT, 12 gün (her ay bir gün, tohum 20261111, sonuçtan önce seçildi): 2025-11-30, 2025-12-16, 2026-01-07, 2026-02-28, 2026-03-28, 2026-04-26, 2026-05-03, 2026-06-21, 2026-07-02, 2026-08-02, 2026-09-24, 2026-10-12. Dosyalar CHECKSUM ile doğrulanır, `data/snapshots/binance_aggtrades_20261111/` altına kaydedilir.

## Ölçüm
Her aggTrade bir taker emrinin pasif emirleri vurduğu fiyattır. `is_buyer_maker` doğruysa pasif taraf alıcıdır.
- Referans fiyat: t + h anına kadar son işlem fiyatı, h = 1 s, 10 s, 60 s.
- Pasif alış markout'u = (P(t+h) − p) / p; pasif satış = (p − P(t+h)) / p. Notional ağırlıklı ortalama, bps.
- **A (ortalama dolum):** tüm aggTrade'ler. Kuyruğun önündeki ortalama maker.
- **B (fiyat içinden geçen dolum):** yalnız sonraki 1 saniyede fiyatın p'nin ötesine (pasif alışta altına, satışta üstüne) geçtiği dolumlar. Kuyruğun sonunda bekleyen küçük bir hesabın gerçekçi, ters seçimi yüksek durumu.
- Gün başına değerler, coin başına 12 günün ortalaması ve günler arası t.

## Karar (önceden sabit)
Maker ücreti 1.8 bps (USDT + BNB). **FİZİBİL**, hepsi birden:
1. En az 2 coinde A'nın 10 s ve 60 s markout'u > 1.8 bps.
2. Aynı coinlerde B'nin 10 s markout'u > 0.
3. Bu coinlerde 12 günün en az 9'unda A (10 s) > 1.8 bps.

Aksi **FİZİBİL DEĞİL**: gün içi maker simülatörü yazılmaz. FİZİBİL çıkarsa sıradaki adım, kuyruk sırası ve envanter riski olan bir simülatör planıdır; bu test tek başına strateji kabulü değildir.

Araç `tools/maker_markout.py`, testler `tests/test_maker_markout.py`.
