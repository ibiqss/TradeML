# Piyasa yapıcı gamma'sı (Deribit, kısa vadeli dahil) — ön kayıt (2026-10-18, sonuçlardan önce)

Kaynak (kullanıcı): "Fiyat bir seviyeyi kıramıyor, sonra birden fırlıyor; sebep 0DTE opsiyon hedge'i. Piyasa yapıcı hedge'i bir gün fiyatı sıkıştırır,
başka gün hareketi hızlandırır." Mekanizma: piyasa yapıcı gamma'da long ise hareketin tersine işlem yaparak hedge eder (sıkışma, ortalamaya dönüş);
gamma'da short ise hareketin yönünde hedge eder (hızlanma). Bu proje önceki opsiyon testlerinde (H1–H7) gamma'yı hiç ölçmedi.

## Ölçü (araç `tools/deribit_gex.py`, veri `data/snapshots/deribit_options_full_20261016`, BTC ve ETH)
- Varsayım (sektör standardı): taker = müşteri, maker = piyasa yapıcı. Enstrüman başına piyasa yapıcı pozisyonu = −(taker alımları − taker satışları),
  2022-01-01'den itibaren birikimli. 2022-01-01 → 01-03 arasında zaten işlem gören enstrümanlar (önceden listelenmiş, eksik envanter) dışarıda.
- Her gün 00:00 UTC: yaşayan enstrümanlar için Black-Scholes gamma (r = 0, enstrümanın son işlem IV'si, spot = son işlemin endeks fiyatı, vade 08:00 UTC).
  GEX = Σ piyasa yapıcı pozisyonu × gamma × S² × 0.01 (fiyat %1 oynayınca piyasa yapıcının alması/satması gereken $). Ayrıca GEX0 = 24 saat içinde
  dolan vadeler (Deribit günlük vadesi, 0DTE karşılığı).
- GEXN = GEX / Binance perp'in son 30 günlük medyan günlük quote hacmi; z = 90 günlük (en az 60) kayan z. Gün D'nin 00:00 değeri D'nin kararında kullanılır.

## Testler (yönler mekanizmadan, önceden sabit)
- G1 mekanizma: gelecek 24 saatin gerçekleşen oynaklığı (5m perp log getiri kareleri toplamı) için HAR regresyonu
  log RV(D) = a + b1 log RV(D−1) + b2 log RV(D−7..D−1) + c · z(GEXN). Beklenti c < 0. Newey-West (5 gecikme) t ≤ −2 → mekanizma var. BTC ve ETH ayrı ve havuz.
- G1b: gün D içi 1h getirilerin 1. gecikme otokorelasyonu üzerine c · z(GEXN); beklenti c < 0 (long gamma → dönüş).
- G2 SHORT_GAMMA_MOM: z(GEXN) ≤ −0.5 günlerinde önceki 24 saat getirisinin işareti yönünde 24 saat pozisyon, diğer günler 0.
- G3 LONG_GAMMA_FADE: z(GEXN) ≥ +0.5 günlerinde önceki 24 saat getirisinin tersine 24 saat pozisyon.
  G2/G3 kitap: BTC ve ETH perp 1/2, 00:00 karar, taker maliyet + funding (options_edge ile aynı `alt_book`).
  Kabul (options_edge ile aynı): seçim Sharpe ≥ 0.7, iki yarı > 0, son 11 ay > 0, dairesel kaydırma şans testi (500) p ≤ 0.05, 2 test üzerinde Holm ≤ 0.10.
- G4 trend kapısı: TREND_LONG (portföydeki bacak) BTC/ETH'de z(GEXN) > 0 günlerinde yarım boyut (piyasa yapıcı hareketi bastırıyor), ≤ 0 tam boyut;
  SOL BTC'nin GEX'iyle. Kabul: bacak Sharpe'ı seçimde ≥ temel + 0.05, son 11 ayda ≥ temel, yarılar temelden kötü değil.
Dönemler: seçim 2022-03 → 2025-10 (yarılar 2024-01), son 11 ay 2025-11 → 2026-10-14, son 3 ay ayrıca.

## Ek (post-hoc etiketli, sonuçları görülmüş kural): IN_LONG boğa bacağı olarak
`RESULTS_money_flow.md`'deki IN_LONG (MACRO, 72 s) kazancı betadan geliyordu; boğa bacağı için beta istenen şey. Üçlüde TREND_LONG yerine IN_LONG ve
TREND_LONG + IN_LONG ortalaması, eşit risk; rapor yalnız bilgi amaçlı (sonuç görülmüş kural → kabul edilemez, en fazla paper adayı).
