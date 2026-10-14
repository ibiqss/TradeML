# Opsiyon risk primi koşulları ve opsiyon akışı bilgisi — ön kayıt (2026-10-14, sonuçlar hesaplanmadan)

Kaynak: dış eleştiri ("Deribit opsiyon işlemleri kullanılmamış bilgi katmanı; prim hangi koşullarda kuyruk riskini karşılıyor; akış perp'e ek bilgi
taşıyor mu"). Daha önce yapılanlar: agent_newtypes_20261013 (skew z, put/call hacmi z → günlük yön kuralı; testte kaybetti), agent_vol_20261013
(DVOL tabanlı trend/rejim), relative_pricing_20261014 R1 (koşulsuz VRP: BTC +5.9 vol puanı/30 g, t 4.25; ETH t 1.38). Bu çalışma onları
tekrarlamaz: (O1) gerçek işlem fiyatlarından maliyet ve kuyruk koşulları, (O2) delta/vega ağırlıklı, vadeye bölünmüş taker akışı ve mevcut
perp özelliklerine göre ARTIMSAL bilgi. Bütün tarih görülmüş → keşif düzeyi. Araç `tools/options_premia_flow.py`.

Veri: data/snapshots/newtypes_20261013/deribit/{BTC,ETH}_option_trades_sampled.parquet (her gün 00/08/16 UTC'den sonraki ilk ≤1000 işlem;
pencerelerin %86–94'ü 1000'de kesik → her pencere ~0.5–3 saat), {BTC,ETH}_options_daily.parquet (skew25_30d; D günü D+1 00:00'da kullanılır),
newdata_20261012 DVOL, refresh_20261011 perp 5m (decision_frequency.hourly: funding, oi_24h, flow_24h, crowd_z, mom_24h), spot 1h.

İşlem başına Black-Scholes (r = 0, F ≈ index_price, vade 08:00 UTC, T = vade − işlem zamanı, iv = işlemin iv'si): delta, vega (1 vol puanı başına USD,
1 kontrat = 1 coin). T < 1 saat olan işlemler atılır. Yön: direction = taker yönü (buy +1, sell −1).

## O1 — Oynaklık primi: gerçek maliyet ve koşullar (BTC, ETH)
1. Etkin yarım spread (vol puanı) = yön × (price − mark_price) × index_price / vega. ATM civarı (|delta| 0.25–0.75) ve 14–45 gün vadeli işlemler,
   aylık medyan; ayrıca taker satış (bizim satıcı olarak ödeyeceğimiz taraf) ayrı. Deribit ücreti = min(0.0003 × index, 0.125 × price × index)
   / vega (vol puanı).
2. Net prim = R1 sentetik kısa varyans swap kârı (aynı tanım: (IV² − RV²)/(2·IV), IV = DVOL, RV = sonraki 720 saat) − (o ayın medyan yarım
   spread'i + medyan ücret). Stres: maliyet × 2. Delta hedge maliyeti modellenmez (ayrıca belirtilir). Çakışmayan 30 günlük dönemler ve
   günlük çakışan seri (NW 30 gecikme), yıl kırılımı.
3. Koşullar (giriş anında bilinen; tam örneklem üçte birlikleri, betimleyici): skew25_30d (önceki gün), son 7 günün perp funding toplamı,
   crowd_z (Binance, 00:00), DVOL'un son 24 saat değişimi, IV − RV_geçmiş. Her biri için üst − alt üçte birlik net prim farkı (günlük seri,
   30 günlük blok bootstrap %90 GA) ve kuyruk: en kötü %10 dönemlerin üçte birliklere dağılımı.
   Karar: bir koşul "yararlı" = fark GA'sı sıfırı dışlıyor + iki yarıda (2022-01 → 2024-06, 2024-07 → 2026-09) aynı işaret + BTC ve ETH aynı işaret.

## O2 — Opsiyon akışı → sonraki perp getirisi / oynaklık (BTC opsiyonları → BTC perp, ETH → ETH)
Günlük özellikler (D günü, işlem zamanı < D 23:00 UTC; D+1 00:00'da kullanılır), oranlar (örneklem büyüklüğünden bağımsız olsun diye):
- F1 net_delta = Σ yön × amount × delta / Σ amount × |delta| (taker'ın aldığı yön riski)
- F2 net_vega_short = Σ yön × amount × vega / Σ amount × vega, vade ≤ 7 gün
- F3 net_vega_mid = aynı, 8–30 gün
- F4 net_vega_long = aynı, > 30 gün
- F5 net_delta_large = F1 yalnız büyük işlemlerde (BTC amount ≥ 25, ETH ≥ 250)
Hedefler (D+1 00:00'dan): perp log getirisi 24 s ve 72 s; DVOL değişimi 24 s ve 72 s; sonraki 72 saatin gerçekleşen oynaklığı / önceki 72 saatin (log).
Ölçüm (yanlılıksız tahminci, decision_frequency ile aynı): her coin tam örneklemde, çakışmayan noktalar (ufuk adımında bir) Spearman IC; %90 GA
30 günlük blok bootstrap (500); iki yarı işareti; BH-FDR tüm hücrelerde.
Artımsal: hedef ~ özellik + kontroller (funding, oi_24h, flow_24h, crowd_z, mom_24h; getiri hedeflerinde; oynaklık hedeflerinde ayrıca IV − RV_geçmiş
ve DVOL 24 s değişimi), standartlaştırılmış OLS, özellik katsayısı için 30 günlük blok bootstrap t.
Ekonomik (yalnız getiri hedefleri): nedensel üçte birlik kuralı (son 365 günün yüzdeliği), yön ilk yarı IC'sinden, 20 bps + funding, çakışmayan.
Örnekleme kontrolü: aynı IC'yi yalnız 00, yalnız 08, yalnız 16 UTC penceresinden kurulan özellikle tekrar hesapla; işaret üçünde aynı olmalı.
Karar: bir (özellik, hedef) "umut verici" = GA sıfırı dışlıyor + iki yarı aynı işaret + artımsal |t| ≥ 2 + BH q ≤ 0.10 + BTC ve ETH aynı işaret
+ üç pencere aynı işaret; getiri hedefinde ayrıca net > 0.
