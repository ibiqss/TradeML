# Maliyetin altında kalan etkiler maker emirle kâra döner mi — ön kayıt (2026-10-14, sonuçlar hesaplanmadan)

Soru: "gerçek ama maliyetin altında" bulunan etkilerde sorun tahmin değil maliyet mi? Yeni sinyal yok; karar sıklığı matrisindeki
(decision_frequency_20261014, commit 27b5cdc1) hücreler aynı tanımlarla, yalnız uygulama/maliyet modeli değiştirilerek yeniden ölçülür.
Bütün tarih görülmüş → keşif düzeyi. Araç `tools/maker_execution.py`. Veri refresh_20261011 perp 5m (BTC/ETH/SOL), 2022-03-01 → 2026-10-11.

## Hücre seçimi (kural, sonuçlardan önce)
decision_frequency.json'da IC %90 GA sıfırı dışlayan VE iki yarıda aynı işaretli hücreler, ufuk ≤ 168 saat → 31 hücre (336 saatlik iki hücre
bağımsız gözlem azlığı nedeniyle dışarıda). Pozisyonlar aynen econ_cell: özelliğin son 365 günlük yüzdeliği ≥ 2/3 → +1, ≤ 1/3 → −1, yön ilk yarı
IC işaretinden, çakışmayan karar noktaları (ufuk adımında bir), coin başına ±1.

## Uygulama senaryoları (aynı karar listesi)
- T20: karar kapanışında giriş/çıkış, gidiş-dönüş 20 bps (eski varsayım; decision_frequency net'ini yeniden üretmeli).
- T12: taker, taraf başı 5 bps ücret + 1 bps kayma = gidiş-dönüş 12 bps; giriş/çıkış karar ve ufuk kapanış fiyatı.
- MAKER: giriş = karar kapanış fiyatı P'de limit emir (alışta P, satışta P), sonraki 60 dakikanın 5m mumlarında fiyat P'yi en az 1 bps geçerse
  (alış: low < P·(1 − 0.0001); satış: high > P·(1 + 0.0001)) P'den dolar, aksi halde işlem yok (getiri 0, "kaçan" sayılır).
  Çıkış = ufuk kapanış fiyatı Px'te ters limit, aynı 60 dk / 1 bps geçiş kuralı; dolmazsa 60. dakikadaki 5m kapanıştan taker çıkış (5 + 1 bps).
  Maker ücreti taraf başı 2 bps. Funding karar → ufuk sonu (aynı). Bu muhafazakâr bir dolum modelidir; kuyruk önceliği varsayılmaz.
- Ters seçim doğal olarak ölçülür: dolan girişler fiyatın aleyhe gittiği durumlardır, dolmayanlar (genelde lehe gidenler) kaçar.

## Raporlanan (hücre başına, coinler havuzlanmış)
Karar sayısı, dolum oranı, işlem başı ve karar başı net (bps) her senaryoda, ikinci yarı (2024-07 →) net, MAKER net işlem başı için 30 günlük blok
bootstrap %90 GA; MAKER − T12 farkının ayrıştırması (fiyat iyileşmesi, ücret, kaçan işlemlerin kayıp getirisi).
Karar: hücre "maker ile uygulanabilir" = MAKER işlem başı net > 0, %90 GA alt sınırı > 0, iki yarıda da > 0, dolum oranı ≥ %50.
Aynı özellik farklı karar sıklıklarında aynı bilgidir → sonuç özellik bazında yorumlanır (sıklık başına ayrı keşif sayılmaz).
