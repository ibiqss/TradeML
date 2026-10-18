# Likidasyon × kalabalık × funding birleşimleri — ön kayıt (2026-10-18, sonuçlardan önce)

Kullanıcı: "Bağımsız edge olarak diğerleriyle birlikte işe yarayabilir; bazı şeylerde likidasyon lazım diyorduk." LQ1b (tek başına kaskad dönüşü)
sonucu görüldü: 24 s KURMA −19.6 / TEST −29.9 bps. Hipotez: ortalama iki zıt durumu karıştırıyor — tasfiyeden sonra perakendenin hangi tarafa geçtiği
bir sonraki yakıtı belirler. Araç `tools/liquidation_combos.py`. Veri, olay tanımı (LQ1b: saatlik tasfiye > önceki 720 saatin %99'u ve ±1.5σ saat
hareketi), giriş (olay barından sonraki açılış), tutma 24 s, maliyet (taker 5.5 bps/taraf + funding), dönemler (KURMA 2025-06-28 → 2026-02-28,
TEST 2026-03-01 → 2026-10-14) LQ1b ile aynı. Kalabalık z = Binance global hesap L/S oranının saatlik 90 günlük z'si (CROWD girdisi), olay barı
kapanışında; funding z = 24 saatlik funding toplamının z'si (K2C4 girdisi).

| kod | olay | koşul (olay barı kapanışında) | yön | mekanizma |
|---|---|---|---|---|
| C1 yeniden yüklenme → devam | long tasfiyesi + düşüş | kalabalık z ≥ +0.5 (perakende hâlâ long) | SHORT | yeni long'lar sonraki tasfiyenin yakıtı |
| | short tasfiyesi + yükseliş | kalabalık z ≤ −0.5 | LONG | ayna |
| C2 teslimiyet → dönüş | long tasfiyesi + düşüş | kalabalık z ≤ −0.5 (perakende short'a döndü) | LONG | satıcı / tasfiye yakıtı bitti |
| | short tasfiyesi + yükseliş | kalabalık z ≥ +0.5 | SHORT | ayna |
| C3 sıkışma yakıtı → devam | short tasfiyesi + yükseliş | funding z ≤ 0 (short'lar hâlâ kalabalık) | LONG | sıkışma sürüyor |
| | long tasfiyesi + düşüş | funding z ≥ 0 | SHORT | ayna |

Kabul (her biri): KURMA ve TEST'te ayrı ayrı ≥ 15 işlem, net ortalama > 0 ve aynı coin / aynı ay / aynı yön rastgele giriş ortalamasından yüksek;
iki dönem birleşik şans testi p (300 tekrar) ile 3 test üzerinde Holm ≤ 0.10 ve birleşik gün kümeli t ≥ 2. Kısa geçmiş: kabul = yalnız paper adayı.
