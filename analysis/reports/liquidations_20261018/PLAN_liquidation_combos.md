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

## Ek: C1 kombinasyonları (2026-10-19, C1 sonucu görüldükten sonra, kombinasyon sonuçlarından önce)
Kullanıcı: "C1'i başka şeylerle kombolayalım." C1 (KURMA 66 / TEST 91 işlem) üstüne yalnız mekanizması olan üç koşul; yönler C1 ile aynı, diğer her şey aynı:
- C1a: |kalabalık z| ≥ 1.0 (perakende aşırı yüklü, daha çok yakıt).
- C1b: olay saatinde açık pozisyon (kontrat adedi) log değişiminin 90 günlük z'si ≥ 0.5 (tasfiyeye rağmen yeni pozisyon açılıyor = yeniden yüklenme teyidi).
- C1c: sign(TSMOM) = bizim yönümüz (devam işlemi trendle aynı yönde).
Kabul C1 ile aynı (her dönemde ≥ 15 işlem, net > 0 ve > rastgele, birleşik t ≥ 2), Holm 3 test üzerinden. Uyarı: alt örnekler küçük; kabul = yalnız paper adayı.
Ayrıca betimleyici: C1 işlemlerinin o anki CROWD (F1) pozisyonuyla aynı yönde olma oranı ve C1 günlük getirisinin CROWD ile korelasyonu.
