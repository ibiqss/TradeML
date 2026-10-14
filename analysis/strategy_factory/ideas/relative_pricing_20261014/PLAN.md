# Göreli fiyatlama: oynaklık risk primi ve vade yapısı bazı — ön kayıt (2026-10-14, sonuçlar hesaplanmadan)

Soru: aynı risk farklı araçlarda farklı mı fiyatlanıyor? Yön tahmini değil. Mevcut veri; tarihin tamamı görülmüş sayılır → keşif düzeyi.
Araç `tools/relative_pricing.py`.

## R1 — Oynaklık risk primi (BTC, ETH)
Veri: Deribit DVOL (30 günlük ima edilen oynaklık endeksi, saatlik, 2022-01 → 2026-10), Binance spot saatlik kapanış.
- RV_ileri(t) = sonraki 720 saatin saatlik log getiri karelerinin toplamı × 365/30, karekök (yıllık). RV_geçmiş aynı tanım, önceki 720 saat.
- Prim: oynaklık farkı IV − RV_ileri (puan) ve varyans farkı IV² − RV_ileri².
- Sentetik kısa varyans swap (vega nosyoneli 1): vade sonu kâr = (IV² − RV_ileri²) / (2·IV) oynaklık puanı. Çakışmayan 30 günlük dönemler
  (her ay 1 başlangıç, 00:00 UTC) ve günlük başlayan çakışan seri (Newey-West, 30 gecikme).
- Raporlanan: ortalama, medyan, pozitif dönem oranı, Sharpe (dönem başı), en kötü 5 dönem, yıl kırılımı; koşullu: IV yüzdeliği (son 365 gün)
  üçte birlikleri, IV − RV_geçmiş işareti, son 30 gün getirisi işareti.
- Önceden sabit koşullu kural: yalnız IV > RV_geçmiş iken sat; koşulsuzla karşılaştır.
- Maliyet/uygulama: opsiyon ücreti, delta hedge maliyeti, teminat ve dolum modellenmez → yalnız primin büyüklüğü; uygulanabilir backtest değil.

## R2 — Vade yapısı bazı (BTC coin-margined çeyreklikler)
Veri: Binance BTCUSD çeyreklik vadeli 10 kontrat (vade 2024-03 → 2026-06, saatlik), Binance spot BTCUSDT saatlik, BTCUSDT perp funding (8 saatlik).
- Yıllık baz(t) = (F/S − 1) × 365 / kalan gün. Gerçekleşen funding(t → vade) = o aralıkta ödenen perp funding toplamı × 365 / kalan gün.
- S1 tahmin: baz, sonraki gerçekleşen funding'in yansız tahmincisi mi? Günlük gözlemlerle regresyon (gerçekleşen ~ baz), kontrat kümeli SE.
- S2 göreli işlem (çeyreklik short + perp long, vadeye kadar tut): kâr = baz_kilitli − gerçekleşen funding (yıllık %), giriş vadeye 60 gün kala
  (mevcut fixed_maturity_cash_and_carry varsayımı) ve tüm günler (betimleyici). Toplam maliyet 30 bps (dört bacak), stres 60 bps.
- S3 cash-and-carry (spot long + çeyreklik short, vadeye kadar): kilitli yıllık getiri − maliyet, kontrat bazında; USD risksiz faiz (~%4–5) ile kıyas.
- Önceden sabit kural: baz − son 30 günün yıllık funding'i ≥ 2 puan → S2'ye gir; aksi halde gir­me. Koşulsuzla karşılaştır.
- Kısıt: yalnız BTC, yalnız 10 kontrat (~8 bağımsız 60 günlük giriş noktası); sonuçlar betimleyicidir.
