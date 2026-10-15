# Dış eleştiriden iki test: gerçek tasfiye sonrası toparlanma ve CROWD'u hacim saatiyle karar vermek — ön kayıt (2026-10-15, sonuçlardan önce)

Kaynak: kullanıcının ilettiği dış eleştiri (Taktik 1 ve 2). Görülmüş dönemler → keşif. Araçlar `tools/liq_rebound.py`, `tools/crowd_volclock.py`.

## A — Büyük long tasfiyesi sonrası toparlanma (gerçek kayıtlar)
Veri: data/liquidation_labels/{BTC,ETH,SOL}USD_PERP_liquidations_1h.parquet (Binance COIN-M, 2023-06-25 → 2024-10-14; yalnız tasfiye olan saatler
kayıtlı — kayıt olmayan saat 0 kabul edilir, bu bir varsayım). Fiyat ve funding: refresh_20261014 USD-M perp 5m + funding. COIN-M tasfiyeleri
USD-M'nin vekilidir (çok daha küçük piyasa).
- Olay: saatlik long_liquidation_usd'nin önceki 720 saatin ortalama/std'sine göre z > 3 (en az 168 saat geçmiş); aynı coinde 24 saat içinde
  ikinci olay sayılmaz. Saat damgası saat başlangıcı kabul edilir; olay saat kapanışında (t0) bilinir.
- Girişler (LONG): E0 t0'da piyasa; E1 t0 + 1 saatte piyasa; E2 t0 kapanışının %0.5 altına limit, 6 saat geçerli (5m low limitin 1 bps altına
  inerse dolar), dolmazsa işlem yok.
- Çıkış: girişten 4 / 24 / 72 saat sonra piyasa. Maliyet: taker 10 bps/taraf, maker giriş 2 bps; funding gerçek.
- Ölçüm: olay sayısı, ortalama / medyan net (bps), isabet, gün kümeli t; kontrol: aynı coin ve aynı takvim ayından rastgele saatler, aynı
  giriş/çıkış kuralı (2000 çekiliş) → p = kontrol ortalamasının gerçek ortalamaya ≥ olma oranı.
- Karar: (giriş × tutma) 9 hücre, Holm; "umut verici" = olay ≥ 30, net > 0, Holm p ≤ 0.10. Ayna (betimleyici): short tasfiyesi z > 3 → SHORT.
- Uyarı: dönem büyük ölçüde boğa; rastgele saat kontrolü bu eğilimi ayıklamak içindir.

## B — CROWD_MA200'ü hacim saatiyle karar vermek
Veri: refresh_20261014 BTC/ETH/SOL 5m (quote hacim), kalabalık z ve SMA rejimi crowd_variants tanımlarıyla (saatlik z24, günlük SMA, as-of).
- Hacim barı: 5m mumların quote hacmi toplanır; toplam ≥ eşik olunca bar kapanır. Eşik = son 90 günün günlük quote hacmi medyanı / k
  (her gün 00:00'da yalnız geçmiş günlerden hesaplanır). Ana: k = 1 (ortalama ~günde 1 karar). İkincil (betimleyici): k = 2.
- Her bar kapanışında CROWD_MA200 ağırlığı o andaki z24 ve SMA rejimiyle yeniden hesaplanır; pozisyon bir sonraki bara kadar tutulur.
- Karşılaştırma: aynı 5m motorunda günlük saatli CROWD_MA200 (00:00 kararları). Maliyet 10 bps/taraf, funding gerçek; P3 eşit ağırlık; risk eşitli.
- Karar (crowd_sizing ile aynı): seçimde (2022-03 → 2025-10) Calmar ve Sharpe günlük saatten iyi VE son 11 ayda Sharpe ≥ günlük − 0.1.
