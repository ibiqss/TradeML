# Kilit açılımı short'u — ileri paper kaydı (UNLOCK_P1_PRE, V0 + V1) — ön kayıt (2026-11-26, ileri veri yokken)

Kanıt: [RESULTS_unlocks_wave2.md](RESULTS_unlocks_wave2.md) (P1_PRE PAPER-İZLEME, 453 olay, 2024–26 üç yıl pozitif, aynı ay rastgele
kontrol p 0.000), [RESULTS_unlocks_shape.md](RESULTS_unlocks_shape.md) (V1 oynaklık boyutu en kötü olayı −%118.6 → −%39.6).
Açık soru: geçmiş takvim nokta-zaman değildi (DefiLlama geriye dönük düzeltebilir). Bu kaydın birinci amacı takvimin **o gün bilinen** halini
saklamak ve kuralı yalnız o bilgiyle uygulamak. Sıfır ağırlık: emir yok, anahtar yok.

## Kural (araştırma koduyla birebir; tools/unlocks_wave2_study.py, tools/unlocks_shape.py)
- Evren: araştırmada kullanılan 176 DefiLlama slug'ı → Binance USDT perp (görülmüş 6 + Wave-1 22 + Wave-2 148;
  `tools/unlock_paper_universe.json`). Yeni coin eklenmez (eklenirse ayrı plan).
- Olay: o günkü DefiLlama `emissions/<slug>` `documentedData` toplam kümülatif açılımında günlük göreli artış ≥ %1; coin içi 14 gün
  tekilleştirme. Olay günü T (UTC gün).
- **Nokta-zaman şartı:** T günlük olayı, giriş gününden (T − 6) önceki bir UTC gününde alınmış takvim kopyasında görünmeli (kopya her gün 00:15'te
  alınır; değişiklik 2026-11-26, ileri veri yokken: "24 saat" ifadesi günlük çekim saatiyle uyumlu hale getirildi).
  Sonradan eklenen / tarihi değişen olaylar ayrı sayılır, işleme girmez.
- Likidite: [T − 40, T − 11] medyan günlük quote hacim ≥ 10M $ (en az 20 gün). Beta: [T − 70, T − 11] günlük getiri OLS, en az 40 gün,
  beta ≥ 0; değilse olay atlanır.
- İşlem: short coin, long beta × BTC. Giriş T − 6 gün 00:00 UTC (karar 00:15'te; giriş fiyatı karar dakikasının 1m açılışı), çıkış T gün
  00:00 UTC 1m açılışı. Maliyet (1 + beta) × 2 × 5 bps; ölçülen kova maliyeti (8.0–11.3 bps coin bacağı) ayrıca yazılır. Gerçek funding
  (e0, çıkış]. Perp kalkarsa son fiyat + %1 ceza.
- V0 boyut 1. **V1** boyut min(1, 0.05 / σ30), σ30 = girişten önceki 30 günlük getirilerin standart sapması (en az 20).
- Kitap: gün başına ağırlık min(0.25, 1 / açık olay) (araştırmayla aynı).

## Karar kuralları (sonuçlar görülmeden sabit)
- **İnceleme:** kapanmış ileri olay sayısı 60'a ulaşınca (beklenen 4–6 ay). Bu tarihten önce sonuca göre kural değiştirilmez.
- **Canlıya aday (yine kullanıcı onayı ister):** V0 ortalama net > 0, gün kümeli t ≥ 1.3, isabet ≥ %52, V1 ortalaması da > 0 ve
  ölçülen kova maliyetiyle ortalama > 0. Aday olursa önce V1 boyutuyla küçük tutar.
- **Kapatma:** en az 30 kapanmış olayda V0 ortalama net < −%1, ya da kitap (V0) tepe-dip düşüşü ≤ −%25.
- Ara durumda izleme sürer, 120 olayda yeniden bakılır.
- Betimleyici: takvim düzeltme oranı (girişten sonra kaybolan / tarihi değişen olaylar), funding yükü, BTC'ye göre F1 korelasyonu.

## Uygulama
`tools/unlock_paper.py` (yalnız standart kütüphane), `tests/test_unlock_paper.py` (araştırma koduyla olay ve işlem eşliği),
`deploy/systemd/tradebot-unlock-paper.{service,timer}` (her gün 00:15 UTC + saatlik tekrar), `deploy/install_unlock_paper.ps1`.
Durum dizini `/var/lib/tradebot/crowd_paper/unlock_paper` (günlük yedeğin içinde). Kurulum production suite'ten sonra ve kullanıcı onayıyla.
