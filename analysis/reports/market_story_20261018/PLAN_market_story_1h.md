# Piyasa hikâyeleri — 1 saatlik ölçek (2026-10-18, sonuçlardan önce)

Kullanıcı: "1 saatlik ölçeğe bakalım; long'lar zaten boğaya denk geliyor." 4 saatlik sonuç (0 / 8, `RESULTS_market_story.md`) görüldükten sonra yazıldı.
Tercüman `tools/market_story.py` artık pencere boyu w alıyor (w = 4 eskisiyle birebir aynı, kontrol edildi); burada w = 1 (her saat bir pencere,
ölçüler 1 saatlik: getiri z, OI kontrat değişimi z, agresör payı z, hacim / aynı saatin 30 günlük medyanı). Hikâye tanımları `PLAN_market_story.md` ile aynı.

İki varyant (önceden sabit):
- 1h-A (aynı süre): "önceki 48 saat" = 48 pencere, "son 24 saat" = 24 pencere, L2'deki t−6 … t−1 = 24 pencere, kapanış(t−12) → kapanış(t−48); tutma aynı (72 s; S3 24 s).
- 1h-B (aynı adım sayısı, hikâye 4× hızlı): pencere sayıları 4 saatlik planla aynı (12 / 6 / 6) = 12 / 6 / 6 saat; tutma 24 s (S3 8 s).
Ana ölçü betadan arındırılmış: aynı coin / aynı ay / aynı yön rastgele 1 saatlik giriş şans testi (300). Kabul kuralları 4 saatlik planla aynı; Holm 16 test
üzerinden. Önce yalnız seçim açılır, son 11 ay sonra bir kez hepsi için. Muhasebe aynı (taker 10 bps/taraf + funding, coin başı tam notional, çakışma yok).
