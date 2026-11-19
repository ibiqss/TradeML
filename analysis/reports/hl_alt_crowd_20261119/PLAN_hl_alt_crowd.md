# Hyperliquid altcoin küçük hesap kalabalığı — kesitsel, piyasa-nötr (PLAN, 2026-11-19)

Sonuçlardan önce yazıldı ve commit edildi. Veri: `data/snapshots/hydromancer_all_20261119` (426 günlük görüntü, tüm perp piyasaları, hesap bazında).
Araç: `tools/hl_alt_crowd.py`, testler `tests/test_hl_alt_crowd.py`. Çıktı: `raw/` + `RESULTS_hl_alt_crowd.md`.

## Neden / ne yeni
- F1 mekanizması (`project-f1-mechanism`, `hl_positions_20261113`): küçük hesaplar fiyatı takip eder (düşüşte alır); bunun fiyatla açıklanan kısmı
  bilgi taşımaz, kenar fiyatın açıklamadığı aşırı konumlanmada. Hyperliquid'de karşı taraf ≥ 1 M hesaplar.
- Daha önce test edilen: Binance global hesap L/S oranıyla kesitsel göreli kalabalık (`weekly_xs_20261018`, XS1/XS2 ve haftalık; 0/8 RED,
  2024 ortasından sonra ters). **Yeni olan:** oran değil, Hyperliquid'de küçük hesapların (hesap değeri < 100 k USD) gerçek long/short
  notional'ı, hesap bazında; ve fiyatla açıklanan kısım çıkarılmış artık (residual).
- Kullanıcının itirazı "altlar trende bakar": tasarım dolar-nötr (long ve short sepet eşit), piyasa yönü ve ortak trend çıkar; ayrıca fiyat-yalnız
  bir kıyas portföyü (aynı kurgu, skor = geçmiş getiri) önceden kaydedildi; kalabalık sinyali onu geçmeli.

## Veri ve zaman (karar anında bilinen)
- Her görüntü dosyası (`snapshot_ms`) için piyasa başına: fiyat = medyan(|notional| / |size|) (kullanıcılar arası yayılım p05/p95 raporlanır),
  küçük hesap long / short notional ve hesap sayısı, ≥ 1 M hesap long / short notional (betimleyici), OI.
- **Yayın gecikmesi:** S3 `LastModified` − `snapshot_ms` ≈ 35 saat (2026-11-11 … 18 örnekleri 34.9–35.6 h). t görüntüsü t+1 günü ~11:15'te iner.
  **Birincil giriş t+2 görüntüsü, çıkış t+3 görüntüsü** (gecikme 2). Gecikme 0 ve 1 yalnız sinyal sönümü için betimleyici (gerçekte uygulanamaz).
- Getiri yalnız ardışık görüntüler arası 20–28 saat ise geçerli; değilse o gün o coin dışarıda.
- Evren (t anında, geçmişe bakarak): adında `:` olmayan kripto perp; BTC / ETH / SOL **hariç** (ileri test hijyeni: bu üçü hiçbir sinyal–sonuç
  eşleşmesine girmez); ≥ 60 görüntü geçmişi (listelenme yaşı); son 30 görüntünün medyan OI'si ≥ 5 M USD; küçük hesap sayısı ≥ 100 ve küçük
  notional ≥ 250 k USD. Gün başına en az 15 coin yoksa gün boş (nakit).

## Sinyal
- s = (küçük long − küçük short) / (küçük long + küçük short) notional.
- z = (s_t − ortalama) / std, pencere coin'in önceki 60 görüntüsü (en az 30), t hariç.
- **Artık (birincil):** her t günü kesitte z, geçmiş getirilerin kesitsel sıralarına (1, 7, 30 görüntü) OLS ile regres edilir; e = artık.
  Yalnız t anındaki bilgiler.
- Portföy: e'nin en yüksek beşte biri SHORT (fiyatın açıklamadığından fazla long kalabalık), en düşük beşte biri LONG; eşit ağırlık, dolar-nötr,
  brüt 1 (her taraf 0.5). Günlük yeniden dengeleme; maliyet gerçek ciroda 10 bps / taraf.

## Testler (tek birincil, iki ikincil; pencere / beşte bir ızgarası yok)
- **P (birincil):** artık e, gecikme 2, 10 bps.
- **S1:** ham z (artık değil), aynı kurgu.
- **S2:** kıyas farkı — P eksi fiyat-yalnız portföy (skor = geçmiş 7 görüntü getirisi, yüksek olan SHORT; aynı evren / gecikme / maliyet).
  Kalabalığın fiyattan bağımsız bilgi taşıyıp taşımadığı.
- Betimleyici (karara girmez): gecikme 0 / 1 / 3 / 4 sönüm eğrisi; 20 bps maliyet; long ve short bacak ayrı; ≥ 1 M hesapların net payı aynı
  kurguyla; yıl / ay tablosu; F1 (`research_core.crowd`, 2026-10-14'e kadar) ile günlük korelasyon.

## İstatistik ve karar
- Sharpe (yıllık, 365), 10 günlük blok bootstrap ile P(Sharpe ≤ 0) (2000 çekim, seed 20261119); şans p: her gün uygun coin'ler arasında rastgele
  beşte bir sepetler (1000 tekrar), gözlenen Sharpe'ı geçen oran. Yarılar: kullanılabilir günlerin ortadaki tarihi. BH q (P, S1, S2).
- **Güç:** ısınmadan sonra ~300 gün → Sharpe standart hatası ≈ 1; yalnız ~2+ Sharpe görülebilir. Gün aralığının neredeyse tamamı protokolün test
  dönemine düşer (seçim / test ayrımı yok). Bu yüzden **en iyi olası hüküm PAPER-İZLEME**; KABUL bu çalışmadan çıkamaz.
- P için PAPER-İZLEME koşulu: net Sharpe > 0, bootstrap P ≤ 0.10, şans p ≤ 0.10, iki yarı da > 0, BH q ≤ 0.20 ve S2 farkı > 0.
  Aksi halde RED. S1 yalnız P ile birlikte okunur.
- Sınırlar: funding verisi yok (kalabalık taraf genelde öder; dışarıda bırakmak karşıt tarafa aleyhe, muhafazakâr); fiyat görüntüden
  (mark değil, pozisyon notional'ından); 5 M OI'lu altlarda 10 bps iyimser olabilir (20 bps satırı).
- Bakış hatası kontrolü: sinyalin bir gün ileri kaydırıldığında (gecikme 3) zayıflaması beklenir; gecikme −1 (geleceği bilen) satırı yalnız
  araçta kontrol olarak hesaplanır ve raporda belirtilir. Deneme defterine P ve S1 satırları yazılır.
