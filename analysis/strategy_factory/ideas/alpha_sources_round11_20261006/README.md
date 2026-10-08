# AS11 — akışa fiyat cevabı ve OI

Önkayıt tasarımı; sonuç veya alpha/shadow kabulü değildir.
Geniş gündem: ../flow_research_20261006/README.md. Aynı F03 akış ailesinin
train-informed devamıdır;16 bağımsız keşif veya görülmemiş holdout yoktur.

BUY/SELL x ACCEPT/RESIST x OI ANY/BUILD/REDUCE =12 mekanizma,
dört ortak kaynak/fiyat karşılaştırıcısı =16 immutable raw deneme.
Üç kapanmış saatte sum(delta)/sum(quote) imzalı basıncı >=0.10;
quote3 >=3 x önceki24 saatin saatlik ortalaması. Ortalama üç bar gecikmeli.
İmzalı3h fiyat cevabı ACCEPT için >=0.5 x pre-event std3, RESIST için <;
std3=72 adet3h getirinin rolling std'si, üç bar gecikmeli. Bunlar örtüşen
getirilerdir;72 bağımsız gözlem iddiası yok. ANY yönsüz OI, BUILD oi3>0,
REDUCE oi3<0. Sabit6h hold. Body ve1h getiri gerçek trade yönünü doğrular.

Karşılaştırıcı yalnız baskı ve OI-yön setup koşullarını kaldırır. Ham kolon,
bütün feature graph, sonlu OI geçmişi, aktivite/fiyat cevabı, clock, giriş,
stop, çıkış, maliyet ve finansal profil eşittir. Her rol gerçekte ayrı raw
çalıştırılır; sentetik PnL çıkarma yok. OI ANY de seçilebilir mekanizmadır.

Kaynaklar metrics5m SELF OI ve perp agg1h SELF delta/quote. Mevcut
create_time+300s metrics politikası korunur; receipt'ler diagnostic.
Alış deltası net dış sermaye girişi değildir. OI artışı long açılışı,
azalışı liquidation kanıtı değildir. RESIST pasif limit absorption kanıtı
değildir. Aynı-saat beraberliği nedensellik ispatlamaz.

234 önceki durable claim at16:10UTC korunur:76 eski +144 tamamlanan batch
raw +10 devam eden AS7 +4 AS9ERROR. Bu dated snapshot canlı sayaç değildir.
İki yıllık kapsam2024-09-21T16Z–2026-09-21T16Z; TRAIN sonu2025-09-21T16Z,
evaluation2025-09-23T16Z, seen holdout2026-06-04T16Z; purge48/embargo24,
son sinyal2026-09-19T14Z. Eski dönemler yeni OOS olarak adlandırılmaz.

Tüm16 terminalden sonra TRAIN>=80 kapalı trade, finite netPF>=1.10,
netbps>0, complete/reconciled lifecycle ve exact comparator üstü netbps;
max1 aday/aile, netbps sonra lexicographicID. OOS fallback veya sonradan
eşik optimizasyonu yok.1000random/1000calendarMC yalnız kilitlidir;
execution kanıtı olmadan computed/PASS yazılmaz.16 kabul kapısı ayrıca gerekir.

10000USDT diagnostic cash,10USDT margin x5=50notional,2%markstop,
fee/slip5bps per side, actual cash funding ve orijinal risk sınırları değişmez.
Bu200USDT kabulü veya20kUSD tahmini değildir. Python, feature, provider,
motor, kapı, policy, veri, risk, server/live veya eski evidence değişikliği yok.

## Kayıt ve başlatma — 2026-10-06 16:19 UTC

Tüm16 program statik valid; exact çiftlerde setup dışı tanım ve77bar feature
geçmişi eşit. Merkezi bind/lock/preflight ve16immutable kayıt tamamlandı.
115benzersiz input hash değişmemişti. Prepared roster SHA
7500fb897a69dfbbe5d078252d6d5283459541913824035cef2c0581c7e243f0;
registered roster SHA ef244e09e27080aba91e83a0904fd02ef8ed9ca66b8c0cec685009691ea1882c,
analysis/research_protocol/plans/alpha_sources_round11_20261006/registered_roster.json.
Dört normal native worker, coordinator session28362; agent/chat değildir.
İlk4 durable claim doğrulandı; henüz finansal sonuç veya seçim yok.
Başlatma snapshot SHA2edf6e13653a30a89e64a944d9e14563ba8ba2f56aa3d7d294bd3ff69f6d43ad:
work/verification/as11_registered_launch_snapshot_20261006_v1.json.

Ön hazırlıkta inline orchestration'a eski12experiment sayısı taşınmıştı;
assertion yeni16tanımı reddetti. Market compute/plan publication/registration/
claim öncesiydi; programlar değiştirilmeden assertion16 ile düzeltildi.
Administrative rejection SHA5c12fc7570d42d41c2040255127fd8064c9ea387c951e054235866fbf234041c
work/verification/as11_static_preparation_rejection_20261006_v1.json'da korunur.
Bu bir ekonomik deneme değildir. Tekrardan claimed case başlatılmamalıdır.
