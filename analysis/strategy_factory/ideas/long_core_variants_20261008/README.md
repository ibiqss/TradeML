# CORE: sabit beşli varyant turu ve ek mekanizma fikirleri

2026-10-08. Kullanıcı onaylı, **teşhis amaçlı** tur. Yeni alpha taraması,
shadow/live onayı veya sunucu işlemi değildir. Eski denemeler korunur.

## Bu turda yürütülenler

| Sürüm | Tek araştırma müdahalesi | Değişmeyenler |
|---|---|---|
| Baseline | Yok; eski semantik ledger'ın yeni claim ile ham veriden tekrarı | Program/profile byte hash'leri |
| Latency1 | Kayıtlı giriş gecikmesi4 → 1 saat | Setup, H48/H96, stop ve cüzdan |
| H24 | Sabit24bar çıkış;48bar checkpoint/96bar uzatma yok | Setup, gecikme4, stop ve cüzdan |
| H48 no extension | BTC/SOL checkpoint uzatmasını kaldır | Setup, gecikme4, base48, stop ve cüzdan |
| No flow | Her component setup'ından yalnız `flow>=threshold` koşulunu kaldır | Feature/context hesapları, diğer koşullar, giriş/çıkış/cüzdan |

H24 iki ayrı bağımsız hipotez diye sayılmaz: yeni exit modeli olarak24bar
taşıma ve bununla uyumsuz48bar checkpoint'in kaldırılması birlikte tanımlıdır.
No-flow, **yeni akış sinyali değildir**; mevcut akış filtresinin katkı ablasyonudur.

Her koşu hazır işlem listesi almadan mevcut merkezi interpreter ve funded
Backtrader motorunda karar → suppression → emir/fill → stop/checkpoint →
funding → loss pause → cash ledger zincirini yürütür. Değişen çıkışlar sonraki
işlemleri de değiştirir; eski ledger satırlarında çıkış değiştirmekle yetinilmez.

Önkayıt: [round1_proposal.json](round1_proposal.json). Beş deneme, sıfır ek
retry, uyarlanır varyant ekleme yok. Bağlayıcı bir planı bir sabit programa
bağladığından beş ayrı merkezi kayıt vardır; ortak aday ailesi değişmez.
Tur listesinin kendisi ikinci bir kabul sistemi veya merkezi winner seal değildir.

İlk baseline ve latency1 süreçleri çalıştırma aracı kesintisinde kayboldu;
merkezi recovery iki claim'i ERROR terminal sonuç ve raporla kapattı.
Kullanıcının ayrı onayı [retry_authorization.json](retry_authorization.json)
ile iki adet aynı-tanım retry kaydı açıldı. Orijinal beşli roster yazılmadı;
toplam bütçe **5orijinal + 2açıkça onaylı retry**, ileri retry yok. Bu iki ERROR
bir strateji performans FAIL'i veya sıfır kârlı işlem sonucu değildir.
**STOPPED_BY_USER (2026-10-08):** H24 ve H48-uzatmasız tamamlandı; no-flow
claim sonrası kullanıcı isteğiyle durduruldu (terminal sonucu yok).
Baseline/latency1 retry kayıtlarında0claim var; başlamadılar. Queue ve worker'lar
durduruldu; yeni koşu, retry veya otomatik devam yok. Eski immutable kayıtlar
korunur. Review bakımından sonra bu aramaya ancak ayrı kararla dönülecek.

Yardımcı PowerShell dosyaları yalnız mevcut merkezi native
API'ları çağırır, feature/engine/acceptance implementasyonu değildir. Execution
ve report aynı native işlemde doğrulanır; hash kontrolleri atlanmaz.

Veri2023-12-08 → 2026-08-22; üç coin,1h; yeni sinyaller için ortak cutoff
2026-08-17. TRAIN/evaluation/holdout sınırları,105bar purge,3bar embargo,
seed20261007 aynı. Kısa exit sürümüne son günlerde fazladan giriş avantajı verilmez.

Cüzdan200USDT, işlem başı10margin × 5x = 50notional;2% mark stop;5bps fee ve
5bps slippage/side; actual funding; tek ortak pozisyon; orijinal loss pause.
Yedi yüzde risk tavanı önceki teşhis koşusundaki100% değerinde kalır. Bu güvenli
risk profili değildir;2% stop da adverse hourly fill nedeniyle kesin zarar tavanı
değildir. Nakit, solvency ve yapısal kontroller hâlâ çalışır.

## Sonuçların yorum sınırı

- Eğitim dışı dönem **daha önce görülmüş** veridir. Eski CORE development ve
  validation kullanılarak seçilmişti; yeni claim bunu temiz OOS yapmaz.
- TRAIN `sum_net_bps` ve experiment ID eşitlik bozma kuralı yalnız betimsel
  sıralama içindir. Evaluation sonucuna bakarak kazanan seçme/varyant ekleme yok.
- Beş gerçek claim aynı aile geçmişine eklenir. Aile adı toplam varyant sayısını
  tek bağımsız hipoteze indirmez; DSR/PBO anlamlılığı iddiası yapılmaz.
- 1000random/1000calendarMC ve diğer standart kontrol roster'ı her planda kilitli;
  bu temel karşılaştırma turunda çalıştırılmaz. WF/random/timing/MC/stress ve
  PIT/exchange/runtime açıkları kendi gerçek kanıtları yokken NOT_VALIDATED kalır.
- Native reporter'ın NOT_VALIDATED MC açıklamasındaki “1000pathscomputed”
  sabit metni actual run kanıtı değildir. Bu tur böyle bir hesap yapmıyor;
  değişmemiş raporun bu metni erratum olarak okunmalıdır.
- Kâr, düşük DD veya static preflight PASS'i shadow/live izni değildir.

## Bu dört varyantın dışında neler olabilir?

[Ek fikirlerin JSON notları](additional_mechanisms.json), mevcut kaynak/dil
izinleriyle karşılaştırılmış **önerilerdir**; kayıtlı veya koşulmuş aday değildir.

| Hipotez | CORE'a eklenebilecek bilgi | Gerçek sınır |
|---|---|---|
| Spot–perp akış ayrışması | Spot alımı mı, yalnız perp taker akışı mı? | Spot/perp quote birimleri eşleştirilmeli; spot kapsamı ve receipt ayrı |
| Fiyat–OI etkileşimi | Fiyat artarken OI artıyor mu azalıyor mu? | OI tek başına yeni LONG/likidasyon/aktör kimliği kanıtı değil |
| Funding/premium kalabalıklaşması | Pahalı/crowded LONG bağlamını süzme hipotezi | Yalnız alınmış geçmiş funding; future payment kullanılmaz |
| Göreli güç | Coinin piyasa ortak hareketi dışındaki past-only farkı | Saatlik fark saniyelik lead–lag değil; fitted beta/model desteği varsayılmaz |
| Yapı/retest teyidi | Setup sonrası kapanmış mumla reclaim/konum teyidi | Gelecekteki retest başlangıca geri tarihli giriş yaptıramaz |
| Akış–fiyat tepki ayrışması | Büyük signed flow'a rağmen küçük fiyat tepkisi | Absorption proxy olabilir; “trapped actor” ispatı değildir |

Bunların ortak sorusu “CORE hangi gözlenebilir bağlamda gerçekten farklı
davranıyor?” olur. İstenen sonucu veren post-hoc rejim seçmek değil; girişte
bilinebilen koşulu önceden tanımlayıp yaşam döngüsüyle yeniden sınamaktır.
Eşik/normalizasyon seçimleri train-only kilitlenir; görülmüş evaluation sonrası
uyarlama ayrı, açıkça return-informed yeni deneme olur.

Fiziksel veri sınırları [MARKET_CONTEXT_V7.md](../../../../docs/MARKET_CONTEXT_V7.md)
ve önceki [envanter](../../../reports/long_core_full_diagnostic_20261007_v1/capability_inventory_v2.json)
ile kayıtlıdır. Dosya varlığı historical PIT PASS değildir. Stateful/dynamic exit,
farklı cadence, model veya iki bacaklı carry fikri desteklenen dile çevrilemiyorsa
CAPABILITY_REQUIRED ile durur; yeni ad-hoc motor açılmaz.

### Ek kaynakların bu turdaki fiziksel kapsam kontrolü

Yeni [salt teşhis envanteri](../../../reports/core_v8_variants_20261008_r1/extra_context_inventory.json)
spot aggTrade ve premium dosyalarını kontrol eder; strateji koşturmaz.
BTC/ETH/SOL spot akışı **2025-11-27 → 2026-08-20**, her birinde6408saat ve
bu aralıkta saatlik iç gap yok. Bu veriler mevcut TRAIN bitişi2024-08-17'yi
hiç kapsamıyor. Spot-perp fikrini mevcut kayıtlı train/evaluation testiyle
birebir kıyaslamak bu nedenle mümkün değil; tarih/split/normalizasyon için
ayrı önkayıt gerekir ve yeni bölme eski görülmüş tarihi pristine OOS yapmaz.

BTC/ETH premium **2023-12-07 → 2026-09-21**,24452saat; tam dosyada iç gap yok.
SOL premium2020-09'dan başlar; tam dosyada bir standart dışı adım var.
Bu sayımın tüm dosyaya ait olması nedeniyle bunun mevcut test kapsamındaki
bir boşluk olduğu sonucu çıkarılmaz. Kapsamın uzun olması değer/receipt/PIT
ve gelecekte alpha katkısı doğrulaması değildir. Ek kaynaklar beşli turdaki
programlara veya kayıtlı veri hash'lerine eklenmedi.
