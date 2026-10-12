# Genel kural hattı: bakımcı çalışma sırası

Süreç otoritesi `RESEARCH_PROTOCOL.md`, dil/yetenek sözleşmesi
`DECLARATIVE_PIPELINE.md` dosyasıdır. Bu belge ikinci bir onay sistemi değildir.
Eski mekanizma-v1 kampanyası yeni strateji koşusu için kullanılmaz. Yeni alpha
araması, kampanya reseal'i, server kurulumu veya live yetkisi bu bakımın çıktısı
değildir. Örnek program/template strateji kabulü sayılmaz.

## 1. Koşudan önce

- Tam blueprint, yanlışlanabilir hipotez, aday ailesi, görülmüş dönemler,
  train-only seçim ve tie-breaker kaydını doldur. Eski adayın yeni kuralını eski
  sürümün/raporun altına yazma.
- Bir OHLCV `tradebotu_rule_program_v1` veya kayıtlı context taşıyan
  `tradebotu_rule_program_v2` ve açık finansal profil oluştur. Bağlam türü,
  sembol/kolon, age ve receipt policy denemeden önce kilitlenir; ayrıntılar
  `MARKET_CONTEXT_V7.md`. Program/sepet v2, v7 adapter kullanır. Dil kapsamı
  dışındaki context/model/exit/timeframe için önce bakımcı capability değişimi
  gerekir; farklı lab veya mekanizma adına özel motor açılmaz.
- Sabit rejim bağlamı için `REGIME_LABELS_V1.md` tanımını ve `price_regime_1h`
  bağlamasını kullan. Native ham kaynak kapanışları ve 745 mumluk geçmiş gerekir;
  başlangıç etiket dökümü yalnız teşhistir, strateji/gate girdisi yerine geçmez.
- Farklı coin/yön kurallarını birleştirmek için `tradebotu_rule_portfolio_v1`
  kullan: tam ham alt programlar, aday/sürüm/hash, sembol kapsamı ve bileşen
  önceliğini kilitle. Sepet giriş/çıkış saati ve v2 finansal profil ortaktır;
  farklı saat/çıkışı eski kuralı değiştirerek sessizce eşitleme. Sepet yeni bir
  aday/kayıttır, alt stratejilerin eski PASS'lerini devralmaz. Aynı sembolde
  LONG/SHORT çakışmasında bir net pozisyon ve önkayıtlı öncelik uygulanır.
- Yeni işletim profili `registered_rule_execution_profile_v2` kullanır.
  `max_positions`, `max_positions_per_symbol=1` ve `max_open_stop_risk_pct`
  deneyden önce kilitlenir. Üç coin için üç pozisyon teknik olarak mümkündür;
  bu örnek risk onayı değildir. Aynı anda bekleyen emirler nakit/teminatı iki
  kere kullanamaz. V1 profili tek pozisyon olarak kalır; geçmiş hash çevrilmez.
- UTC/scope/symbol grid'ini ve OHLCV/mark/funding kaynak pin'lerini belirt.
  Context source referansına `context_receipt_artifact` eklenir; actual market
  collector snapshot'ı ayrıca `observed_market_context` girdisidir. Generic
  saat sütunu kanıt değildir. Receipt'siz context diagnostic kalır ve release
  profiline bağlanamaz. V2 sepet alt programları context sözleşmesini de paylaşır.
  Gerçek receipt kanıtı varsa collector'ın committed snapshot'ını yeni dosyaya
  al ve `observed_closed_candle_receipts` olarak kaydet. Bilinmeyen tarihsel
  alım saatleri için sütun uydurma. Receipt'siz replay teşhistir, PIT PASS değil.
- Funding coverage için takvim ve ayrı typed provider cash record kaynağı
  gerekir. Veri tablosu, ikinci tarih listesi veya tahminî 8h sıklık yeterli değil.
- Tam kapanmış yaşam döngüsü hedefleniyorsa study-window cutoff/runoff'unu
  sonuçlara bakmadan önce belirt. Bu stratejiye yeni çıkış eklemez.
- Event release için `execution.forward_observation_policy` süresini ve en az
  80 kapalı işlem eşiğini de önceden belirt. Politika parametre/hash'e bağlanır;
  worker başlangıcı ilk saat sınırında sabitler, süre/bitiş restart'ta değişmez.
  Tamamlanan pencere ve kaliteli strateji ayrı sonuçlardır.
- `bind-rule` çıktısını yeni dosyaya kaydet. `rule-lock-controls` ile 1000 random
  ve 1000 MC dahil protokolü kilitle. Daha küçük sayılar yalnız yazılım testidir.
  `rule-preflight` ile statik kontrol yap, sonra **son** planı `register` et.
  `execution_ready` ile `admission_ready` aynı şey değildir.

Request nesneleri ve komut listesi `DECLARATIVE_PIPELINE.md` içindedir. Genel
v2 template'teki kullanılmayan legacy model-WF/raw-control sözleşmelerini yeni
generic çalışmaya kopyalama; sabit kural forward'ına model refit deme.

## 2. Tek denetlenebilir koşu ve rapor

1. `execute` tam kayıt referansı + roster'daki `trial_id` alır. Önce kalıcı claim,
   sonra ham veri okuma/hesaplama gelir. Hata/kesinti kayıt ve bütçede kalır.
2. `registered_trial_reporting` terminal/sealed raporu üretir. Train diagnostik
   seçim kaydı ile evaluation/holdout/recent hesapları ayrıdır.
3. `--independent` ayrı scalar uygulamanın tüm SIGNAL/NO_SIGNAL/BLOCKED maskesini
   karşılaştırır; üretim kodunun tekrar çalışması bağımsız kanıt değildir.
4. `rule-controls` kayıtlı random/timing/stress/ham-blok MC yaşam döngülerini
   çalıştırır. Rapor successor'ları aynı seçilmiş sonuç için yeni bütçe açmaz.
5. `rule-gates` hesapları mevcut central validator üzerinden aynı immutable
   zincire ekler. Kanıt referansı/human summary/parent birlikte korunur.
6. `validate` sonucundaki sözleşme geçerliliği ile bilimsel kapı statülerini ayrı
   oku. Her FAIL/NOT_VALIDATED/NON_COMPARABLE ölçüm ve gerekçesiyle rapordadır.
   Yazılım testlerinin geçmesi gerçek bir adayın bu kapılardan geçtiği değildir.
7. Uzun koşular (`execute`, `rule-controls`, `rule-gates`) oturumdan bağımsız
   başlatılır; claim edilip sonucu yazılamayan slot tekrar koşturulamadığı için
   terminal/agent oturumunun kapanması bir kontrol slotunu kalıcı olarak yakar:

   ```text
   python tools/detached_job.py start <ad> -- .venv/Scripts/python.exe -m analysis.strategy_factory.research_governance rule-controls <request.json>
   python tools/detached_job.py status <ad>
   ```

   Çıktı/çıkış kodu `.runtime/jobs/<ad>-<UTC>/` altındadır; koşu sürerken Windows
   uykusu engellenir (süreç başına, kalıcı ayar değil). Motor varsayılanı lean
   Backtrader eşdeğeridir; `TRADEBOTU_ENGINE=backtrader` eski motoru zorlar,
   `verify` her koşuda ikisini karşılaştırır.

## 3. Paket ve çalışma zamanı

Exact registered release profilini, değiştirilmemiş trial parametrelerini,
blueprint'i, final protocol report'u ve o raporun ledger'ını kullan. Paketleme
CLI'si bunları legacy varsayılan profile çevirmez. Aday adı motor seçmez.
`runtime_source_hashes` yardımcı zamanlama/adapter/fetch kodunu da bağlar;
yardımcı dosya veya bellekteki kural değişimi eski sürümü sessizce sürdüremez.
Generic CLI dışarıdan metrics/gates override'ı almaz ve runtime safety kanıtı
uydurmaz: exact kaynak/profil/stop/risk/no-live sözleşmesini koddan doğrular;
16 tarihsel kapıdan biri eksikse `SHADOW_PAUSED` çıktısı üretir. Böyle bir çıktı
admitted latest pointer'ı değiştirmez; servera aktarım/aktivasyon yetkisi değildir.

`RuleEconomicObserver` aynı motorla saatlik teşhis veya gözlenen-book olay
yürütmesi, restart/dedup ve tüketilmiş veri düzeltmesinde invalidation sağlar.
`live_trading.rule_worker` buna gerçek collector SQLite okuma/owner/admission
döngüsü bağlar. Bu koşullu paper replay'dir; gerçek borsa fill'i değildir.

## Açık tamamlanma sınırı

Desteklenen 1h OHLCV/kayıtlı v7 bağlam sabit-kural alanı, olay-zamanlı book/kısmi dolum ve tarihli
kademeli cross-margin tasfiye yürütmesi adaydan bağımsızdır. Bağlantı worker'ı
da vardır. Bunlar her düşünülebilir stratejinin desteklendiği veya gerçek
borsanın birebir taklit edildiği iddiası değildir: kayıtlı v7 izin listesi
dışındaki context, öğrenen model/TP/dinamik
çıkış/başka cadence, farklı bileşen saatleri/çıkışları ve aynı sembolde hedge
hâlâ ayrı capability ister. Ham alt programların karma LONG/SHORT sepeti ortak
kayıtlı saat/çıkış ve finansal sözleşme altında desteklenir. Üç ayrı hesabın
kârını toplamak portföy kanıtı değildir; yeni sepet bütün kapılardan geçer.

Gerçek veri şartı kapanmış değildir: tarihsel quote/mark alım saatleri, tam
funding takvimi, dated filter/tier kaynakları yoksa PASS üretilemez. Özellikle
saatlik iki yıllık dosyalar geçmiş book kayıtlarını kendiliğinden içermez.
Yeni aramalar teşhis aşamasında ham mumla ölçülebilir, ancak eksik gerçekler
shadow kabulünde görünür engel olarak kalır. Modelde PASS gerçek fill garantisi
değildir. Her 16 zorunlu kontrol PASS ve runtime safety olmadan shadow yok;
live ayrıca açık yetki gerektirir. Sunucu aktivasyonu yapılmadı.

Yetki ve veri sağlandıktan sonraki operatör girişleri (burada çalıştırılmadı):

```text
python -m live_trading.core.reference_collector --state-dir <capture-dir> --rule-capture
python -m live_trading.rule_worker --bundle <admitted-bundle> --market-db <market.sqlite3> --runtime-dir <unique-runtime> --once
python -m analysis.strategy_factory.research_governance rule-forward <feedback-request.json>
```

`feedback-request` tam olarak `source_report={path,sha256}` ve
`observer_snapshot={path,sha256}` içerir. Kaynak raporun 16 kontrolü PASS ve
runtime sözleşmesi sağlam olmalıdır. Feedback ayrı değişmez rapordur; geçmiş
kanıtı değiştirmez, live'ı açmaz. SQLite snapshot'ı canlı DB dosyasını kopyalayıp
WAL yan dosyasını unutmakla değil `snapshot(new_path)` üzerinden alınır.
