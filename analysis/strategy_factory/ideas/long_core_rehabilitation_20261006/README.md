# LONG CORE — v7’ye sadık taşıma isteği

Bu bir bakımcı yetenek isteği; çalıştırılabilir deney, yeniden onay veya aktife
alma değildir. İnsan 2026-10-06 tarihinde bu kapsamda merkezi yetenek bakımına
açıkça onay verdi. Eski aday/kanıtlar
aynı kalır; türev/taşıma yeni kimlik ve kayıt ister.

Statik teşhis: [kanıt](../../../../work/verification/long_core_v7_capability_feasibility_20261006_v1.json).
SHA256: 3ce0629598ff9d958611a30b12c35579b880b981a7775710eecb31512acb7d14.
Dört ters örnek mevcut program validator’ı tarafından reddedildi; hiç ham piyasa
okuması, yeni PnL hesabı veya trial claim’i yapılmadı.

## Aynı CORE’u korumak için gerekenler

- Kapalı işlem kayıplarına bağlı 48saat pencerede iki kayıp / 48saat bekleme.
- H48 checkpoint’inde önceden tanımlı BTC/SOL koşullarıyla H96’ya uzatma.
- Tam eski feature anlamı: ATR percentile/rank, warmup/min-period, peer ve bağlam
  tarifleri. Genel v7’de olmayan işlemleri yaklaşık değerlerle değiştirmeme.
- Bütün bunların ayrı scalar üreticide, nedensellikte, ham random/timing/stres/
  takvim-blok MC’de, ortak cüzdanda ve runtime/observer’da aynı anlamı taşıması.
- Coin bazlı sepetin mevcut NO_SIGNAL/no-selected-component serialization
  kusurunun kapatılması. AS9 hataları ve tüketilmiş claim’leri korunacak.

Eski özel kayıtlı v2 adaptör ham CORE’u yürütür; genel v7 motor konfigürasyonu
ise extensions=None/loss_pause=False. Bunlar aynı lifecycle değildir. Yeni
bakım bağımsız bir motor, ad-hoc lab veya ayrı kabul sistemi açmayacak.

## Bilimsel sınır

Eski kaynaktaki seçim puanı development+validation toplamıdır; tarihsel kaynak
kodunda sıralama da bu puanı kullanır. Bu, yeni train-only seçimle aynı değildir.
Daha önce görülen dönemler arşivden çıkarılınca bakılmamış OOS olmaz. Olumlu
eski ekonomi sonucu araştırma gerekçesidir; yeni onayın kanıtı değildir.

Risk/stop/kaldıraç/DD sınırları, kaynak snapshot’ları ve eski kayıtlar bu istekte
değişmedi. Tarihsel receipt, tam settlement schedule ve gerçek exchange-event
kanıtını kod üretmez. Her eksik kontrol açık kalır; shadow/live yok.

Onaylanan yetenek işinde önce tam kural sözleşmesi ve ters örnek testleri,
sonra yeni immutable kaynak/strateji kimliği ve sınırlı deney önkaydı yapılır.
Stratejiyi kurtarmak için değerlendirme PnL’sine bakarak eşik değiştirmek veya
eski PASS’i yeni sürüme taşımak bu kapsamda değildir.

Süren AS14 denemelerinin ortak kaynak hash’leri değiştirilmeyecek. Önce yeni,
henüz kayıtlı deneylerin tüketmediği yardımcı modüller/testler hazırlanacak;
ortak üretim bağlantısı mevcut koşuların değişmez kaynak sınırı korunarak yapılacak.
Statik feasibility kanıtı, üretildiği sıradaki onay bekleme durumuyla korunur.

## İlk bakım dilimi — 2026-10-06

Past-only özellik grafiği ve ayrı scalar hesap, checkpoint ölçüm zarfları,
kapanmış net kayıptan bekleme ve kayıtlı politikaya bağlı restart yardımcıları
yazıldı. Sentetik motor stop/funding/48→96saat uyumluluğu dahil 173 test geçti.
Eski hat regresyonunda 111 test ayrıca geçti. Bu sayılar kâr veya bilimsel gate
kanıtı değildir; v8 merkezi entegrasyon henüz tamamlanmadı.

AS14 12/12 terminal yayına ulaşıp özeti mutabık hale getirildikten sonra ortak
portfolio `NO_SIGNAL` seçimi düzeltildi: artık NaN yerine açık `None`/JSON null.
AS9 hata claim’leri tekrar koşulmadı. Eski 82 kaynak dosyasının kayıtlı byte’ları
ayrı denetim snapshot’ında korunuyor. Sonraki koşular yeni kaynak kimliği ister.

Merkezi program/portfolio v3 sözdizimi ve tüm mum sinyal maskeleri artık aynı
`rule_program` sınırında; ayrı scalar oracle ile karşılaştırıldı. Kapanış/uzatma
ölçümlerinin veri zamanı ve checkpoint history ihtiyacı da sözleşmeye bağlı.
İlk dilimdeki hedefli paket 222 test, smoke matrisi 70 test geçti; native boş
seçim regresyonu ayrıca 7/7 geçti. Bunlar aşağıdaki yeni bağlantılardan önceki
yazılım testleridir; CORE kâr kanıtı değildir.

## Tanısal v8 motor bağlantısı — 2026-10-06

Ham v3 kararları aynı fonlanmış motora bağlandı: gerçek açık pozisyondan süre
uzatma, özgün measurement receipt zamanı, kapanmış funding/maliyet-net kayıptan
bekleme. Politika ve tüm checkpoint girdileri engine hash + v3 güvenli codec
içinde; transitive helper hash'leri parametre ve strateji kimliğine de bağlı.
Kontrol runoff'u H48'e değil en uzun H96 yaşam döngüsüne göre ayrılıyor.
Ayrı oracle bütün checkpoint değerlerini ve gerçek cash/outcome/blocked durumunu
hesaplıyor. Yeni native kayıt→claim→ham veri→ledger→bağımsız kanıt→aynı rapor
zinciri test edildi; ilk native+ekonomik paket 30/30 geçti.

Kapanış çıkışının yanlışlıkla sonraki açılışta uygulanması ayrıca düzeltildi;
CORE'un açılış çıkış kuralı korunuyor. Risk, stop, kapılar ve eski kanıtlar
değişmedi. V8 release/observer/runtime ve observed-event yürütme henüz kapalı.
Gerçek CORE recipe/fallback/bağlam migrasyonu ve yeni piyasa koşusu hâlâ yapılacak;
henüz yeni CORE kârı veya strateji PASS'i yok.

## Kural taşıması ve ilk ham denemeler — 2026-10-07

BTC/ETH/SOL bileşenleri ve hash'e bağlı sepet artık açık program-v3 JSON'ları.
Eski tüm eşikler, TR/öncekiATR shock, rank/warmup, EMA, peer median, büyük akış
oranı ve kanonik BASE-volume delta yedeği, H48/H96 ve kapalı nakit-net kayıp
beklemesi korundu. Sentetik bütün özellik/ayrı scalar ve ısınmış karar maskesi
karşılaştırması var. Gerçek tarihsel PIT ve kârın kanıtı değildir.

Yeni 200USDT tek-pozisyon profili bütün eski finansal tavanları korur; v2
sepet sözleşmesinde bunlar ayrıca açık yazılır. Tam kapsam cüzdanı TRAIN'den
başlar, eski eval-başlangıç cüzdanı gibi resetlenmez; bu fark eski +66USDT ile
birebir muhasebe eşitliği iddiasını engeller. Eksik OI kullanan exclusion yeni
katı üç-değerli kuralda BLOCKED; eski permissive NaN davranışı geri açılmadı.

İlk `core_v8_strict_200_single_20261007_v1` claim'i korunur: stop-risk tavanına
rezervi eklemeyi unutan .6% profil geçerli girişleri de reddederdi. Ayrı v2
profilde tavan1.26%, yani margin6% sınırının izin verdiği en düşük equity'de
`(50*(.02+2*.001)+1)/equity` hesabıdır. Eski finansal tavan gevşetilmedi;
sentetik gerçek giriş/çıkış/netcash eski v1 tek-pozisyon profiliyle aynı.
Bu düzeltme PnL görerek eşik seçimi değildir; v1 hatası/claim'i silinmez.

Her iki yeni kayıt ayrı kaynak/strateji kimliğine bağlı; 1000random/1000MC ve
forward/timing/stres protokolü claim'den önce kilitli. Sonuçlar terminal olmadan
kâr/PASS yazılmayacak. Runtime/event/shadow/live kapalı, eski kayıtlar değişmedi.

## Risk bağlama düzeltmesinin devamı — 2026-10-07

V1/v2 terminal raporları korundu. V2'de 698 ham sinyal vardı, fakat ikinci
işlem sırasında `open_stop_risk` 1.425244% ile 1.26% tavanını aştı; 684 sonraki
motor sinyali kalıcı risk duruşuyla bloke oldu. İki TRAIN işleminde net -0.825044
USDT, evaluation'da işlem yok. Bu, tam kapsam LONG performans ölçümü değildir.
Giriş maliyet sınırının tam işlem ömründe bağlayıcı olmadığı iddiam yanlıştı:
motor mark-to-trigger hesabında açık kârın stopa geri verilmesini de sayar.

V3 eski tek-pozisyonlu `fixed_margin_mark_stop_cash_funding_v1` finansal
sözleşmesini **açık** `explicit_single_position_v1_compatibility` politikasıyla
bağlar. Yeni limit icat edilmez; v1'in kaldıraç/stop/DD/margin/exposure/funding
değerleri korunur. Bu yalnız diagnostik v3 sepet için opt-in'dir; v1 profil
çoklu pozisyona veya release/shadow'a yükseltilmez. Her iki sınır (plan ve
motor) sessiz/yanlış uyumluluk bayrağını reddeder; politika motor hash'inde,
kilitli parametrelerde ve yeni strateji kimliğinde taşınır. Aynı v1/v2 kayıt
ve eşikler yeniden yazılmaz; üçüncü yeni kayıt açıldı, sonucu henüz yok.

Süre teşhisinde yorumlayıcı sayısal kopyadan önce çok büyük `DataFrame.attrs`
provider listelerini gereksiz deep-copy ediyordu. Aynı 480 mum/100000 source
sentetik cProfile ölçümü 4.725s → 0.398s; yalnız bu fonksiyon için yaklaşık
11.9x. Karar/uygunluk ve input immutability ters örneği geçti. Bu, bütün
tarihsel pipeline için süre veya kâr garantisi değildir.

## Sıfırdan koşunun terminal sonucu — 2026-10-07

İnsanın açık restart talebiyle `core_v8_strict_200_single_20261007_restart_v4`
aynı v3 strateji/kural/veri/profil kimliğiyle tamamlandı. Kesilen v3 claim'i
ERROR olarak kayıtta kalır; tekrar çalıştırılmadı. Yeni temel koşu 698 ham
sinyalden 19 işlem açtı; 200 → 182,046015 USDT, net -17,953985 USDT,
saatlik DD %10,115135. 14 Mart 2024'te toplam DD duruşu sonraki girişleri
kapattı; bütün işlemler TRAIN'de, evaluation/holdout/recent işlemi sıfır.

Bu, önceki v2'nin icat edilmiş aggregate-risk tavanı değil, özgün DD sınırıdır.
Ancak saatlik advers fiyat-extreme stop modeli gerçek exchange fill değildir.
Gerçek veri zamanı/dolum kanıtı ve WF/random/timing/MC/stres kapıları eksiktir;
REPORT_CONTRACT_PASS strateji PASS'i değildir, shadow/live kapalıdır.
Terminal reporter'ın statik MC açıklaması hesap yapıldığını yanlış söylüyor;
bu koşuda 1000 MC veya random çalıştırılmadı, eski rapor değiştirilmedi.
Tam sayılar ve açıklama düzeltme notu:
[sonuç](../../../reports/long_core_restart_20261007_v4.md).

## İnsan talebiyle risk duruşu teşhisi — 2026-10-07

Yeni `core_v8_risk_ceiling_diagnostic_20261007_v1` temel koşusu tamamlandı.
Literal risk-off desteği yok: yedi yüzde tavanı ayrı profilde100% yapıldı,
stop/sizing/sermaye/funding/kayıp beklemesi/tekpozisyon ve90kodhash'i aynı.
Bu yolda risk ihlali/duruşu oluşmadı.196işlem,200→218,102276USDT,net+18,102276;
DD19,616502%. Evaluation143işlem,+54,643969USDT,PF1,609539;
holdout21/-9,429763 ve son120gün30/-13,440992USDT.
3PASS/2FAIL/11NOT_VALIDATED; gerçek kontrol koşuları henüz yok, shadow/live yok.
Eski v4'ün19işlemdekiDD duruşu işlem sayısını kesmişti; tavanları kaldırmak
sondönem zayıflığını çözmedi. Yeni risk profili güvenli/shadow profili değildir.
[Karşılaştırma ve tam kanıt](../../../reports/long_core_risk_ceiling_diagnostic_20261007_v1.md).
