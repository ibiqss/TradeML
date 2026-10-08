# BTC / ETH / SOL için 100 araştırma hipotezi

Tarih: 2026-10-04. Durum: **IDEA_MAP / NOT_ACCEPTANCE**. Bu katalog kullanıcının geniş
bir başlangıç evreni isteği için hazırlanmıştır. Hiçbir satırda backtest,
kârlılık, bağımsız doğrulama veya shadow kabulü sonucu yoktur. Bir deney kaydı,
blueprint, kilitli bütçe veya otomatik arama talimatı değildir.

İlk önerilen 12 fikrin tek sabit LONG/SHORT tarifleri iki ayrı turda çalıştırıldı
ve 2026-10-05 tarihinde [arşive alındı](../../../archive/mechanism_screen_round1_20261005/README.md).
Toplam 48 deneme korunur; train-only kısa liste çıkmadı. Bu sonuçlar yalnız
bu tam tarifler içindir, ailelerin tüm varyantları için hüküm değildir.
Bu katalog yeni yönü tartışmak için aktif kalır; diğer sorular çalıştırılmış
veya onaylanmış sayılmaz. Tarihsel sonuç otoritesi arşivde bağlantılanan
değişmez kayıt/raporlardır; fikir tablosuna PASS taşınmaz.

Buradaki 100 satır ayrı araştırma sorularıdır; **100 bağımsız ekonomik mekanizma**
oldukları iddia edilmez. Bazıları aynı davranışın farklı koşullarını sorgular ve
aynı araştırma ailesinde birlikte muhasebeleştirilmelidir. LONG/SHORT aynalama,
coin değiştirme veya yalnız pencere/eşik değiştirme yeni fikir sayılmamıştır.
Başlıklar okunabilir gruplardır; arama evreninin büyüklüğüne üst sınır koymazlar.

Öneriler kaynaklardaki kavramlardan ve BTC/ETH/SOL kapsamı için kendi
hipotezlerimizden türetilmiştir. Bir makalenin 100 stratejisinin kopyası değildir.
Kaynakların dönem, piyasa ve zaman ölçeği bulguları bizim saatlik vadeli işlem
adaylarımıza taşınmış başarı kanıtı sayılmaz. Özellikle fiyat/hacim örüntüsü,
aktör niyetini veya likidasyon gerçekleştiğini tek başına kanıtlamaz.

## Veri ve hat sınıfları

| Kod | Anlamı | Fikir sayısı |
| --- | --- | ---: |
| O | Sinyal taslağı tek sembolün 1h OHLCV verisiyle mevcut kural dilinde ifade edilebilir görünüyor. İlk 12 için exact programlar yazılıp koşuldu; diğer satırlarda tam program henüz yazılmadı veya derlenmedi. | 54 |
| T | OHLCV ve deterministik takvim/saat bilgisi yeterli olabilir; mevcut dilde saat/takvim operatörü yok, sürümlü yetenek eklemek gerekir. | 5 |
| X | Ek piyasa/context verisi, zamanına bağlı veri birleştirme ve/veya farklı yürütme yeteneği gerekir. Bu katalogda veri kapsamı doğrulanmadı. | 41 |

O sınıfı yalnız **sinyalin ifade edilebilirliği** hakkında ön değerlendirmedir.
O sınıfında da point-in-time mum erişimi, mark, funding, book, tarihli borsa
kuralları ve bütün zorunlu kapılar ayrıca kanıtlanmalıdır. Funding'in maliyet
olarak işlenebilmesi, funding/OI'nin giriş sinyali olarak kullanılmasını
desteklediğimiz anlamına gelmez. Mevcut yetenek sınırı
[DECLARATIVE_PIPELINE](../../../docs/DECLARATIVE_PIPELINE.md) içindedir.

Tablodaki yön ve koşullar taslaktır. Kesin pencere/eşik, tetik sırası,
setup/confirmation/invalidation, stop, süreli çıkış ve sizing tam blueprint'te
koşudan önce kilitlenecek. Bir fikrin doğal çıkışı dinamik/TP ise mevcut sabit
çıkış onun eşdeğeri diye gösterilmez; ayrı tanım veya yetenek gerektirir.

## 1. Trend ve bilgiyi fiyatlama — M001–M008

Gerekçe: fiyatın yeni bilgiyi zamana yayılarak yansıtması araştırılabilir.
Trend literatürü ve kripto momentum bulguları aileyi araştırmak için gerekçe
verir; aşağıdaki saatlik tarifler bizim yeni hipotezlerimizdir.
[Time Series Momentum](https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum),
[Risks and Returns of Cryptocurrency](https://www.nber.org/papers/w24877).

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M001 | Mutlak momentum | Geçmiş pencerenin getirisi belirgin yönlü olduğunda sonraki yürütülebilir işlemler aynı yönde avantaj taşır mı? | O |
| M002 | Hareketin yön verimliliği | Net fiyat değişimi / toplam mutlak değişim yüksekse, zikzaklı aynı büyüklükteki harekete göre devam daha güçlü mü? | O |
| M003 | Birkaç ölçekte trend uyumu | Kısa, orta ve uzun EMA eğimleri aynı yöne geldiğinde trend yönünde işlem maliyet sonrası avantajlı mı? | O |
| M004 | Gövde baskısının sürekliliği | Mum gövdelerinin yönlü toplamı, mutlak gövde toplamına göre baskınsa takip eden hareket aynı yönde sürer mi? | O |
| M005 | Momentum hızlanması | Kısa dönem getirisi uzun döneme göre hızlanırken fiyat aşırı uzamamışsa devam işlemi avantajlı mı? | O |
| M006 | Yataylıktan ilk yön oluşumu | Uzun pencere nötrken kısa pencerede belirgin yön ve kapanış teyidi oluşması yeni trendin başlangıcını yakalar mı? | O |
| M007 | Şok sonrası fiyat sürüklenmesi | Normal oynaklığa göre büyük yönlü mumdan sonra takip mumu kazanımı korursa aynı yönde hareket sürer mi? | O |
| M008 | Yavaş trendin yön değiştirmesi | Önceden düz veya ters yöndeki yavaş ortalama eğimi, hızlı fiyat yapısıyla birlikte yön değiştirince devam var mı? | O |

## 2. Trend içindeki geri çekilme — M009–M016

Gerekçe: geçici karşı akım, devam eden hareket içinde daha uygun giriş
oluşturabilir. Bunlar trend ailesinin koşullu hipotezleridir; ekonomik
bağımsızlıkları sonuçlara bakmadan varsayılmaz.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M009 | Oynaklığı azalan geri çekilme | Yönlü hareket sonrası karşı yöndeki mum aralıkları daralır ve fiyat trend yönüne dönerse devam avantajı var mı? | O |
| M010 | Hacmi azalan geri çekilme | Trend yönüne karşı hareketin hacmi önceki itkiye göre düşükken geri dönüş teyidi daha iyi giriş verir mi? | O |
| M011 | Ortalama geri kazanımı | Yönlü yavaş trend içinde kısa ortalamanın kaybedilip yeniden kazanılması devam hareketini yakalar mı? | O |
| M012 | Kırılan bandın yeniden testi | Önceden kilitli bakış penceresinin sınırı kırılıp sonraki mumlarda bu sınıra dönülür ve dışarıda kapanılırsa devam var mı? | O |
| M013 | İki aşamalı düzeltmenin sonu | Sabit geçmiş mum dizisinde iki karşı hareket arasında zayıf tepki görülüp son karşı hareket geri alınınca trend sürer mi? | O |
| M014 | Sığ düzeltme | Önceki yönlü fiyat değişiminin küçük kısmını geri veren düzeltme, derin düzeltmeden daha iyi devam işlemi üretir mi? | O |
| M015 | Kısa momentumun yeniden başlaması | Uzun momentum yönünü korurken tersleşen kısa momentum tekrar onun yönüne döndüğünde avantaj var mı? | O |
| M016 | Karşı mum gövdesinin geri alınması | Trend içindeki büyük karşı mumun gövdesi sonraki kapanışla geri alınınca trend yönünde devam gelir mi? | O |

## 3. Kırılım ve aralık dışına yerleşme — M017–M024

Gerekçe: dar veya uzun süre korunmuş bir fiyat bandından çıkış yeni dengeye
geçişi gösterebilir. Bant yalnız karar anındaki geçmişten kurulur; ileride
görülen tepe/dip kullanılamaz. Geometrik örüntülerin otomatik ve açık tanımı için
[Lo, Mamaysky ve Wang](https://www.nber.org/papers/w7613) yöntemsel örnektir;
çalışma bu kripto tariflerini doğrulamaz.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M017 | Geçmiş kanal kırılımı | Kapanış, mevcut mumu içermeyen geçmiş yüksek/düşük bandını aşınca yeni yön maliyet sonrası sürer mi? | O |
| M018 | Sıkışmış banttan çıkış | Geçmiş fiyat aralığı daralmışken dışarıdaki ilk teyitli kapanış daha kalıcı yönlü hareket üretir mi? | O |
| M019 | İç mumdan çıkış | Önceki mumun tamamen içinde kalan mumdan sonra dış sınırın kapanışla aşılması devam avantajı verir mi? | O |
| M020 | Birkaç mumluk iç içe sıkışma | Sabit geçmiş mum dizisinin aralıkları birbirinin içine daralırken ortak sınırın aşılması anlamlı mı? | O |
| M021 | Hacim teyitli kırılım | Bant dışı kapanış hacmi yakın geçmiş ortalamasını aşınca kırılım düşük hacimli olana göre daha dayanıklı mı? | O |
| M022 | Bandın dışında kabul | Aynı geçmiş bandın dışında birkaç kapanış tutunması, ilk kırılımı hemen almaya göre daha iyi devam işlemi verir mi? | O |
| M023 | İlk reddin ardından tekrar kırılım | İlk çıkış geri dönmüşken sonraki deneme daha güçlü kapanışla aynı sınırı aşarsa ikinci deneme avantajlı mı? | O |
| M024 | Oynaklığa göre anlamlı mesafe | Bandın ötesindeki kapanış mesafesi geçmiş tipik mum aralığına göre büyük ve kapanış güçlü olduğunda devam var mı? | O |

## 4. Başarısız kırılım ve yön reddi — M025–M032

Gerekçe: yeni fiyat bölgesinin kabul görmemesi ters yönde hareket oluşturabilir.
Fitil veya başarısız kapanış, stop avlandığını ya da tasfiye gerçekleştiğini
kanıtlamaz. Trend ve ters yönlü adayların seçimi aynı aile deneme geçmişinde
görünür kalmalıdır.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M025 | Fitille aşılan bandın reddi | Fiyat geçmiş bandı mum içinde aşar fakat içinde kapanırsa, aşma yönünün tersine işlem avantajlı mı? | O |
| M026 | Kırılım kapanışının geri alınması | Bant dışında kapanan fiyat sonraki mumda yeniden içeri girince ters hareket ilk fitil reddinden farklı mı? | O |
| M027 | Yeniden testte kaybedilen seviye | Başarılı görünen kırılımın yeniden testinde bandın içi kabul edilirse ters yönde devam var mı? | O |
| M028 | Tekrarlanan başarısız deneme | Aynı geçmiş sınıra birkaç girişim sonuçsuz kalıp fiyat uzaklaşmaya başlayınca ters yönlü avantaj güçlenir mi? | O |
| M029 | Zayıf katılımlı kırılımın sönmesi | Düşük hacimli bant çıkışı hızla geri alındığında ters işlem, sıradan kırılım reddinden daha iyi mi? | O |
| M030 | İki sınırın da reddedilmesi | Mum önceki bandın iki ucunu aşar, içinde kapanır ve sonraki mum son itkiyi reddederse ters yönde avantaj var mı? | O |
| M031 | Başarısız kırılımın başlangıcına dönüş | İçeri dönen fiyat kırılım mumunun başlangıç gövdesini de kaybedince ters hareket devam eder mi? | O |
| M032 | Yeni uçta azalan momentum | Yönlü trend yeni fiyat ucunu yaparken sabit kısa-pencere momentumu önceki itkiye göre zayıflar ve dönüş teyitlenirse avantaj var mı? | O |

## 5. Ortalamaya dönüş ve geçici fiyat baskısı — M033–M040

Gerekçe: geçici baskıyla oluşan uzaklaşma, trendin yerleşmediği koşullarda geri
dönebilir. Ortalama ve uç ölçüleri yalnız geçmişten hesaplanır. Yakın fikirlere
farklı isim vermek bağımsız keşif sayılmaz; bu blok birlikte araştırılır.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M033 | Standartlaştırılmış fiyat uzaklığı | Düz geçmiş ortalamadan birkaç geçmiş standart sapma uzaklaşılıp dönüş teyidi görülünce karşı işlem avantajlı mı? | O |
| M034 | Yavaş ortalamaya aşırı uzaklık | Fiyat yavaş EMA'dan tipik aralığa göre çok uzak ve kısa ivme sönüyorsa karşı işlem avantajlı mı? | O |
| M035 | İlerlemeyen dalgalı fiyat | Mumlar geniş olduğu halde net fiyat ilerlemesi düşükse son bant ucundaki reddin ardından geri dönüş var mı? | O |
| M036 | Biriken uç fitiller | Aynı yönün uç fitilleri tekrar ederken kapanışlar ilerlemiyorsa karşı yöndeki ilk teyit avantaj verir mi? | O |
| M037 | Şokun hemen geri alınması | Büyük yönlü mumun kazanımı takip kapanışıyla geri alınırsa şok yönünün tersine işlem avantajlı mı? | O |
| M038 | Düşük hacimli taşma | Geçmişe göre büyük fiyat uzaklaşması düşük hacimle oluşup duraklayınca karşı hareket daha olası mı? | O |
| M039 | Düz trendde bant ucu dönüşü | Yavaş eğim nötr ve bant istikrarlıyken sınırdan içeri dönüş, trendli aynı olaydan farklı mı? | O |
| M040 | Hacim ağırlıklı fiyat merkezine dönüş | `sum(close*volume)/sum(volume)` merkezinden uzaklaşıp yönünü geri çeviren fiyat karşı işlem avantajı verir mi? Bu merkez gerçek trade VWAP değildir. | O |

## 6. Oynaklık dinamikleri — M041–M047

Gerekçe: oynaklık hareketin devamı, sönmesi veya işlem maliyetine ilişkin bilgi
taşıyabilir. Oynaklık tek başına işlem yönü vermez; her satır bir yönlü teyit
ister. Bunların bazıları ana sinyalin koşullu filtresi olarak değerlendirilebilir.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M041 | Düşükten yükseğe oynaklık geçişi | Kısa getiri oynaklığı uzun tabana göre düşükken yükselmeye başlar ve fiyat yön oluşturursa devam var mı? | O |
| M042 | Yüksek oynaklıkta yön verimliliği | Oynaklık yüksek fakat net/toplam mutlak hareket oranı da yüksekse trend takibi hâlâ avantajlı mı? | O |
| M043 | Şok sonrası oynaklığın sönmesi | Oynaklık şokundan sonra mum aralıkları küçülür ve fiyat ilk hareketi geri almaya başlarsa dönüş avantajı var mı? | O |
| M044 | Oynaklıkla birlikte ivme artışı | Getiri oynaklığı yükselirken aynı yöndeki fiyat ivmesi de artıyorsa hareket daha kalıcı mı? | O |
| M045 | Tek yönlü dalgalanma baskısı | Geçmiş negatif/pozitif getirilerin ayrı büyüklükleri belirgin dengesizken fiyat bu baskı yönünü teyit ederse avantaj var mı? | O |
| M046 | Geniş aralık, küçük gövde | Aralık normalden geniş fakat gövde küçükse sonraki mumun reddettiği uç yönün tersine işlem avantajlı mı? | O |
| M047 | Mum aralığı ve kapanış oynaklığı ayrışması | Intrabar aralıklar büyürken kapanış değişimleri düşük kalırsa son uç fiyatın reddi geri dönüşü öngörür mü? | O |

## 7. Hacim ve fiyat tepkisi — M048–M054

Gerekçe: katılımın fiyatı ne kadar ilerletebildiği araştırılabilir. OHLCV ile
agresif alıcı/satıcı, gerçek order-flow imbalance veya defter absorbsiyonu
ölçülmez. İşaretli mum hacmi yalnız açıkça etiketlenmiş bir proxy'dir.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M048 | Hacim ve fiyatın birlikte büyümesi | Hacim normalin üstüne çıkarken yönlü kapanış ilerlemesi de güçlü olduğunda hareket sürer mi? | O |
| M049 | Büyük hacim, zayıf ilerleme | Hacim artmasına rağmen fiyat ilerleyemez ve ters kapanış gelir ise karşı işlem avantajlı mı? | O |
| M050 | Zayıf katılımlı karşı tepki | Güçlü düşüş/yükselişin ardından ters tepki hacimsiz kalıp tekrar reddedilirse ilk hareket sürer mi? | O |
| M051 | Hacim zirvesi sonrası reddedilen itki | Anormal hacimli itkiyi takip kapanışı geri alırsa ilk itkinin tersine işlem avantajlı mı? | O |
| M052 | Fiyat ilerlerken azalan hacim | Yeni uç fiyatlara rağmen hacim katılımı azalır ve dönüş teyitlenirse trend sonu avantajı var mı? | O |
| M053 | Katılımın yeniden başlaması | Birkaç düşük hacimli ve dar mumun ardından hacim artıp fiyat yerel bandı terk ederse yönlü avantaj var mı? | O |
| M054 | Mum yönüyle ağırlıklı hacim baskısı | `(close-open)/(high-low)*volume` geçmiş toplamı yönlü baskı gösterirken fiyat teyidiyle devam var mı? Sıfır aralık bloke edilir. | O |

## 8. Takvim, seans ve planlı saatler — M055–M060

Gerekçe: kripto sürekli işlem görse de katılım gün/saat içinde değişebilir.
[Hansen, Kim ve Kimbrough](https://arxiv.org/abs/2109.12142) oynaklık/hacim
periyodikliğini inceler; bu, bir saat için yönlü kâr kanıtı değildir. Saat
seçimi de denemedir. UTC/DST ve bilinen olay takvimi koşudan önce sabitlenir.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M055 | Saatlere göre farklı momentum kalıcılığı | Aynı momentum kuralının devamı önceden tanımlanan UTC katılım dilimlerinde değişiyor mu? | T |
| M056 | Hafta sonu geçici fiyat uzaklaşması | Hafta sonu düşük katılımda oluşan ve reddedilen taşmaların dönüş avantajı hafta içine göre farklı mı? | T |
| M057 | Hafta sonundan hafta içine geçiş | Hafta sonu biriken bandın ilk hafta içi katılım artışıyla kırılması yönlü avantaj taşır mı? | T |
| M058 | ABD seansı başlangıç tepkisi | DST uyumlu önceden bilinen ABD açılış aralığındaki itkinin sonraki kapalı mum teyidi devamı öngörür mü? | T |
| M059 | Funding saatindeki baskının çözülmesi | Gerçek tarihli settlement takvimi çevresindeki fiyat baskısı ödeme sonrası teyitli dönüş üretir mi? Sabit 8 saat varsayılmaz. | X |
| M060 | Ay sonu pozisyon akımının devamı | Önceden tanımlanan ay sonu penceresinde belirginleşen yönlü akımın sonraki saatlerde farklı kalıcılığı var mı? | T |

## 9. Coinler arası bilgi ve göreli güç — M061–M070

Gerekçe: coinler ortak etkenler taşıyabilir; bazıları bilgiyi daha erken
fiyatlayabilir veya farklı dayanıklılık gösterebilir.
[Common Risk Factors in Cryptocurrency](https://www.nber.org/papers/w25882)
geniş bir kripto kesitini inceler. Üç coin, o evrenin istatistiksel veya
long-short portföy eşdeğeri değildir. Mevcut çoklu-sembol cüzdanı, sinyal için
zamanına bağlı çapraz-sembol veri join desteğini kendiliğinden sağlamaz.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M061 | BTC'nin gecikmeli aktarımı | Önceden ulaşmış BTC hareketini henüz izlemeyen ETH/SOL kendi teyidini verdiğinde aynı yönde avantaj var mı? | X |
| M062 | ETH kaynaklı göreli hareket | BTC nötrken ETH'de başlayan ve SOL'da henüz görülmeyen hareket, SOL teyidi sonrası aktarılıyor mu? | X |
| M063 | Sepet genişliğiyle teyit | Bir coinin yerel sinyali diğer iki coinin yönlü katılımıyla birlikteyken daha güvenilir mi? | X |
| M064 | Göreli liderliğin devamı | Önceden sabitlenmiş üçlü içinde en güçlü geçmiş göreli getiriye sahip coin sonraki dönemde üstünlüğünü koruyor mu? | X |
| M065 | Geciken coinin yetişmesi | Ortak yönlü hareket sırasında geride kalmış coin kendi kırılımını verdiğinde liderlere yetişiyor mu? | X |
| M066 | Ortak etkenden ayrışmanın dönüşü | Yalnız train'de tahmin edilmiş beta ile hesaplanan coin artık getirisi aşırıysa teyitli dönüş var mı? Rolling fit/join gerekir. | X |
| M067 | Korelasyon kopuşunda yeni yön | Geçmiş ilişki zayıflayıp göreli fiyat ayrışması hızlandığında yeni ayrışma mı sürüyor, dönüş mü geliyor? Alternatifler birlikte kayıt edilir. | X |
| M068 | Ortak şokun gecikmeli yayılması | İlk coindeki büyük şok diğerinde henüz fiyatlanmamış ve ikinci coin yön teyidi vermişse gecikmeli aktarım var mı? | X |
| M069 | Düşüşte göreli dayanıklılık | Ortak piyasa düşerken kaybı sınırlı kalan coin, piyasa dengelenip kendi teyidini verdiğinde daha iyi toparlanıyor mu? | X |
| M070 | Liderlik değişiminin aktarımı | ETH/BTC göreli güç yön değiştirdiğinde SOL'un sonraki teyitli hareketi yeni liderliği izliyor mu? | X |

## 10. Funding, açık pozisyon ve kaldıraçlı kalabalık — M071–M080

Gerekçe: kaldıraç talebi ve pozisyon birikimi devam veya çözülme yaratabilir.
[Crypto carry](https://www.bis.org/publications/working-paper-1087-crypto-carry)
vadeli-spot farkının ekonomik sürücülerini inceler; dated futures basis,
perpetual funding ve ödenmiş funding birbirinin yerine kullanılamaz. Açık
pozisyon artışı tek başına yeni LONG sayısını göstermez; her kontratın iki tarafı
vardır. Funding oranının sinyal saatinde gerçekten yayımlanmış hali gerekir.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M071 | Pozitif funding'de duran yükseliş | Yayımlanmış funding tarihsel olarak yüksekken fiyat yükselmeyi bırakıp aşağı teyit verirse ters işlem avantajlı mı? | X |
| M072 | Negatif funding'de toparlanan fiyat | Funding belirgin negatifken fiyat daha fazla düşemeyip yukarı teyit verirse toparlanma avantajı var mı? | X |
| M073 | Artan funding, azalan fiyat ivmesi | Funding baskısı büyürken aynı yöndeki fiyat kazanımı sönüp tersleşirse kalabalığın çözülmesi avantaj yaratır mı? | X |
| M074 | Funding yön değişimiyle fiyat kabulü | Funding işareti değişirken fiyat aynı yöndeki yeni bölgede tutunursa yeni eğilim devam ediyor mu? | X |
| M075 | Fiyat hareketine eşlik eden OI artışı | Fiyat bandı aşarken zamanında bilinen OI artışı, OI'nin düz olduğu kırılıma göre devamı güçlendiriyor mu? | X |
| M076 | OI düşerken hızlanan fiyat | OI azalırken güçlü yönlü fiyat hareketi yaşanıp sonraki teyit zayıflarsa hareketin tersine avantaj var mı? | X |
| M077 | OI artışıyla aşağı yönde baskı | OI büyürken fiyat aşağı ilerleyip toparlanma girişimi reddedilirse düşüş devamı sıradan momentumdan farklı mı? | X |
| M078 | Fiyat düşüşü ve OI çözülmesinden toparlanma | Büyük fiyat kaybıyla OI hızla azalıp ardından fiyat istikrar kazanırsa yukarı teyit avantajlı mı? | X |
| M079 | Dar bantta pozisyon birikmesi | Fiyat dar banttayken OI artıyor ve sonra yönlü kabul oluşuyorsa kırılım daha kalıcı mı? | X |
| M080 | Hesap oranı ile gerçekleşen akım ayrışması | Venue'nin LONG/SHORT hesap oranı ile gerçek taker akımı ters düşüp fiyat teyidi gelirse hangi taraf öngörü taşıyor? Hesap oranı pozisyon hacmi değildir. | X |

## 11. Spot, vadeli basis ve opsiyon bilgisi — M081–M086

Gerekçe: farklı enstrümanlar fiyat talebi, risk algısı veya katılım hakkında
bilgi taşıyabilir. Basis ayrışmalarına ilişkin piyasa yapısı örneği
[Makarov ve Schoar](https://personal.lse.ac.uk/makarov1/index_files/CryptocurrencyMarkets.pdf)
ve [BIS](https://www.bis.org/publications/working-paper-1087-crypto-carry)
çalışmalarındadır. Aşağıdakiler yönlü perpetual sinyal hipotezleridir; iki-bacak
cash-and-carry kârı veya opsiyon satışı uygulanmış değildir.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M081 | Perpetual'ın spotu aşırı izlemesi | Perpetual-spot farkı büyürken spot yükselişi teyit etmez ve yerel fiyat reddedilirse geri dönüş avantajı var mı? | X |
| M082 | Spot kaynaklı fiyat hareketi | Önce spotta görülen ve alınma saati bilinen hareket perpetual teyidi sonrası yerel devamı öngörüyor mu? | X |
| M083 | Vadeli eğrisinin stres vermesi | Vadesi ve finansman maliyeti düzeltilmiş futures eğrisi anormal değişirken fiyat teyidi yönlü risk sinyali verir mi? | X |
| M084 | Zımni ve gerçekleşen oynaklık ayrışması | Zamanında alınan opsiyon IV'si gerçekleşen oynaklığa göre yükseldiğinde aynı ham fiyat sinyalinin getirisi/risk dağılımı değişiyor mu? | X |
| M085 | Opsiyon skew stresinin çözülmesi | Aşağı risk skew'u aşırı artıp sonra normalleşirken fiyat toparlanması daha kalıcı mı? Saat, vade ve moneyness sabitlenir. | X |
| M086 | Vade sonrasında dar bandın çözülmesi | Önceden bilinen expiry/strike OI çevresinde daralan fiyatın expiry sonrası teyitli çıkışı farklı mı? Dealer gamma bilinmiş sayılmaz. | X |

## 12. Emir akımı, likidite ve tasfiye olayları — M087–M094

Gerekçe: gerçekleşen agresif akım ve defter olayları fiyatı etkileyebilir.
[Cont, Kukanov ve Stoikov](https://arxiv.org/abs/1011.6402) kısa zaman ölçeğinde
hisse emir defterini inceler. Etkinin saatlik kripto sinyalinde sürmesi ayrı
hipotezdir. Daha kısa saat/gerçek queue/hedge gerektiren tanım mevcut saatlik
yürütmenin eşdeğeri sayılmaz. Tek bir duvar veya fitil aktör niyeti kanıtı değildir.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M087 | Gerçek emir akımı dengesizliği | Zamanında gözlenen ekleme/iptal/işlem akımının fiyat yönündeki dengesizliği saatlik teyit sonrası devamı öngörüyor mu? | X |
| M088 | Agresif alıma rağmen ilerlemeyen fiyat | Gerçek taker alım baskısına rağmen fiyat ilerlemez, sonra satış ve aşağı teyit gelirse ters işlem avantajlı mı? | X |
| M089 | Agresif akımın yön değiştirmesi | Süregelen taker baskısı tersine döner ve fiyat yeni yönü kabul ederse sonraki hareket kalıcı mı? | X |
| M090 | Defter desteğinin gerçekten çekilmesi | Birkaç gözlem boyunca süren derinlik desteği çekilip fiyat aynı yönde kırılırsa takip avantajı var mı? | X |
| M091 | İşlem sonrası likiditenin yenilenmesi | Yoğun agresif işlemlere rağmen aynı fiyat tarafında likidite yenilenir ve spread normalleşirse teyitli dönüş var mı? | X |
| M092 | Tasfiye akımının tükenmesi | Doğru venue/kontrat tasfiye akımı ve OI çözülmesinden sonra akım azalır, fiyat dengelenirse toparlanma avantajlı mı? | X |
| M093 | Tasfiye zincirinin devamı | Tasfiye yoğunluğu sürerken likidite çekilir ve fiyat yeni bandı kabul ederse ilk şok sonrası devam avantajı var mı? | X |
| M094 | Başka venue'deki likidite olayının aktarımı | Önce ulaşan dış-venue defter/akım şoku yerel fiyatın sonraki teyitli yönünü öngörüyor mu? İki tarafta saat/latency kanıtı gerekir. | X |

Tasfiye satırlarında tarihsel COIN-M öğretici etiketler ve eksik USD-M
`forceOrder` snapshot'ları tam USD-M tasfiye akımı diye kullanılamaz. Kaynak
adı aynı görünse bile venue, kontrat, kapsam ve gözlenme zamanı ayrı denetlenir.

## 13. Dış akımlar, makro ve coin olayları — M095–M100

Gerekçe: yeni bilgi, sermaye akımı veya arz değişimi fiyatı etkileyebilir.
[The Crypto Cycle and US Monetary Policy](https://www.elibrary.imf.org/view/journals/001/2023/163/article-A001-en.xml)
makro bağlantı için; [Liu ve Tsyvinski](https://www.nber.org/papers/w24877)
dikkat değişkenlerini araştırmak için kaynak sağlar. Kaynaklar aşağıdaki ETF,
on-chain, stablecoin veya unlock tariflerini onaylamaz; bunlar yeni önerilerdir.
Gerçek ilk yayın/elde edilme zamanı bilinmeyen geçmiş veri point-in-time PASS
üretemez. Revizyonlar ve sonradan etiketlenen adresler geriye taşınamaz.

| ID | Fikir | Ölçülebilir koşul ve beklenen davranış | Hat |
| --- | --- | --- | --- |
| M095 | ETF akımı sonrası gecikmeli fiyat kabulü | Gerçek ilk yayın saati bilinen net ETF akımı, yayından sonraki BTC fiyat teyidiyle yönlü avantaj veriyor mu? ETH ayrı kapsamdır. | X |
| M096 | Makro sürprizin gecikmeli aktarımı | İlk yayımlanan makro sürpriz ve önceden mevcut beklenti sonrası kripto teyidi, açıklama sonrası hareketi öngörüyor mu? Revize veri kullanılmaz. | X |
| M097 | Stablecoin piyasa stresinin aktarımı | Zamanında gözlenen peg sapması ve piyasa likiditesi bozulması, kripto aşağı teyidiyle risk-off hareketi öngörüyor mu? | X |
| M098 | Borsaya on-chain giriş ve fiyat reddi | O anda bilinen adres etiketleriyle gözlenen net coin girişi sonrası yükseliş reddi aşağı yönde avantaj veriyor mu? | X |
| M099 | Dikkatin ilk artışı | Revizyonsuz ilk yayın/elde edilme saati bilinen arama veya haber ilgisi, yatay fiyatın yönlü kabulüyle yeni hareketi öngörüyor mu? | X |
| M100 | Önceden bilinen arz açılışı | Karar anında yayımlanmış unlock/arz takvimi çevresindeki fiyat baskısı, olay sonrası akım ve fiyat teyidiyle devam/dönüş veriyor mu? Uygun coin kapsamı gerekir. | X |

## Kaynak haritası ve kullanımı

1. [151 Trading Strategies — Kakushadze ve Serur](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3247865): geniş varlık/yaklaşım haritası. Sayfa özeti incelendi; bütün kitabın/formüllerin incelendiği iddia edilmez. Hisse, tahvil, opsiyon ve arbitraj tarifleri saatlik perpetual'a doğrudan kopyalanmadı.
2. [101 Formulaic Alphas — Kakushadze](https://arxiv.org/abs/1601.00991): fiyat/hacim tabanlı sistematik tariflerin varlığı için örnek. Formüller burada çoğaltılmadı; makaledeki performans ve korelasyon bu katalog için geçerli sayılmadı.
3. [Time Series Momentum — Moskowitz, Ooi ve Pedersen](https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum): çeşitli futures/forward piyasalarda daha uzun ölçekte trend araştırması. Saatlik kripto kârı kanıtı değildir.
4. [Risks and Returns of Cryptocurrency — Liu ve Tsyvinski](https://www.nber.org/papers/w24877): kripto momentum/dikkat araştırmasına başlangıç gerekçesi. Güncel SOL veya bizim maliyetli yürütme kapsamını doğrulamaz.
5. [Common Risk Factors in Cryptocurrency — Liu, Tsyvinski ve Wu](https://www.nber.org/papers/w25882): ortak etken ve göreli getiri araştırması. Üç coin geniş kesitin eşdeğeri değildir.
6. [Foundations of Technical Analysis — Lo, Mamaysky ve Wang](https://www.nber.org/papers/w7613): örüntüleri otomatik ve istatistiksel olarak tarifleme yaklaşımı. Hisse örnekleminin bulguları kripto kabulüne taşınmaz.
7. [Periodicity in Cryptocurrency Volatility and Liquidity — Hansen, Kim ve Kimbrough](https://arxiv.org/abs/2109.12142): gün/saat içi oynaklık ve hacim yapısı. Yönlü takvim kârı kanıtı değildir.
8. [Crypto carry — Schmeling, Schrimpf ve Todorov](https://www.bis.org/publications/working-paper-1087-crypto-carry): futures-spot farkının ekonomik sürücüleri ve riskleri. Perpetual funding ile aynı değişken değildir.
9. [Trading and Arbitrage in Cryptocurrency Markets — Makarov ve Schoar](https://personal.lse.ac.uk/makarov1/index_files/CryptocurrencyMarkets.pdf): venue ayrışması ve piyasa yapısı. Güncel masrafsız/risksiz arbitraj vaadi değildir.
10. [The Price Impact of Order Book Events — Cont, Kukanov ve Stoikov](https://arxiv.org/abs/1011.6402): gerçek defter akımının kısa ölçekte fiyat etkisi. Saatlik kripto için yeni veri ve test gerekir.
11. [The Crypto Cycle and US Monetary Policy — Che ve diğerleri](https://www.elibrary.imf.org/view/journals/001/2023/163/article-A001-en.xml): kriptonun ortak döngüsü ve makro bağlantısı. Spesifik haber/ETF/on-chain sinyalini doğrulamaz.
12. [Evaluating Trading Strategies — Harvey ve Liu](https://www.stat.berkeley.edu/~aldous/157/Papers/harvey.pdf): çoklu deneme yükünü hesaba katma gereği. Bu kataloğa ID vermek, çoklu-test düzeltmesini uygulamış olmak değildir.

Kaynak düzeyi ayrımı: bibliyografik sayfa/özetleri ve ilgili erişilebilir
araştırma tanıtımları incelendi. Tam bir literatür meta-analizi veya kaynakların
sonuçlarının yeniden üretimi yapılmadı. Satırların ölçülebilir koşulları bizim
taslaklarımızdır; aileye kaynak verilmesi tek tek satırın literatürde kanıtlandığı
anlamına gelmez.

## İlk tarama grubuna önerim

İlk grubu geçmiş kâr tablosuna bakarak seçmedim. Tercih gerekçesi farklı
davranışları kapsaması, açık tetik yazılabilmesi ve yeni veri bağlantısı
gerektirmemesidir. **Bu bir plan önerisidir; kayıt veya kilitli bütçe değildir.**

| Sıra | Fikirler | Araştırma amacı |
| --- | --- | --- |
| 1 | M001, M002 | Temel momentum ile daha az zikzaklı yönlü hareketi karşılaştırmak. |
| 2 | M009, M010 | Trend içinde oynaklık/hacim azalan düzeltmenin giriş değeri. |
| 3 | M017, M018 | Genel kanal kırılımı ile öncesinde sıkışma olan kırılım. |
| 4 | M025, M026 | Mum içi reddi, kapanıştan sonra başarısız olan kırılımdan ayırmak. |
| 5 | M033, M040 | Fiyat uzaklığını fiyat ve hacim ağırlıklı merkezlerle sorgulamak. |
| 6 | M049, M051 | Hacmin fiyatı ilerletememesi ile hacim zirvesi sonrası itki reddi. |

İlk 12, 100'ün tamamına göre kârlılık sıralaması değildir. T/X satırları da
evrende kalır; öncelikleri ölçüm değeri, veri maliyeti ve teknik yapılabilirlikle
belirlenir. Örneğin crowding için M071/M078/M079, bilgi aktarımı için M061/M082
ve gerçek akım için M087/M092 ayrı veri-yetenek incelemesi gerektirir.

## Bir satırdan gerçek deneye geçiş

1. Fikri tam blueprint'e çevir: ekonomik açıklama, ham gözlenebilir koşul,
   giriş zamanı, suppression, koruyucu/süreli çıkış ve risk. Tamamlanmamış fikir
   backtest'e sokulmaz. Fikir ID'si eski aday kimliklerine eşlenmez.
2. Aile içindeki bütün alternatifleri, coin/yön/rejim kapsamını, görülen veri
   dönemlerini, train-only seçim kuralını ve toplam bütçeyi **veriye bakmadan**
   kilitle. Önceden görülen geçmiş untouched holdout olarak sunulmaz.
3. Desteklenmeyen tarif için `CAPABILITY_REQUIRED` gerekçesini kaydet.
   Yetenek çalışmasını bakımcı mevcut hat üzerinde sürümlü yapar; aday başına
   ayrı lab/engine açılmaz. Veri boşluğunu varsayımla veya ileri doldurmayla gizleme.
4. Mevcut merkezi v2 kayıt/claim/yürütme/raporlama sınırından geç. Maliyet,
   funding ve pozisyon yaşam döngüsüyle ham yürütme kullan. Hata ve kesintiler
   dahil bütün denemeleri kaydet. Katalog hazırlığı deneme tüketmiş değildir.
5. İlk eleme, geliştirme verisinde seçilmiş sabit maliyet/risk altında yapılır.
   Sinyal çok seyrekse, maliyet sonrası üstünlük yoksa, sonuç yalnız bir dönemden
   geliyorsa veya küçük parametre değişiminde çökerse gerekçesiyle elenir ya da
   yetersiz kanıt olarak kalır. Fikrin karşı hipotezi/uygun kontrolleri de önceden
   tanımlanır; yeni kriterler sonuca göre geriye uygulanmaz.
6. Seçilmiş adayın bütün zorunlu kapıları ve ortak cüzdan/portföy sınırları aynı
   sürümde tamamlanır. Geniş aramanın seçim etkisi ayrıca hesaba katılır; sıradan
   WF/MC ve kazanan için random kontrolü toplam arama yükünü kendiliğinden çözmez.
7. Yeni adayın sepete katkısı birlikte yürütmeyle ölçülür. Korelasyon yanında
   aynı anda kayıp, ortak exposure/teminat, funding ve tasfiye riski değerlendirilir.
   Prospektif kanıt kural kilitlendikten sonra birikir.

Yetkili süreç: [RESEARCH_PROTOCOL](../../../docs/RESEARCH_PROTOCOL.md) ve
[RULE_PIPELINE_RUNBOOK](../../../docs/RULE_PIPELINE_RUNBOOK.md). Bu dosyanın
varlığı hiçbir araştırma veya shadow kapısını geçirmez.
