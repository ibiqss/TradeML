# Alpha kaynağı incelemesi — 2026-10-06

Durum: **RESEARCH_AGENDA / UNRUN / NOT_ACCEPTANCE**.
Bu dosya bir deney kaydı, yürütülebilir strateji, sonuç raporu veya ikinci bir
kabul sistemi değildir. Süreç otoritesi `docs/RESEARCH_PROTOCOL.md` ve mevcut
merkezi governance sınırıdır. Bu çalışma yeni bir backtest motoru oluşturmaz.

## Hedef ve değişmeyen sınırlar

Kullanıcının güncel hedefi bir yılda **20.000 USD**. Bunun net kâr mı yıl sonu
bakiye mi olduğu, başlangıç sermayesi ve ek sermaye takvimi henüz teyit edilmedi.
Önceki gerçek-sermaye test varsayımı 200 USDT; 10.000 USDT cüzdan / sabit
50 USDT nominal pozisyon ise ayrı, önceden izin verilmiş araştırma teşhisiydi.
Bu iki hesap birbirinin yerine geçmez. USD hedefi ile USDT test birimi de aynı
para birimi garantisi değildir.

200 USD başlangıç, ek sermaye yok ve 20.000 USD **net kâr** varsayılırsa yıl sonu
20.200 USD, yani 101 kat bakiye gerekir. Matematiksel eşdeğer sabit aylık bileşik
getiri yaklaşık %46,90'dır. Bu bir tahmin, uygulanabilirlik kanıtı veya güvenli
risk profili değildir. 20.000 USD **toplam bakiye** yorumu ise 100 kattır.

Hedefe yaklaşmak için kaldıraç, stop, DD kabul eşiği veya bilimsel kapılar
kendiliğinden değiştirilmeyecek. Önce maliyet sonrası avantaj, sonra kayıtlı ortak
cüzdanda uygulanabilirlik ve hedefe erişim belirsizliği ayrı ölçülecek. Hedefin
gerçekleştirilemediği sonuç da geçerli araştırma sonucudur. Sunucu ve live yok.

## Önceki listenin kapsamı

Eski 100 satırlı katalog korunur; yeni fikirlerin dışlanacağı sonlu bir evren
değildir. İlk 54 satır OHLCV desenlerine ağırlık verir. Breakout, pullback,
momentum ve dönüş tarifleri ayrı bağımsız ekonomik alpha kaynakları sayılmaz.
Takvim, rejim ve oynaklık özellikleri tek başına yönlü alpha olmayabilir.

Önceki `rg2b_20261006` turunda 24 tarifin hiçbiri kayıtlı train shortlist'ine
girmedi. Bu, bütün momentum, crowding, bilgi aktarımı veya akış ailelerinin
reddi değildir. Tarifler sabit %2 stop / 24 saat çıkış / 50 USDT pozisyonda
ölçüldü. Yeni bir doğal çıkış veya sinyal tanımı eski sonucu yeniden yazmaz;
yeni kimlik/kayıt ve ek deneme muhasebesi gerektirir.

## Kaynak haritası

Aşağıdaki ayrım ekonomik davranışları araştırmak içindir; satırlar istatistiksel
olarak bağımsız, kârlı veya eksiksiz bir alpha evreni oldukları iddiasını taşımaz.
Kaynaklar makale/abstract düzeyinde kontrol edildi; birebir replikasyon yapılmadı.
Aktör açıklamaları hipotezdir. Tahmin gücü ekonomik hikâyeyle kanıtlanmaz;
sağlam istatistiksel avantaj da yalnız hikâyesi bilinmediği için dışlanmaz.

| Aile | Olası avantaj / risk kaynağı | Eski listedeki temsil | Mevcut hattaki dürüst sınır |
|---|---|---|---|
| F01 Bilginin gecikmeli fiyatlanması | Momentum / kademeli katılım [S01] | M001–024, güçlü temsil | OHLCV tarifleri çalıştırılabilir; makaledeki ölçek, saatlik perp kanıtı değil |
| F02 Geçici fiyat baskısı | Baskı çözüldükten sonra dönüş; kendi hipotezimiz [S02 ilhamı] | M025–040 | Fitil veya hacim gerçek envanter/absorpsiyon kanıtı değil |
| F03 Agresif akım ve likidite karşılığı | Akımın sürmesi veya fiyat etkisinin zayıflaması [S02] | M048–054, M087–091 | Saatlik aggTrade alanları var; taker delta gerçek limit-emir OFI değil |
| F04 Kaldıraç talebi ve kalabalık pozisyon | Premium/funding ve pozisyon birikimi [S03] | M071–080 | OI iki taraflı; gerçekleşmiş funding gelecekteki/predicted funding değil |
| F05 Pozisyon çözülmesi ve zorunlu akım | Deleveraging sonrası devam veya tamir; kendi hipotezimiz [S03 ilhamı] | M076–079, M092–093 | OI düşüşü tasfiye kanıtı değil; tam USD-M liquidation akımı yok |
| F06 Spot–türev bilgi aktarımı | Farklı piyasaların fiyat oluşumuna katkısı [S04] | M081–083 | Spot/perp bağlam var; saatlik özet kısa gecikmenin yönünü kanıtlamaz |
| F07 Coinler arası bilgi / ortak risk | Liderlik, gecikmeli tepki; kendi aktarım hipotezimiz [S01/S05] | M061–070 | BTC/ETH/SOL peer join var; venue sonuçları coinler arası kanıt değil |
| F08 Hedge edilmiş göreli değer | Ortak riskten ayrılan spread; kendi hipotezimiz [S05 ilhamı] | M066, yalnız kısmi | Rolling beta/model, senkron hedge ve spread-exit eşdeğerliği yok; capability gerekir |
| F09 Cash-and-carry | Spot LONG + türev SHORT finansman karşılığı [S03] | Basis adı var, işlem modeli yok | Spot iki-bacak cüzdan/hedge yok; yönlü funding filtresi eşdeğeri değil |
| F10 Venue arbitrajı | Segmentasyon / arbitraj sermayesi kısıtları [S09] | M094 yalnız yönlü aktarım | Sürekli çoklu-venue fiyat/transfer/hedge yürütmesi yok |
| F11 Likidite sağlama / market making | Spread karşılığında envanter ve adverse-selection riski [S06] | Defter fikirleri var, MM yok | Saatlik market-order motoru quote/queue stratejisi değil |
| F12 Dikkat ve dış talep | Attention, ETF/on-chain/issuance akımları [S01 ve kendi hipotezlerimiz] | M095–100 | Attention/ETF/on-chain yayın-zamanlı source binding yok; hacim bunların eşdeğeri değil |
| F13 Makro ve ortak risk primi | Crypto factor / risk-taking kanalı [S07] | M096, dar temsil | Makro surprise/PIT veri ve ölçüm yok; piyasa betası alpha diye sunulmaz |
| F14 Takvim ve settlement katılımı | Hacim/oynaklık katılım periyodikliği [S08] | M055–060 | Periyodiklik yönlü kâr kanıtı değil; settlement-relative zaman operatörü ayrıca gerekir |

Opsiyon volatilite primi, geniş coin kesitindeki valuation/size ve DeFi/staking
getirileri de genel araştırma alanlarıdır; mevcut üç coin USD-M yönlü strateji
kapsamında uygulanmış sayılmazlar. Bunları eklemek ayrı enstrüman/veri/yürütme
kapsamı kararıdır. Harita bütün piyasaları kapsadığını iddia etmez.

## Fiziksel veri: yeniden kontrol edilen durum

Yeni teşhis: `work/verification/alpha_source_inventory_20261006_v1.json`.
33 kaynak/coin girdisinin tamamı 2026-10-06 referansında güncelleme istiyor;
tamamında tarihsel erişilebilirlik `NOT_VALIDATED`. Bayatlık ile geçmiş kapsam
ayrı konulardır: son günlerin eksikliği önceki doğru snapshot'ı yok etmez.

- Perp OHLCV 2026-09-21 17:00 UTC nominal close'a kadar; mark/index/premium
  2026-09-21 16:00 UTC'ye kadar. AggTrade ve uzun metrics 2026-09-21 00:00 UTC'de
  kesiliyor. Ortak koşu sonu en kısa kaynağa ve runoff'a göre önceden seçilmeli.
- Ayrı `open_interest_5m` yalnız yaklaşık 30 gün: 8.640 satır. Uzun OI için
  `metrics_5m.sum_open_interest` vardır. Kaynaklar sessizce birbirine yamalanmaz.
  730 günlük envanter penceresinde OI'nin geçersiz/sıfır/null satır sayıları
  BTC/ETH/SOL için 25/24/24; gerçek cadence boşlukları 18/13/18. Eksik anlar
  geçmiş olumlu değerle doldurulmaz, sinyal uygunluğunu bloklar.
- Spot OHLCV Ağustos 2026'da kesiliyor. Spot aggTrade yalnız 2025-11-27–2026-08-21
  civarı; iki yıllık spot-akım hipotezi diye sunulamaz.
- Depth özetlerinin 0.2 bandında yaklaşık 11 bin satır eksik; depletion ve
  withdrawal alanlarında daha büyük eksiklikler var. Alan ve döneme göre ayrı
  kontrol gerekir. Özetler intrabar execution book/queue kanıtı değildir.
- Funding kayıtları nakit olaylarıdır; beklenen gerçek settlement takviminin
  tamamlığı veya geçmiş yayın/receipt saati bunlardan otomatik çıkmaz.

### Envanter aracındaki zaman-birimi uyarısı

`tools/context_inventory.py` off-grid hesabında `DatetimeIndex.asi8` değerlerini
her zaman nanosaniye sayıyor. Oysa spot OHLCV milisaniye, spot flow/depth
mikrosaniye datetime içeriyor. Bağımsız salt-okunur kontrolde önce
`DatetimeIndex.as_unit('ns')` uygulandı: bu dokuz source/coin dosyasının tamamında
**gerçek off-grid sayısı sıfır**. Eski teşhisteki yüksek off-grid sayıları
bu alanlar için veri bozukluğu kanıtı olarak kullanılmayacak.

Bu tur envanter Python kodunu, feature'ları, gate'leri veya market dosyalarını
değiştirmedi. Düzeltme notu `timestamp_grid_correction.json` içinde. Metrics'in
gerçek off-grid olayları farklıdır ve kaybolmaz. Teşhis düzeltmesi PIT PASS üretmez.

## İlk araştırma grubunu nasıl seçtik?

`research_questions.json` içindeki sekiz **UNRUN** soru; yeni kazanmış strateji
veya 8 bağımsız alpha değildir. İlk dört soru mevcut uzun dönem perp akım,
metrics/OI ve premium verisine dayanır. Bunlar yalnız teşhis için bağlanabilir;
PIT/shadow engelleri aynen kalır. Önceki C209/C211/C212 benzerlikleri açıkça
kaydedildi; yeni isim eski denemeleri bütçeden silmez.

1. Agresif akımın devamı: fiyat momentumuna ek bilgi taşıyor mu?
2. Agresif akıma rağmen zayıf fiyat ilerlemesi: ters tepki mi, sıradan gürültü mü?
3. OI çözülmesi: fiyat tamiri gerçekten price-only şok dönüşünü iyileştiriyor mu?
4. OI + premium kalabalığı: son gerçekleşmiş funding filtresine ek bilgi var mı?
5. Premium/index ayrışması: hedge edilmemiş yönlü trade'de maliyet sonrası dönüş?
6. Coinler arası aktarım: liderin gerçek akımı price-only peer fikrine ek bilgi?
7. Spot→perp aktarımı: kısa spot-akım kapsamında yeterli süre/işlem var mı?
8. İki-bacak carry: gerçek yapısıyla capability değerlendirmesi; yönlü taklit yok.

Bu sıralama ekonomik gerekçe, ölçüm ayrıştırılabilirliği ve fiziksel veriyle
uyumluluğa dayanır; getirisi görülerek seçilmedi. OI/funding aktör kimliği, taker
akımı informasyon veya tasfiye nedeni olarak kesin yorumlanmaz.

## Sonraki yetkili adım

Soru başına doğal giriş/çıkış/stop ve risk sözleşmesi tam olarak bağlanır;
eksik blueprint çalıştırılmaz. Hepsine aynı 24h çıkışı zorla takıp ekonomik
ailenin reddi ilan edilmez. Gereken dinamik/hedge çıkış desteklenmiyorsa
`CAPABILITY_REQUIRED` kalır. Parametre alternatifleri, LONG/SHORT ve coin-özel
varyantlar aynı aile altında sayılır ve koşudan önce bütçelenir.

Önceki görülen train/evaluation/holdout dönemleri görülmüş olarak kalır. Küçük
veri penceresi veya hedefe yaklaşan bir PnL yeni untouched holdout yaratmaz.
Train-only seçim, tam ham strateji yürütmesi, matched price-only kontroller ve
16 zorunlu kapı merkezi protokolde kalır. Çoklu hipotez aramasının belirsizliği
tek kazananın WF/MC sonucuyla silinmez [S10]. Finansal hedef seçimin objective'i
veya gate PASS eşiği yapılmaz. Yeni kampanya/claim henüz açılmadı.

## Kaynaklar ve aktarım sınırı

- **S01:** [Liu/Tsyvinski — Risks and Returns of Cryptocurrency](https://www.nber.org/papers/w24877).
  Crypto momentum/attention aileleri; saatlik SOL perp tariflerimizin doğrulaması değil.
- **S02:** [Cont/Kukanov/Stoikov — The Price Impact of Order Book Events](https://arxiv.org/abs/1011.6402).
  Hisse defteri, kısa ölçek, OFI/depth ilişkisi; saatlik taker delta dönüş kârı kanıtı değil.
- **S03:** [Schmeling/Schrimpf/Todorov — Crypto carry](https://www.bis.org/publications/working-paper-1087-crypto-carry).
  Kaldıraç talebi, arbitraj sermayesi ve carry riski; OI düşüşünün tasfiye olduğu çıkarılamaz.
- **S04:** [Makarov/Schoar — Price Discovery in Cryptocurrency Markets](https://www.aeaweb.org/articles?id=10.1257%2Fpandp.20191020).
  Venue fiyat oluşumu; coin veya spot/perp liderliği yeni, ayrı hipotezdir.
- **S05:** [Liu/Tsyvinski/Wu — Common Risk Factors in Cryptocurrency](https://www.nber.org/papers/w25882).
  Geniş kesit ve ortak market/size/momentum; üç coin sepetimizin alpha onayı değil.
- **S06:** [Avellaneda/Stoikov — High-frequency trading in a limit order book](https://math.nyu.edu/inmemoriam/avellaneda/HighFrequencyTrading.pdf).
  Likidite sağlama ve envanter modeli; bizim market-order rule motorumuz eşdeğer değil.
- **S07:** [IMF — The Crypto Cycle and US Monetary Policy](https://www.elibrary.imf.org/view/journals/001/2023/163/001.2023.issue-163-en.xml).
  Ortak crypto faktörü/risk-taking kanalı; işlem giriş saati ve alpha ispatı değil.
- **S08:** [Hansen/Kim/Kimbrough — Periodicity in Cryptocurrency Volatility and Liquidity](https://arxiv.org/abs/2109.12142).
  Katılım periyodikliği; belirli saatin yönlü net kârı kanıtlanmıyor.
- **S09:** [Makarov/Schoar — Trading and Arbitrage in Cryptocurrency Markets](https://mitsloan.mit.edu/cfi/trading-and-arbitrage-cryptocurrency-markets).
  Venue segmentasyonu; yerel funding-short veya uygulanmış risksiz arbitraj değil.
- **S10:** [Harvey/Liu — Evaluating Trading Strategies](https://www.stat.berkeley.edu/~aldous/157/Papers/harvey.pdf).
  Çok sayıda denemenin değerlendirme üzerindeki etkisi; mevcut gates otomatik multiplicity çözümü değil.

## Korunan tarihsel kanıt

- Eski katalog SHA-256: `54af639fb17e8756e9a7ee9c06fd97d92e8e9685fb0ef21d626cd3e28d05a677`.
- Önceki raw-screen özeti SHA-256: `6ff4c07de81cbaf15f4740e8d02b03eabaeb477a7b441f098a7bceb0a7466147`.
- Yeni veri teşhisi SHA-256: `113748485c03e34c9f15eaa5e2f36d5d15d07d1df71a9ad71621f0ae39571917`.
- Bu tur yeni authoritative trial: **0**. Önceki 76 claim/deneme muhasebesi
  korunur; taslak sorular yürütülmüş deneme, kârlılık veya gözetim izni değildir.
