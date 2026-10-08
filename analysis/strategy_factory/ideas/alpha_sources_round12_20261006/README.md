# AS12 — büyük aggregate kayıtlar ve kalan akış

Önkayıt tasarımı; kârlılık veya shadow kabulü değildir. Mevcut F03_AGGRESSIVE_FLOW
ailesinin devamı; yeni ad eski denemeleri ve görülmüş dönemleri sıfırlamaz.
AS11'deki F03_TAKER_FLOW tanımı da bu geniş ailenin açık isim alias'ıdır;
aday/sürüm/hash veya eski kayıtlar değiştirilmez. Eski strateji kıyası yapılmaz.

## Ölçüm

data/microstructure.py, quote_qty>=10000 olan aggTrade kayıtlarının taker
buy/sell quote tutarını ayrı toplar. Runtime reference_flow_stream de aynı
parasal bandı kullanır. Binance'in sıkıştırılmış kayıtları birden fazla fill'i
birleştirebilir; bu alan yatırımcı, kurum, metaorder veya emir kimliği değildir.
Kaynak: [USD-M market-data belgesi](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data).

Üç kapanmış saatte largeQuote=sum(largeBuy10k+largeSell10k),
largeDelta=sum(largeBuy10k-largeSell10k). ResidualQuote=totalQuote-largeQuote,
ResidualDelta=totalDelta-largeDelta. Her basınç kendi quote tutarına bölünür.
10k ve iç içe50k bandı toplanıp çift sayılmaz. Bu tek band mevcut source
tanımıdır; fiyat/sonuç dağılımına bakılarak optimize edilmedi. Aynı10k eşik
BTC/ETH/SOL'da aynı göreli işlem büyüklüğü demek değildir.

## Tam strateji ve karşılaştırma

Ortak setup: signed3h close return>=0.003, signed total3h pressure>=0.05,
quote3>=3 x önceki24 saatin saatlik quote ortalaması (lag3).
Mekanizma ek olarak signedlarge pressure>=0.10 ister. AGREE durumunda
signedresidual pressure>=0.05, OPPOSE durumunda<=-0.05.
Current closed body trade yönünü doğrular. Giriş mevcut next-available open;
6/12h fixed exit ve orijinal2%mark stop. Her uygun barın karar/suppression
izi mevcut funded execution motoruna gider; hazır trade veya olay PnL'si yok.

LONG/SHORT x AGREE/OPPOSE x6/12h =8 mekanizma;4 bağımsız çalıştırılan ortak
comparator =12raw bütçe. Comparator sadece iki composition setup koşulunu
kaldırır. Ham kolon, bütün feature graph, source seçimi,26bar history, finite
bucket eligibility, fiyat/toplam-baskı/aktivite ve finansal sözleşme eşittir.
Large/residual quote sıfır/geçersizse veya ratio sonlu/[-1,1] içinde değilse
iki rol de giriş yapamaz. Eksik source geçmişi doldurulmaz veya clipped olmaz.

## Kabul sınırı

Tüm12 terminalden sonra yalnız kilitli TRAIN:>=80 kapalı trade,finite netPF
>=1.10,netbps>0,bitmiş/mutabık lifecycle ve exact comparator üzerinde netbps.
Max1aday/aile, netbps sonra lexID. OOS fallback veya sonradan threshold seçimi
yok. Holdout/evaluation görülmüş olarak kalır.1000random/1000calendarMC kilidi
hesaplandığı anlamına gelmez;16 bilimsel/ekonomik kapı ayrıca gerekir.

Kaynak sütunlarının cached envanterindeki17.161 saatlik pencerelerde üç coin
için missing/invalid sayısı0; bu checksum/time/PIT veya gerçek kapsam PASS'i
değildir. Tarihsel collector receipt yok; availability diagnostic. Etki/akış
aynı kapanmış pencerede ilişkilidir; sonraki net getiri test edilir, nedensel
etki veya bilgili yatırımcı iddia edilmez. Donier/Bonart'ın metaorder çalışması
yalnız kalıcı/geçici etki ayrımına ilhamdır; bizim aggregate verimizden o
metaorder ayrımı yeniden üretilemez: https://arxiv.org/abs/1412.4503.

Risk değişmez:10000USDT diagnostic wallet,10margin x5=50notional,max3shared
wallet positions/one net per symbol,5bps fee+5bps slip per side,actual cash
funding ve orijinal DD/reserve/exposure/stop-risk sınırları.200USDT kabulü veya
20kUSD tahmini değil.240önceki durable claim (16:35UTC) korunur; datedsnapshot.
Python, feature/provider, engine/gate/policy, veri, risk, server/live değişmez.

## Kayıt ve yürütme — 2026-10-06 16:58 UTC

12/12 program mevcut capability validator, merkezi bind/lock/preflight ve
immutable registration sınırından geçti. Bu yalnız sözleşme geçerliliğidir.
108 benzersiz input dosyasının hash'i yürütmeden önce yeniden doğrulandı.
Prepared roster SHA500448bd32aaef1b33882e5a5456a7dc452a6adf5c25571cc681fbc57ed882fc;
registered roster SHAbf14c074cccd28189a979a7a5f4b09c1bfe96f83cf37fbf12430c83ddb89081e.
Her ikisi analysis/research_protocol/plans/alpha_sources_round12_20261006 altındadır.

Native coordinator80041 iki bounded CLI worker ile başladı; ilk iki durable
claim mevcut, henüz publication yok. Bunlar LLM agent veya yeni sohbet değil.
Yürüyen claim yeniden başlatılmaz. Henüz sinyal/kârlılık sonucu, TRAIN seçimi,
bilimsel kapı geçişi, shadow veya live izni yoktur. Dated launch snapshot:
work/verification/as12_registered_launch_snapshot_20261006_v1.json,
SHAfbfc007d8321092b363cd18d91f6370e607d38a7a9aca1a2f2adbaf21772681e.
