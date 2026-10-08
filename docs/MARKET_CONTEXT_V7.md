# Geniş piyasa bağlamı — bakımlı v7 yeteneği

2026-10-05. Bu bir altyapı sözleşmesidir; alpha araması, aday PASS'i,
sunucu aktivasyonu veya eski kayıtların yeniden onayı değildir.
Üst süreç `RESEARCH_PROTOCOL.md`, kabul otoritesi mevcut `research_governance`.

## Neler destekleniyor?

1h karar veren `tradebotu_rule_program_v2`, v1 diline zorunlu `context`
nesnesi ekler. OHLCV dışındaki her alanın tam bir kaynak bağlaması olmalıdır.
`tradebotu_rule_portfolio_v2` aynı bağlam/saat/çıkış sözleşmesini paylaşan v2
alt programları birleştirir. V1 kural ve sepetin anlamı değişmez. Yeni context
programı `rule_program_economic_v7` veya `rule_program_release_v7` ile kaydedilir;
yeni kod hash'leri yeni immutable kayıt gerektirir.

| Girdi türü | Kullanım / bilgi zamanı |
|---|---|
| `ohlcv_1h`, `spot_ohlcv_1h` | SELF/BTC/ETH/SOL; mum açılışı + 1h |
| `price_regime_1h` | Native OHLCV close'dan sabit yön/oynaklık; [v1 tanımı](REGIME_LABELS_V1.md), ham kaynak receipt penceresi |
| `mark_price_1h`, `index_price_1h`, `premium_index_1h` | Kapanmış 1h mum; premium negatif olabilir |
| `open_interest_5m` | Pozitif `sum_open_interest`/`sum_open_interest_value` veya collector `open_interest`/`notional`; snapshot anı |
| `metrics_5m` | OI/notional, global/top-trader/taker oranları; `create_time` + 5m |
| `funding` | Yalnız alınmış son gerçekleşmiş `funding_rate`/`mark_price`; gelecekteki ödeme değil |
| `aggtrades_1h`, `spot_aggtrades_1h` | Kapanmış saatlik trade count, quote/delta/large-trade akışı |
| `bookdepth_1h` | Depth/imbalance/depletion özetleri; execution book veya tam L2 kanıtı değil |

Kaynak ve kolon izin listesi `research/features/market_context.py` içindedir.
Örnek: BTC getirisi/rejimi SOL girişini süzebilir; sabit rejim native BTC
geçmişinde, alıcı saatine join'den **önce** hesaplanır. OI/funding/akış bir giriş
koşulu olabilir. Yeni model motoru gerekmez: mevcut past-only lag/return/rolling,
karşılaştırma ve boolean dilini bu alanlara uygula. Öğrenen rejim modeli,
dinamik çıkış, farklı karar cadencesi veya aynı sembolde hedge bu yetenek değildir.

## Bağlama ve PIT

Bir sözdizimi örneği (kârlı veya onaylı strateji değildir):

```json
"context": {
  "btc_close": {
    "input_kind": "ohlcv_1h", "symbol": "BTC", "column": "close",
    "max_age_seconds": 7200, "availability": "observed",
    "diagnostic_delay_seconds": 0
  }
}
```

`fields` OHLCV + bütün alias'ları içerir. `symbol=SELF` her işlem coinine
çözülür; BTC'nin bağlam girdisi bulunması BTC'de işlem açmayı zorunlu kılmaz.
Her tür/sembol tam olarak bir kayıtlı girdiye bağlanır. `timestamp_column`
ile `create_time` gibi farklı kaynak kolonları, numeric timestamp için açık
`timestamp_unit` ve tarihsel naive UTC için mevcut uyumluluk adaptörü kullanılır.
Aynı kaynak alanı için çelişen receipt varsayımı yasaktır. SELF yalnız kayıtlı
işlem sembollerine çözülür; işlem yapılmayan BTC'nin receipt/diagnostic gecikme
politikası SOL'un SELF politikasından alınmaz.

Observed kaynak referansı `context_receipt_artifact={path,sha256}` taşır.
Snapshot ayrıca `input_kind=observed_market_context` olarak kaydedilir. Bu
gerçek collector `market_evidence` SQLite snapshot'ı olmalı; kimlik, kapanış,
her kaynak satırının değeri ve ilk alınma saati yeniden doğrulanır. JSON PASS
metadata'sı, available_at sütunu, dosya tarihi veya geçmişe uydurulmuş saat
yeterli değildir. Snapshot `ReferenceMarketStore.snapshot(new_path)` ile,
WAL'siz committed içerikten, üzerine yazılmadan alınır.

Join, orijinal mumun receipt karar saatine göre **hem observation end hem
available_at** koşulunu uygular. Sonradan ulaşan BTC/bağlam geçmiş SOL kararını
değiştiremez. İzin verilen eski değer taşıması yalnız önkayıtlı max-age sınırında
olur. Yeni alınmış bozuk değer atlanıp daha eski olumlu değere geri dönülmez.
Null/sıfır OI, bayatlık, cadence kopması ve alınmamış veri BLOCKED üretir;
rolling warmup eksikleri sıfır/neutral ile doldurulmaz. Depth özetleri için
pozitif snapshot sayısı ve en fazla 60s iç boşluk gerekir.

Gerçek tarihsel receipt yoksa `availability=diagnostic` ve açık
`diagnostic_delay_seconds` ile araştırma yapılabilir. Bu kabul kanıtı değildir:
PIT/bağımsız sinyal/ilgili bilimsel kapılar NOT_VALIDATED kalır ve operational
release'e bağlama reddedilir. Metrics farklı timestamp anlamlı snapshot ve
dönem ölçülerini birleştirdiğinden kapanışı konservatif olarak +5m alır;
bu varsayım gerçek alınma kanıtı üretmez.

## Tek hat: araştırma, kontroller, shadow

Her barın bağlam kaynağı/sembolü, observation/receipt saati, hash'i ve bloklama
nedeni karar izinde tutulur. Ayrı scalar/sorted-index oracle, production join'i
çağırmadan kaynak seçimini ve bütün karar maskesini yeniden hesaplar.
WF sabit kurallarda continuous forward'dır; model refit diye etiketlenmez.
Random/timing/stres aynı uygun karar saatini ve ortak cüzdanı korur. Takvim
bloklu MC bütün kaynakların observation/receipt ofsetlerini aynı bloklarla
taşır; peer fiyatı alıcı coinin katsayısıyla değil peer yolu ile ölçeklenir,
ham kurallar yeniden hesaplanır. Gate validator sonuç içeriğini yeniden üretir.
MC protokolü kaydedildiğinde bağlamdaki her coin için `ohlcv_1h` fiyat yolu da
pin'lenmelidir; işlem yapılmayan peer bunun kapsamını sessizce küçültmez.
Peer yolu aynı kayıtlı saatlik kapsamı tam doldurmalı; sonlu/pozitif OHLC,
geçerli high/low zarfı ve negatif olmayan hacim gerekir. Eksik/bozuk yol veya
eksik ölçek `NON_COMPARABLE` olur; MC boş sinyal/az risk sonucu gibi sunulmaz.

Worker aynı atomik collector snapshot'ından bağlamı okuyup aynı join/engine'i
çağırır. Observer her bağlam fact'ini ve kararını SQLite'ta saklar; restart
çift trade üretmez. Tüketilmiş değer değişirse eski kanıt korunup observer
invalidated olur. Forward validator bağlamı kaynak fact'lerinden yeniden
üretir; sadece hazır kolonları kabul etmez. Bütün tarihsel kapılar PASS olmadan
shadow hâlâ yok; yazılım testleri bu kapıların strateji PASS'i değildir.

## Fiziksel veri sınırı ve collector

Mevcut collector peer OHLCV, OI, gerçekleşmiş funding ve tam kapsanan perp
flow saatlerini zaten saklar. Opt-in `--extended-context`, tamamlanmış ortak
5m OI/top/global/taker ölçümlerini ilk gerçek combined receipt ile kaydeder.
Bu bayrak eklenmesi sunucuda etkinleştirildiği anlamına gelmez. Endpoint
yanıtı/erişimi eksikse WAITING_DATA kalır; private API/anahtar eklenmez.
[Binance USD-M market-data API](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data)
sağlayıcı sözleşmesidir; REST'in kısa geçmiş limiti tarihsel receipt değildir.

Spot, index/premium ve depth aggregate için corresponding gerçek collector
envelope yoksa tarihsel dosya yalnız diagnostic kullanılabilir. Emir defteri
özetini tam intrabar fill/queue sırası gibi göstermiyoruz. COIN-M eski liquidation
teacher ve seçilmiş cross-venue event pencereleri sürekli USD-M bağlamı değildir.
Geçmişte hiç tutulmamış receipt veya tam L2 geçmişini kodla geri üretmek mümkün
değildir. Yeni dosyalar yeni snapshot/kayıt ister; eski pin'ler güncellenmez.

Regresyon: `tests/test_market_context_pipeline.py`; research/runtime/governance
matrislerine dahil. Örnekler/testler gerçek aday denemesi başlatmaz.

Yerel veri envanteri (read-only, gate değil):

```text
python -m tools.context_inventory --as-of 2026-10-05T00:00:00Z --days 730
```

`--save <new_path>` yalnız yeni bir teşhis JSON'u yazar. 2026-10-05 kontrolünde
33 source/coin girdisinin tamamı güncelleme istiyor: başlıca futures kaynakları
2026-09-20/21'de, spot/depth Ağustos'ta kesiliyor. Uzun metrics geçmişinde OI
sıfırları ve null oranlar, depth'in bazı bantlarında eksik alanlar var.
Bu dosyalar araştırma teşhisine yarar; “bütün veriler güncel ve PIT hazır”
anlamına gelmez. Kaynak inventory kanıtı
`work/verification/context_inventory_20261005_v7.json` içindedir; yeni alpha
seçimi veya eski bir registration'ın güncellenmesi değildir.
