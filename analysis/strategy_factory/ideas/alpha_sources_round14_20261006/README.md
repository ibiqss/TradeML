# AS14 — pozisyon birikimi, akış ve son gerçekleşmiş funding

Önkayıt tasarımı; alpha veya shadow kabulü değildir. F04_POSITION_CROWDING ve
ilişkiliF03flow geçmişini korur. Eski araştırmaları yeniden adlandırarak
bağımsız keşif veya yeni bütçe sayılmaz;270durableclaim datedsnapshot pin'li.

## Ayrı soru

ToplamOI24saatte>=1%artmış,6saatlik signedprice>=0.3% ve quote-weighted
signedaggressorpressure>=0.05 ise, son gerçekleşmiş funding'in işareti
sonraki net sonucu ayırıyor mu? PAY: side-sign x lastfunding>0;
RECEIVE: side-sign x lastfunding<0. Bu öncekiödeme işaretidir; gelecekteki
funding sabitvarsayılmaz veya sinyale gelecek ödeme sokulmaz. Rate0 iki
state'in dışında; comparator aynıfiniteavailability ile rate0'da da işlem açabilir.
OI toplamdır, LONG/SHORT yeni açılışı veya trader kimliği çıkartılmaz.

Exact comparator yalnız funding-signsetup şartını kaldırır;OI/price/flow,
currentbody/ret1confirm,bütünfields/features/24barhistory/clock/exit/risk aynıdır.
LONG/SHORT x PAY/RECEIVE x12/24h =8mekanizma+4comparator,12rawbütçe.
YeniQ21signalcount/getiri dağılımı önkayıttan önce taranmadı; eşikler sonuç
quantile'ı değildir. Koruyucu stop2%,fixedexit,nextavailableopen değişmez.

[BIS Crypto carry](https://www.bis.org/publications/working-paper-1087-crypto-carry)
futuresbasis, kaldıraçlı talep ve karşı taraf arbitraj kapasitesini inceler.
Bu officialabstract/findings yalnız bağlam hipotezine ilhamdır; futuresbasis
perpetualfunding ile aynıölçüm değildir ve naked directional modelimiz paper'ın
hedgedcash-and-carry stratejisini yeniden üretmez. [Binance fundinghistory](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data)
rate/time/settlementmark verir; provider'ın tarihselreceipt ve beklenen settlement
roster'ı yerelde olmadığı için bunlar diagnostic, fundingcompletenessPASS değil.
Son funding maxage12h, metrics konservatifcreate_time+300s,aggclose1h kullanılır;
maxage bir8hsettlementfrequency varsayımı veya freshness sertifikası değildir.

## Yürütme ve sınır

Orijinal10000USDT diagnostic wallet,10margin x5=50notional,max3sharedposition,
onepersymbol,5bpsfee+5bpsslip/side,actual timestamped cashfunding ve aynı
reserve/DD/exposure/stop-risklimitleri.200USDTshadow veya20kUSDforecast değil.
Her uygun barın hamkararı/suppression gerçekbakımlı ortak motora gider.
Missing/stale/gapped/nonfinitewarmup kaynakları sinyal üretemez;boşluk doldurma,
funding ileri tahmini,synthetictrade veya source/policy değişimi yoktur.

12terminalsonrasında kilitliTRAIN:>=80closedtrade,finite netPF>=1.10,netbps>0,
complete/reconciledlifecycle ve exactpairednetbps üzerinde,max1aday/aile,
netbpssonralexID. OOSfallback yok;confirmationperiodsgörülmüş.1000random/
1000MC kilidi hesaplanmışkanıt değildir;16bilimsel/ekonomikkapı ayrıca şarttır.
Sourcecode,feature/provider/backtest/gate/policy/data/risk/server/live değişmez.

## Ön kayıt — 2026-10-06 17:40 UTC

12program/binding/control-lock/preflight ve immutable registration tamamlandı;
111benzersiz input hash'i yeniden aynı doğrulandı. Bütün programlarda mevcut
history_requirement=24 ve yalnız funding-signsetup farkı static olarak doğrulandı;
bu kontrol hammarket/sinyal/sonuç okumaz. PreparedrosterSHA
c147400c7da1d39dd9a2c484d08cee23feaddc74d624a846636b0ca22ea7a89b;
registeredrosterSHAc64a53f6b18152202748622501af3b3685f85d742a8b1a32a1d6fa821ecdd86c,
analysis/research_protocol/plans/alpha_sources_round14_20261006 altında.

Henüz rawclaim veya execution yok. Mevcut8boundednativeworker kapasitesinde
bir coordinator bitmeden bu tur başlatılmayacak. Immutable datedpending kayıt:
work/verification/as14_registered_pending_capacity_20261006_v1.json,
SHAa2e74afd932ba01c42bebd09f384dd27b184c6444f64af1ce3ed06e638e1c78f.
Bu bir sözleşme/kayıt sonucu; alpha veya scientific/shadow/livePASS değildir.
