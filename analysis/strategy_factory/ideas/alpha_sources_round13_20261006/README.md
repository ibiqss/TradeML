# AS13 — baskının devamı veya geri çekilmesi

Önkayıt tasarımıdır; alpha, gate PASS veya shadow izni değildir. Mevcut
F03_AGGRESSIVE_FLOW ailesinin devamı; eski denemeler, hatalar ve görülmüş dönemler
korunur. Yeni eşikler sonuç veya signalcount taramasından seçilmedi.

## Ölçülebilir soru

Önceki3 kapanmış saatte yönlü fiyat hareketi, yoğun katılım ve agresör baskısı
varsa, sonraki kapanmış saatin baskı durumu net getiriyi ayırıyor mu?
PERSIST: eski akış yönünde current pressure>=0.10; aynı yönde işlem.
WITHDRAW: eski akış yönünde current pressure<=0.02; ters yönde işlem.
WITHDRAW nötr veya ters akışı içerir; gerçek emir kesilmesi ya da metaorder
bitişi gözlenmiş değildir. Son saat fiyatı/body'si işlem yönünü doğrular.

Past3 pencere t-3:t-1, current1 pencere t; üst üste binmez. Quote-weighted
pressure=sum(delta)/sum(quote). Past event: signedret3>=0.003,
quote3>=3 x önceki24saatlik quote ortalaması (t-4'te biter),signedpressure3>=0.10.
Sadece son saat basınç şartı her exact comparator'dan çıkarılır; geçmiş akış olayı,
fiyat trigger/confirmation, bütün source/features/finite27bar history eşittir.
BUY/SELL x PERSIST/WITHDRAW x6/12h =8mekanizma+8comparator,16raw bütçe.

[Lillo–Farmer](https://arxiv.org/abs/cond-mat/0311053) LSE'de akış işareti
kalıcılığını ve likidite/büyüklük telafisini gösterir; akış öngörülebilirliği
fiyat alpha'sı değildir. [LMF](https://arxiv.org/abs/cond-mat/0412708) emir bölünmesi
ile kalıcı işaret korelasyonu için bir model önerir. Bu primaryabstractlar yalnız
hipoteze ilhamdır; saatlik kripto delta için model veya metaorder yeniden üretimi
değil. Saatlik weightedpressure, event-time işaret dizisi veya tamOFI değildir.

## Sözleşme ve seçim

Next-available1h open,6/12hfixed openexit,orijinal2%mark stop,cashfunding ve
aynı10000USDT diagnostic sharedwallet;10margin x5=50notional,max3positions,
onepersymbol,5bpsfee+5bpsslip/side ve bütün orijinalrisklimitleri korunur.
200USDT shadow kabulü veya20kUSD tahmini değil. Missing/nonfinite/stale/gapped
inputs hiçbir rolde backfilled/clipped olmaz; unknown receipts diagnostic kalır.

16terminalden sonra yalnız TRAIN:>=80closedtrade,finite netPF>=1.10,netbps>0,
bitmiş/mutabık lifecycle,netbps>exactpair. Max1aday/aile,netbps sonra lexID;
OOS kurtarma yok.1000random/1000MC kilidi hesaplandığı anlamına gelmez;
16bilimsel/ekonomik gate ayrıca gerekir. Tarihsel evaluation/holdout görülmüş.
Pinned16:57launchsnapshot246durableclaims geçmişini korur; datedcounter'dır.
Python/features/backtest/gates/policy/data/risk/server/live değişikliği yok.

## Kayıt ve ilk claim — 2026-10-06 17:15 UTC

16/16staticprogram/capability,binding,control-lock,preflight ve immutable
registration tamamlandı;112benzersiz input hash'i yürütme öncesi aynı kaldı.
27bar finite-history tanımı ham sinyal/sonuç taraması değildir.
Prepared roster SHA6666e01d9ef1fe8e736425ff1e350cf3a5e2225e093a759552d1f93876e96efd;
registered roster SHA60049e0b0554527fdd2faa0d5a5c8776836dda1b52681f5868ab30067a810e74.
Her ikisi analysis/research_protocol/plans/alpha_sources_round13_20261006 altında.

AS7terminal olduktan sonra nativecoordinator94494 iki bounded CLI worker ile
başladı. İlk2durableclaim mevcut; bu snapshot'ta henüz publication yok.
Agent/chat, ad-hoc lab veya ayrı backtest motoru değildir. Yürüyen case tekrar
başlatılmaz. Bu durum alpha, bilimselgate, shadow/live kabulü değildir.
Datedsnapshot: work/verification/as13_registered_launch_snapshot_20261006_v1.json,
SHA5b4f81137c648dc298bb8c96eb9742d4fabaed82b2c96f289be6850c40c08a50.
