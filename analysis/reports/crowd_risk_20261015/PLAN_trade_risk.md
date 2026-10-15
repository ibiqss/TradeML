# CROWD_MA200 işlem bazında risk ve sert stop — ön kayıt (2026-10-15, sonuçlardan önce)

Kullanıcı kaygısı: işlem başına kayıplar birikerek öldürür; sert stop gerekir. Önceki stop testleri (crowd_risk_20261013, crowd_timestop) stopu her
gün 00:00'da sıfırlıyordu. Burada risk birimi **işlem** = aynı yönde kesintisiz pozisyon dönemi (boyut 1 ↔ 0.5 değişebilir), stop giriş fiyatından.
Araç `tools/crowd_trade_risk.py`. Motor crowd_timestop 5m yolu (BTC/ETH/SOL, eşit ağırlık 1/3, taker 10 bps/taraf, funding), 2022-03 → 2026-10-14.

## Ölçüm
- İşlem istatistikleri (stopsuz): işlem sayısı, süre dağılımı, isabet, ortalama kazanç/kayıp, en kötü 5 işlem, işlem boyunca fiyatın en fazla aleyhe
  gitmesi (MAE) yüzdelikleri, coin başına arka arkaya en uzun zararlı işlem serisi; işlem kaybı özsermaye cinsinden (doğal ölçek ve %20 oynaklık).
- Sert stop: giriş fiyatından fiyat %3 / %5 / %8 / %12 aleyhe → 5m yolunda tetiklenir (dolum stop seviyesi, açılış ötesindeyse açılış).
  - WAIT: stop sonrası aynı yöne, sinyal sıfırlanana / yön değiştirene kadar girilmez.
  - REENTER: sinyal sürüyorsa ertesi 00:00'da yeni giriş fiyatıyla yeniden girilir.
- Raporlanan: stop oranı (işlemlerin %'si), stop sonrası kaçırılan (işlem kapanışına kadar stopsuz kalsaydı), portföy yıllık getiri / Sharpe /
  en büyük düşüş / en kötü işlem kaybı; son 11 ay ayrı.
## Karar
Sert stop "kabul" = en kötü işlem kaybını en az yarıya indirirken, tüm dönem Sharpe'ı stopsuzdan en fazla 0.1 düşük VE en büyük düşüşü stopsuzdan
kötü değil. Kabul eden en geniş stop canlı planına "işlem bazında sert stop" olarak girer; hiçbiri kabul etmezse felaket stopu (4σ) kalır.

## Ek (kullanıcı önerisi, sonuçlardan önce): portföy düşüş merdiveni
Stratejinin kendi (gölge, stopsuz) özsermaye eğrisinin zirveden düşüşü D'ye göre ertesi gün boyutu:
- LADDER_USER: D ≤ −10% → %50; D ≤ −12% → %25; D ≤ −15% → %0 (düz). D −10%'un üstüne çıkınca tam boyut.
- LADDER_SOFT (karşılaştırma): D ≤ −10% → %50, D ≤ −20% → %25, hiç tam düz değil.
Doğal ölçekte ve %20 oynaklıkta ayrı (eşikler gerçek hesabın düşüşüne göre değil, gölge eğriye göre; %20 oynaklıkta eşikler aynı yüzde).
Ölçülen: yıllık getiri, Sharpe, gerçekleşen en büyük düşüş, merdivende geçen gün oranı, toparlanma sırasında kaçırılan getiri. Kabul: en büyük düşüşü
en az %25 azaltırken yıllık getiriyi en fazla %20 azaltmak.
