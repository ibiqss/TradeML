# CROWD_MA200 işlem bazında risk, sert stoplar ve düşüş merdiveni — sonuç (2026-10-15; görülmüş tarih)

Plan: PLAN_trade_risk.md (6ff91d7a + 5e27fc24). Araç `tools/crowd_trade_risk.py`; ham `crowd_trade_risk.json`. Doğal ölçek (coin başına 1/3), taker.

## İşlem profili (stopsuz; işlem = aynı yönde kesintisiz pozisyon)
610 işlem; süre medyan 3 gün, %90'ı ≤ 14 gün, en uzun 49 gün. İsabet %40; ortalama kazanç +2.3%, ortalama kayıp −0.9% (özsermaye).
En kötü işlem −5.7% özsermaye (ETH short 2022-11-10, FTX haftası); %5 kötü işlem −2.1%. Fiyatın işlem boyunca en fazla aleyhe gitmesi: medyan −3.3%,
%90 −8.5%, %99 −20.5%, en kötü −40%. Arka arkaya en uzun zararlı işlem: BTC 6, ETH 10, SOL 8.
%20 oynaklık ölçeğinde (×0.59): en kötü işlem ≈ −3.4%, ortalama kayıp ≈ −0.5% özsermaye.

## Sert stop (giriş fiyatından)
| stop | mod | tetiklenme | en kötü işlem | yıllık getiri | Sharpe | en büyük düşüş | son 11 ay |
|---|---|---|---|---|---|---|---|
| yok | — | — | −5.7% | 51.5% | 1.38 | −25.4% | +51.8% |
| %3 | bekle / yeniden gir | %53 / %55 | −2.7% | 24.1 / 38.3% | 0.93 / 1.13 | −21.5 / −26.9% | +48 / +38% |
| %5 | bekle / yeniden gir | %28 / %32 | −2.7% | 30.2 / 36.4% | 1.02 / 1.07 | −27.0 / −30.4% | +47 / +45% |
| %8 | bekle / yeniden gir | %12 / %15 | −3.0% | 41.3 / 36.2% | 1.19 / 1.06 | −28.8 / −32.7% | +44 / +45% |
| %12 | bekle / yeniden gir | %5 / %6 | −4.2% | 46.7 / 45.2% | 1.30 / 1.25 | −26.8 / −27.7% | +48 / +49% |
Karar: **hiçbiri kabul edilmedi.** Sert stop tek işlemin en kötü kaybını yarıya indiriyor ama getiriyi %10–55 düşürüyor ve **en büyük düşüşü
azaltmıyor, çoğunda artırıyor** (−25 → −27…−33): stoplanan işlemlerin çoğu sonra dönüyor, kayıplar kesilip kazançlar kaçırılıyor.

## Portföy düşüş merdiveni
| ölçek | kural | yıllık getiri | Sharpe | en büyük düşüş | son 11 ay | azaltılmış gün | kaçırılan |
|---|---|---|---|---|---|---|---|
| doğal | yok | 51.5% | 1.38 | −25.4% | +51.8% | — | — |
| doğal | −10 %50 / −12 %25 / −15 düz | 22.9% | 0.87 | **−32.7%** | +2.6% | %37 | 105 puan |
| doğal | −10 %50 / −20 %25 | 33.0% | 1.11 | −23.4% | +17.1% | %37 | 67 puan |
| %20 oyn. | yok | 29.3% | 1.38 | −15.3% | +29.5% | — | — |
| %20 oyn. | −10 / −12 / −15 | 26.9% | 1.31 | −15.7% | +26.3% | %10 | 9 puan |
Karar: **kabul edilmedi.** Doğal ölçekte merdiven en büyük düşüşü artırıyor (−25 → −33) ve getiriyi yarıdan fazla kesiyor: düşüş dönemlerinden çıkış
birkaç sert toparlanma gününe bağlı; boyut küçükken o günler kaçırılıyor, toparlanma gecikiyor. %20 oynaklıkta eşiklere nadiren ulaşılıyor, etkisi küçük.

## Sonuç
Bu stratejide risk **pozisyon büyüklüğüyle** yönetilmeli: istenen en kötü düşüşe göre hedef oynaklık seçilir. En büyük düşüş oynaklıkla doğrusal:
≈ −25% × (hedef oynaklık / %34). %15 oynaklık → ≈ −11%; %12 → ≈ −9%; %10 → ≈ −7.5%. Tek işlem kaybı da aynı oranda küçülür.
Felaket stopu (yalnız sistem/borsa kesintisi için) ve kill-switch (tarihsel en kötünün ~1.5 katı) yerinde kalır.
