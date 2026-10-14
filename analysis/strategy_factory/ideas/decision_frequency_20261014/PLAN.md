# Karar sıklığı × tahmin ufku matrisi — ön kayıt (2026-10-14, sonuçlar hesaplanmadan)

Kaynak: dış eleştiri ("1 saatlik veri, 1 saatlik tahmin ve saatte bir karar üç ayrı şey; zaman ölçeğini araştırma değişkeni yap").
Strateji araması değil; öngörülebilirlik ve kaba ekonomik büyüklük haritası. Bütün tarih görülmüş → keşif düzeyi.
Araç `tools/decision_frequency.py`. Veri: refresh_20261011 5 dakikalık perp + 5m metrikler + funding, BTC/ETH/SOL, ölçüm 2022-03-01 → 2026-10-11.

## Mumlar ve kararlar
5 dakikalık veriden UTC hizalı 1h, 4h, 12h, 1D mumları (OHLC, hacim, taker delta, quote hacim; OI / kalabalık / top-trader oranı / funding mum
kapanışındaki son değer). Karar her mum kapanışında; giriş kapanış fiyatı.
| karar sıklığı | ufuklar (saat) |
|---|---|
| 1h | 4, 12, 24, 72 |
| 4h | 12, 24, 72, 168 |
| 12h | 24, 72, 168 |
| 1D | 72, 168, 336 |

## Özellikler
Geriye bakış SAAT cinsinden sabit (sinyal sıklıkla değişmez): mom_24h, mom_72h, mom_168h (log getiri), flow_24h (Σ taker delta / Σ hacim),
oi_24h (log OI değişimi), crowd_z ve top_z (90 gün z, 1 saatlik seriden hesaplanıp mum kapanışında örneklenir), volr (son 24 saatin 1h getiri
std'si / son 30 günün), funding (son ödenen). Mum-yerli iki özellik (sıklıkla değişen): bar_ret (son mumun getirisi), bar_flow (son mumun Σdelta/Σhacim).

## Ölçüm (yanlılıksız; zaman ölçeği atlasındaki pencere-içi tahminci kullanılmaz)
- IC: her coin için tam örneklemde, çakışmayan karar noktalarında (her ufuk/mum adımında bir) Spearman; coin ortalaması; %90 GA 30 günlük
  hareketli blok bootstrap (500); iki yarı (2022-03 → 2024-06, 2024-07 → 2026-10) işaret tutarlılığı; BH-FDR bütün hücrelerde.
- Ekonomik büyüklük: nedensel üçte birlik kuralı (özelliğin son 365 günlük yüzdeliği ≥ 2/3 → +1, ≤ 1/3 → −1, işaret IC yönünde), çakışmayan
  karar noktaları; işlem başı brüt ve 20 bps sonrası net ortalama (bps), net isabet, yıllıklaştırılmış net Sharpe.
- Asıl karşılaştırma: aynı (özellik, ufuk) farklı karar sıklıklarında (24h: 1h/4h/12h; 72h: hepsi; 168h: 4h/12h/1D) — IC ve net bps değişiyor mu.
- Karar: bir (özellik, sıklık, ufuk) "umut verici" = %90 GA sıfırı dışlıyor + iki yarıda aynı işaret + 20 bps sonrası net > 0 + BH q ≤ 0.10.
