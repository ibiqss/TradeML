# Bileşen arayışı — keşif taraması ve doğrulama kararı (2026-10-08)

Durum: **KEŞİF, kayıt değil.** Hiçbir claim/registration/rapor üretilmedi; sonuçlar
alpha veya shadow kanıtı değildir. Amaç, önkayıtlı v2 deneyine hangi hipotezin
değeceğine karar vermek.

## Ne yapıldı

`tools/event_study_exploration.py`, kodda önceden sabitlenmiş 41 hipotezi beş
aile üzerinde test etti: funding carry, saat-seans, çok günlük trend, göreli
değer, zorunlu akış vekili. Pencere **2021-01-01 → 2023-08-31**. Çıkışı bu
pencereyi aşan olaylar atıldı; böylece **2023-09 sonrası doğrulama penceresi
bu taramada hiç görülmedi.** Giriş sinyal mumundan sonraki açılışta; olaylar
çakışmasız; "excess" aynı sembolün koşulsuz drift'i düşülmüş getiri; t, gün
bazında kümelenmiş ve olay bazlı olanın küçüğü; q değerleri 41 hipotez
üzerinden BH ve BY.

Çıktı: `analysis/generated/exploration_20261008/event_study_exploration.{json,md}`
(git dışı geçici alan; araç deterministik, yeniden üretilebilir).

## Bulgular

| Hipotez | n | gross bps | t | q_BH | yıllık excess (2021/22/23) |
|---|---:|---:|---:|---:|---|
| 30g trend, 72s tut | 957 | 102.6 | 2.95 | 0.066 | 133 / 134 / 18 |
| 30g trend, 168s tut | 411 | 251.4 | 2.68 | 0.076 | 580 / 97 / −27 |
| Çift z≥2 geri dönüş, 24s | 634 | −54.7 | −2.36 | — | −37 / −70 / −71 |
| Yukarı şok fade, 24s | 361 | −132.2 | −2.52 | — | — |
| Yüksek funding short, 24s (SOL) | 94 | −226.6 | −1.85 | — | — |
| Saat-seans (24 hipotez) | ~2.900 | −5…+6 | — | ≥0.57 | maliyetin çok altında |

Ortak tema: **geri dönüş fikirleri başarısız, devam (momentum) baskın.** Çiftlerde
geri dönüşün sistematik kaybı, yukarı şokların devam etmesi ve yüksek funding'e
karşı short'un kaybetmesi aynı yöne işaret ediyor. Bunların tersini (göreli
momentum vb.) şimdi "bulgu" saymak sonradan yön çevirmektir; ancak ayrı
önkayıtlı hipotez olarak test edilebilir.

## Güç kontrolü: doğrulama 3 coin / 3 yılla kapanmıyor

`research_statistics.power_budget` ile (α=5%, güç=80%, maliyet 20 bps, doğrulama
2023-09 → 2026-09):

| Tasarım | n | etkin oran | M | gereken gross | keşifte ölçülen |
|---|---:|---:|---:|---:|---:|
| trend h72 | 1.098 | 0.5–0.7 | 2–4 | 110–137 bps | 102.6 |
| trend h168 | 474 | 0.5–0.7 | 2–4 | 256–327 bps | 251.4 |

Hepsi `POWER_COST_BLOCKED`. Keşif etkileri ayrıca kazanan laneti nedeniyle
şişkindir ve trend 2023'te zayıflamış görünüyor. Yani en iyi aday bile mevcut
kapsamla istatistiksel olarak doğrulanamaz; kapı amacına uygun çalışıyor.

## Karar gereken seçenekler (kullanıcı)

1. **Genişlik:** trend yalnız OHLCV ister; mevcut 11 coin'lik 1h veri doğrulama
   örneklemini ~3–4 kat büyütür. 3 coin tercihine aykırı, ama güç açığını
   en ucuz kapatan yol bu.
2. **Daha uzun doğrulama:** keşfi 2020–2021'e daraltıp 2022-01 → 2026-09'u
   doğrulamaya ayırmak. Keşif örneklemi küçülür.
3. **Portföy düzeyinde test:** bileşenleri tek tek değil, düşük korelasyonlu
   2–3 bileşenin birleşik günlük getirisini tek hipotez (M=1) olarak test etmek.
   Bileşenler önce ayrı ayrı tanımlanıp sabitlenmeli.
4. **İleriye dönük birikim:** 3 coin'de kalıp shadow/paper forward verisini
   kanıt kaynağı yapmak; yavaş ama tek temiz OOS.

Seçimden sonra sıradaki adım, seçilen tasarımın tam blueprint'i ve
`research_plan_v2` kaydıdır (feasibility kaydı dahil).
