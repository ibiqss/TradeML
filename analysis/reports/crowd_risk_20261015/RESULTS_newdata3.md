# Net Fed likiditesi, Bitfinex balinaları, Kore primi (+ sert filtreler) — sonuç (2026-10-17)

Planlar: `PLAN_newdata3.md` (commit 1d4d2c89, veri inerken), `PLAN_hard_filters.md` (commit b93201d3). JSON: `newdata3/newdata3_edge.json`
(tam), `newdata3/newdata3_edge_fred_upbit.json` (Bitfinex'ten önceki koşu, aynı sayılar), `newdata3/hard_filters.json`.
Bitfinex saatlik pos.size (1m anahtarı HTTP 429 verdi; saatlik anahtar aynı seriyi saat sınırında verir).

## Bağımsız kurallar — 0 / 10 kabul (Holm 10 test üzerinden)
| kural | seçim 1g / 3g (yarılar) | son 11 ay | şans p | CROWD korelasyonu | not |
|---|---|---|---|---|---|
| Likidite 13 hafta (genişlerken long) | 0.60 / 0.65 (0.8 / 0.3–0.5) | −0.56 / −0.85 | 0.05 / 0.06 | 0.11 | 2022–25 pozitif, 2026 −1.3 / −1.7 |
| Likidite 4 hafta | 0.15 / 0.52 | 0.12 / 0.13 | 0.25 / 0.10 | 0.10 | yalnız 2022 |
| Bitfinex balinaları izle | −0.31 / −0.55 | 0.61 / 0.46 | 0.54 / 0.80 | 0.15 | |
| Bitfinex balina long + perakende short | 0.59 / 0.17 | 1.70 / 1.19 | 0.52 / 0.66 | 0.65 / 0.49 | CROWD'un aynası, şans dışı değil |
| Kore primi karşıt | −0.27 / −0.14 | −0.69 / −0.90 | 0.55 / 0.59 | 0.36 / 0.31 | |

## CROWD yumuşak katmanları — 0 / 4 (M seçim 1.56, yarılar 2.14 / 0.80, son 11 ay 1.55)
Likidite 4h 1.42 / 1.27; likidite 13h 1.50 / 1.16; Bitfinex hizalı 1.20 / 1.62; Kore hizalı 1.41 / 1.44.

## CROWD sert filtreleri (işlem atla, aynı risk) — 0 / 6
| filtre | atlanan | seçim (yarılar) | son 11 ay | DD |
|---|---|---|---|---|
| likidite uyumu 13h / 4h | %50 / %45 | 1.34 / 1.17 | 0.63 / 1.01 | −36.8 / −26.7 |
| likidite vetosu 13h / 4h | %23 / %16 | 1.31 / 1.48 | 0.25 / 1.21 | −26.9 / −24.3 |
| Kore uyumu / vetosu | %35 / %9 | 1.29 / 1.34 | 1.05 / 1.05 | −26.7 / −21.8 |

## Hüküm
REJECTED. Net Fed likiditesinin 13 haftalık yönü 2022–25'te kriptoyla aynı yönde (seçim Sharpe ~0.6, şans p ~0.05) ama son 11 ayda tersine
dönmüş; CROWD'a katman ya da filtre olarak eklendiğinde 2024 sonrası bozuyor. Bitfinex marjin balinaları ve Kore primi bilgi taşımıyor.
OKX notu: OKX'in resmi geçmiş veri sayfası yalnız işlem geçmişi (2021-09), mum (2023-07), funding (2022-03), L2 emir defteri (2023-03) ve borç
faizi (2021-12) sunuyor; likidasyon arşivi yok (statik dosya yolları 404), REST likidasyon uç noktası yalnız son ~1 gün.
