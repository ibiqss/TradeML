# CROWD-F1 fonlama + açık kontrat teyidi — sonuç (2026-11-19)

Plan `PLAN_f1_fund_oi_confirm.md` (commit 82818d88, sonuçlardan önce). Araç `tools/f1_fund_oi.py`, testler `tests/test_f1_fund_oi.py` (commit a4b529b1).
Taban aynı defterden yeniden üretildi ve `research_core.crowd(0.75)` ile birebir eşleşti. Ham: `raw/f1_fund_oi.json`, `raw/f1_fund_oi_series.parquet`.
Trial ledger 3 satır (`f1_fund_oi_v1`). **Karar: 0 / 3 — hepsi RED.** Canlı ve paper değişmez.

## Sonuçlar (üç coin; Sharpe / toplam % / maks. DD)
| varyant | seçim | test (son 11 ay) | Sharpe kazancı yarı1 / yarı2 / test | P(kazanç ≤ 0) | q | üçlü seçim / test | karar |
|---|---|---|---|---|---|---|---|
| **F1** | 1.84 / +%563 / −22.1 | 1.64 / +%58.5 / −20.2 | — | — | — | 2.31 / 1.86 | taban |
| FUND_OI (kullanıcının kuralı) | **2.04** / +%281 / **−12.9** | 1.64 / +%37.5 / **−10.6** | +0.17 / +0.26 / **−0.005** | 0.127 | 0.38 | 2.50 / 1.88 | RED (test ≈ 0, P > 0.10) |
| FUND_ONLY | 1.96 / +%346 / −17.0 | 1.33 / +%32.6 / −13.5 | +0.31 / −0.15 / −0.31 | 0.45 | 0.68 | 2.49 / 1.70 | RED |
| OI_ONLY | 1.77 / +%341 / −17.2 | 1.57 / +%43.6 / −16.5 | −0.23 / +0.14 / −0.08 | 0.72 | 0.72 | 2.27 / 1.83 | RED |

## Teyitli / teyitsiz günler (FUND_OI, seçim + test, coin başına; F1 tabanının günlük getirisi, 1/3 ağırlıkta bps)
| coin | teyitli gün | teyitsiz gün | belirsiz | teyitli bps/gün | teyitsiz bps/gün |
|---|---|---|---|---|---|
| BTC | 239 | 695 | 5 | 7.4 | 6.4 |
| ETH | 241 | 687 | 4 | 13.6 | 5.2 |
| SOL | 212 | 695 | 2 | 20.0 | 12.7 |

## Okuma
- İki koşulun birlikte sağlandığı günler (~%25) her coinde daha iyi, ama teyitsiz günler (~%75) de açıkça kârlı. Kural günlerin dörtte üçünde
  boyutu yarıya indirdiği için getiri yarıya iniyor, düşüş de yarıya iniyor (−22 → −13; testte −20 → −11).
- Risk-ayarlı: seçimde belirgin iyileşme (+0.20 Sharpe, iki yarıda da pozitif), son 11 ayda sıfır (1.64 → 1.64). Ön kayıtlı kapılar: P = 0.127
  (eşik 0.10), test kazancı −0.005 (eşik ≥ 0) → RED. Sınırda bir ret; ayrıştırmalar tek başına hiçbir şey taşımıyor (yalnız fonlama testte −0.31,
  yalnız OI seçimde −0.07), etki iki koşulun birleşiminden geliyor.
- Bu kurallar ailesinde şimdiye kadar en yakın gelen katman; ama test döneminde katkı yok, seçimde görülen iyileşme ileriye taşınmamış.

## Canlı boyutta
Canlı G, yalnız SOL, ~10 $: teyitsiz günlerde 0.07 SOL ≈ 5 $, Binance minimumunun sınırında; günlerin ~%75'inde boyut minimumda ya da altında
kalırdı. Kural geçseydi bile bugünkü canlı sermayede pratikte "çoğu gün işlem yok" anlamına gelirdi.

## Sonuç
RED. Kural, aynı riskte biraz daha düzgün bir eğri veriyor ama son 11 ayda Sharpe'a katkısı yok. Parametre (eşik, 24 s pencere, 0.5 oranı)
taraması yapılmaz; aynı aile için yeni bir deneme ancak yeni bir mekanizma gerekçesiyle ve yeni bir ön kayıtla açılır.
