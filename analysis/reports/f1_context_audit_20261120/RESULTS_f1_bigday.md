# F1'in büyük günlerini önceden seçen boyut çarpanları — sonuç (2026-11-21)

Plan `PLAN_f1_bigday.md` (commit 17ced3da, sonuçlardan önce). Araç `tools/f1_bigday.py`, testler `tests/test_f1_bigday.py`.
Ham `raw/f1_bigday.json`, `raw/f1_bigday_daily.csv`. Defter `F1_BIGDAY_*` (4 satır).

**Hüküm: 0 / 4 RED.**

| aday | Sharpe (F1 1.80) | toplam | DD | kazanç | P | q | p_shift | half1 / half2 / test |
|---|---|---|---|---|---|---|---|---|
| VOL | 1.87 | +1825 % | −24.9 % | +0.071 | 0.255 | 0.82 | 0.083 | +0.19 / −0.08 / −0.02 |
| IMPULSE | 1.70 | +1218 % | −22.9 % | −0.096 | 0.748 | 0.93 | 0.403 | −0.07 / −0.24 / −0.05 |
| FUND | 1.84 | +918 % | −26.5 % | +0.041 | 0.409 | 0.82 | 0.137 | +0.20 / +0.16 / −0.29 |
| MACRO | 1.74 | +916 % | −23.9 % | −0.059 | 0.927 | 0.93 | 0.793 | −0.05 / −0.10 / −0.02 |

Yığınlar (betimleyici): G 1.93 / +1526 % / −26.4 %; H (G × ücret) 2.15 / +3433 % / −18.0 %. H × VOL +7393 % ama DD −22.8 %, Sharpe 2.12 (H'den
düşük); diğer H × aday yığınları H'nin altında.

## Aşama 1 — büyük gün payı ve F1 getirisi çarpan dilimine göre (F1 aktif coin-gün, büyük = hareketin üst %20'si)
| ölçü | 0.5 dilimi | 1 | 1.5 dilimi |
|---|---|---|---|
| VOL | %17.4 büyük, +8 bps | %18.3, +20 | **%24.0, +53** |
| IMPULSE | %17.8, +25 | %20.8, +13 | %21.3, +48 |
| FUND | %20.0, +27 | %22.0, +31 | %17.4, +26 |
| MACRO | — | %19.4, +30 | **%30.9 büyük, +0 bps** (139 gün) |
| ücret (kıyas) | %18.9, +12 | %20.6, +9 | **%20.4, +59** |

## Okuma
- **MACRO:** FOMC / CPI günleri en çok büyük hareket getiren günler (%31), ama F1 o günlerde sıfır kazanıyor: yön yazı tura. F1'in kârı her büyük
  hareketten değil, **kalabalığın boşaldığı** büyük hareketten geliyor. Dış şok kendi başına F1'e yaramıyor.
- **Ücret** büyük günleri seçmiyor (büyük payı her dilimde ~%20); seçtiği şey F1'in **doğru yönde** olduğu günler (+59 bps). Ücretin değeri hareketin
  büyüklüğü değil, yönün tutması.
- **VOL** hem büyük günleri (%24) hem iyi günleri (+53 bps) seçiyor, ama etki dönemler arasında tutmuyor (half2 ve test < 0); yığında getiri artıyor,
  risk daha çok artıyor.
- IMPULSE ve FUND hiçbir şey seçmiyor.
