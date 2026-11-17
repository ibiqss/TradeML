# CROWD-F1 kademeli kısmi kâr al — sonuç (2026-11-17)

Plan `PLAN_f1_partial_tp.md` (commit 4d2544da, sonuçlardan önce). Araç `tools/f1_partial_tp.py`, testler `tests/test_f1_partial_tp.py` (commit e5763c4c).
Ham: `raw/f1_partial_tp.json`, günlük seriler `raw/f1_partial_tp_series.parquet`. Trial ledger'a 6 satır (`f1_partial_tp_v1`).
**Karar: 0 / 6 — hepsi RED.** Canlı ve paper değişmez.

## Varyantlar (üç coin, Sharpe / toplam % / maks. DD)
| varyant | dolum | seçim | test (son 11 ay) | Sharpe kazancı yarı1 / yarı2 / test | P(kazanç ≤ 0) | q | SOL fark puanı seçim / test | üçlü seçim / test | karar |
|---|---|---|---|---|---|---|---|---|---|
| **F1** | — | 1.84 / +%563 / −22.1 | 1.64 / +%58.5 / −20.2 | — | — | — | — | 2.31 / 1.86 | taban |
| TP_EP_3 (+1σ 1/3, +2σ 1/3) | 511 | 2.03 / +%258 / −14.5 | 1.33 / +%24.6 / −12.8 | +0.31 / +0.08 / −0.31 | 0.33 | 0.66 | −32 / −13 | 2.49 / 1.71 | RED |
| TP_EP_H1 (+1σ 1/2) | 307 | 2.02 / +%290 / −15.5 | 1.28 / +%26.0 / −14.9 | +0.28 / +0.07 / −0.36 | 0.32 | 0.66 | −29 / −13 | 2.44 / 1.67 | RED |
| TP_EP_H2 (+2σ 1/2) | 204 | 1.98 / +%354 / −16.6 | 1.65 / +%39.7 / −14.5 | +0.23 / +0.07 / +0.01 | 0.18 | 0.66 | −19 / −7 | 2.44 / 1.88 | RED (P) |
| TP_EP_3_PCT (+%2 1/3, +%4 1/3) | 664 | 1.91 / +%184 / −14.4 | 1.27 / +%21.1 / −11.6 | +0.16 / −0.00 / −0.37 | 0.56 | 0.69 | −51 / −17 | 2.39 / 1.66 | RED |
| TP_DAY_3 (günlük merdiven) | 1161 | 1.80 / +%379 / −19.8 | 1.50 / +%42.3 / −16.9 | −0.02 / +0.00 / −0.14 | 0.70 | 0.70 | −16 / −7 | 2.33 / 1.76 | RED |
| TP_DAY_H1 (günlük +1σ 1/2) | 873 | 1.80 / +%377 / −19.8 | 1.50 / +%41.0 / −15.4 | +0.05 / −0.09 / −0.14 | 0.69 | 0.70 | −12 / −8 | 2.33 / 1.76 | RED |

## Okuma
- Beklenti tuttu: kısmi hedef, tabanla tam kâr al arasında bir karışım. DD 5–8 puan sığlaşıyor ama getiri yarıya iniyor (seçim +%563 → +%184–354,
  test +%58.5 → +%21–42).
- Epizot düzeyi hedefler seçimde Sharpe'ı yükseltiyor (+0.15–0.19), testte (son 11 ay) düşürüyor (−0.31 / −0.37). TP_EP_H2 tek varyant olarak
  üç dönemde ≥ 0, ama P = 0.18 ve q = 0.66: ayırt edilemez; test getirisi tabanın üçte ikisi.
- **SOL'da her varyant her dönemde zarar ettiriyor** (seçim −12 ile −51 puan, test −7 ile −17). Canlı yalnız SOL; SOL'un kârı büyük, uzun koşulardan
  geldiği için (anatomi: 23 adet 10+ günlük epizot, SOL toplamının tamamı) hedefler en çok SOL'da pahalı.
- Sabit yüzde (+%2 / +%4) en kötüsü: SOL için çok yakın (σ ≈ %4.3), koşuların başında satıyor.

## Sonuç
Kısmi kâr al kayıp volatilitesini azaltıyor ama F1'in kârını taşıyan koşuları kırpıyor; canlıdaki tek coin olan SOL'da net zararlı. Mevcut kural
(her 00:00'da yeniden değerlendir, 4σ felaket stopu) kalır. Kâr kilidi (f1_lock_add) ve tam kâr al (R3) ile birlikte çıkış ailesi kapandı.
