# XSM_STOP50 ve XSM_CHAND_4S — dakikalık stop dolumuyla yeniden ölçüm — sonuç (2026-11-23)

Plan: [PLAN_xsm_stops.md](PLAN_xsm_stops.md) (commit 93eda4f4, sonuçlardan önce; DATA_SEEN, posthoc). Araç: `tools/xsm_stops_minute.py`
(kurallar `tools/smart_stops_study.py`'den, yalnız dolum değişti); test `tests/test_xsm_stops_minute.py` (3/3). Ham: `raw/xsm_stops.json`,
`raw/xsm_stops_daily.csv`. Veri: `data/snapshots/xsm_stops_20261123` (17 MB, 398 tetik günü × 1m son fiyat, doğrudan `data.binance.vision`,
sha256 manifest; eksik 0, günlük modele düşen tetik 0). Dönem SEL0 → END (2022-03-01 → 2026-10-13), tek başına XSM tam boy.

## Hüküm
- **XSM_STOP50 → paper risk kuralı (kriter geçti).** Dakikalık orta dolumda Sharpe 1.51 ≥ NOSTOP 1.45 − 0.05; en kötü gün −%13.5 vs −%32.8
  (+19 puan).
- **XSM_CHAND_4S → bırakılır (kriter geçmedi).** STOP50'ye göre eşleştirilmiş Sharpe kazancı +0.10 ama P(kazanç ≤ 0) = 0.242 > 0.20.
  Resmi statü her ikisi için posthoc / RED kalır (kaynak çalışma kapıdan geçmemişti); STOP50 bir strateji değil, risk kuralı olarak girer.

## Tablo (XSM tek başına)

| varyant | dolum | Sharpe | toplam % | DD % | en kötü gün | en kötü ay | son 3 ay | tetik | ek kayma bps (ort / medyan / p90) |
|---|---|---|---|---|---|---|---|---|---|
| NOSTOP | — | 1.45 | 2 421 | −50.9 | **−32.8** | −28.2 | 1.78 | — | — |
| STOP50 | günlük + 5 bps (eski) | 1.54 | 2 754 | −50.2 | −12.8 | −24.4 | 1.33 | 60 | — |
| **STOP50** | **dakikalık orta** | **1.51** | 2 582 | −50.3 | **−13.5** | −24.5 | 1.30 | 60 | 111 / 40 / 316 |
| STOP50 | dakikalık uç (sınır) | 1.49 | 2 410 | −50.4 | −14.2 | −24.6 | 1.27 | 60 | 222 / 81 / 633 |
| CHAND_4S | günlük + 5 bps (eski) | 1.68 | 3 424 | −44.2 | −12.3 | −20.3 | 0.28 | 375 | — |
| CHAND_4S | dakikalık orta | 1.61 | 2 870 | −44.6 | −12.5 | −20.6 | **0.24** | 375 (215 iz + 160 sabit) | 45 / 17 / 83 |
| CHAND_4S | dakikalık uç (sınır) | 1.53 | 2 344 | −45.1 | −12.6 | −20.9 | 0.20 | 375 | 91 / 35 / 167 |

Yıllık Sharpe (dakikalık orta): NOSTOP −0.53 / 0.91 / 1.49 / 1.61 / 2.93; STOP50 −0.50 / 0.85 / 1.64 / 2.37 / 2.35;
CHAND_4S −0.40 / 0.83 / 1.95 / 2.76 / 2.07 (2022 → 2026).

Eşleştirilmiş Sharpe kazancı (blok bootstrap): STOP50_M1 − NOSTOP +0.07 (90 % GA −0.25 … +0.38, P 0.38);
CHAND_4S_M1 − STOP50_M1 +0.10 (−0.14 … +0.32, **P 0.242**); uç dolumda +0.04 (P 0.37).

## G + 0.5 × XSM (portföy etkisi)

| XSM kuralı | Sharpe | DD % | en kötü gün | en kötü ay | son 3 ay |
|---|---|---|---|---|---|
| NOSTOP | 2.33 | −27.2 | −16.4 | −20.2 | 2.80 |
| **STOP50 (dakikalık)** | **2.37** | −27.5 | **−8.3** | −21.0 | 2.66 |
| CHAND_4S (dakikalık) | 2.42 | −27.0 | −8.3 | −19.6 | 1.92 |

## Okuma
- **STOP50 ucuz kuyruk sigortası:** 60 tetik, tetik başı ortalama ~111 bps ek kayma (bazı günler %3+), ama tek günlük felaketi −%33'ten
  −%13'e çekiyor; Sharpe ve toplam getiri NOSTOP'tan kötü değil. Portföyde en kötü gün −%16 → −%8.
- **CHAND_4S'in avantajı dakikalık dolumda eridi** (günlükte 1.68 → 1.61; toplam %3 424 → %2 870) ve son 3 ayda çok zayıf (0.24 vs 1.30):
  iz süren stop son dönemde kazananları erken kesiyor. Kazanç istatistik olarak ayrışmıyor (P 0.24) → gölge izlemeye bile almıyoruz.
- Dakikalık dolum günlük modelden kötü ama sınırlı: kayma büyük coinlerde değil, gap'li alt short'larında yoğunlaşıyor (p90 ~316 bps).

## Karar
- Paper planında XSM bacağına **±%50 sabit stop (giriş fiyatına göre, haftalık bacak boyunca)** eklenir.
- CHAND_4S kapanır; aynı ailede yeni iz süren stop denemesi bu veriyle yapılmaz (DATA_SEEN).
- Defter: `XSM_STOP50_M1` (RISK_RULE), `XSM_CHAND_4S_M1` (RED), ikisi de `posthoc`, `REMEASURE_FILLS`.
