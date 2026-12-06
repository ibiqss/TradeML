# CROWD-F1 / G / H Ters-Tepki Boyutlama (Pullback Boost) ve Funding Carry — Sonuçlar

- **Tarih:** 2026-12-06
- **Ön-kayıtlı plan:** [`PLAN_f1_pullback_carry.md`](PLAN_f1_pullback_carry.md) (commit `4efe2c46`)
- **Uygulama:** [`tools/f1_pullback_carry.py`](../../../tools/f1_pullback_carry.py) · **Testler:** [`tests/test_f1_pullback_carry.py`](../../../tests/test_f1_pullback_carry.py) (`3 passed`)
- **Ham çıktılar:** [`raw/f1_pullback_carry.json`](raw/f1_pullback_carry.json) · [`raw/f1_pullback_carry_daily.csv`](raw/f1_pullback_carry_daily.csv)
- **Kayıt defteri:** `analysis/reports/trial_ledger.jsonl` (6 satır eklendi, `posthoc=True`, 3 aile)
- **Motor paritesi (`rule=None` vs `f1_climax_exits.simulate_coin_climax(..., None)`):** `max |diff| = 0.0`

---

## 1. Özet Hüküm

**`2 / 6 PAPER-İZLEME` (her ikisi de `SPIKE30_VOLCAP10` kombosu; tek başına `PULLBACK` ve `CARRY` `0/4 RED`):**

1. **Bulgu B (`CARRY_TILT`, `CARRY_DEFEND`) — ELENDİ (`RED`):**
   - Tek başına `CARRY_TILT` (`P=0.247`, `h2 -0.083`, `test -0.003`, `BTC/ETH` eksi, `13 alt 6/13`) ve `CARRY_DEFEND` (`P=0.515`, `eq_dd -5.1pp`) başarısız.
   - `SPK30_VC10_CARRY`, `BASE`'e karşı `PAPER-İZLEME` (`F1 2.02, H 2.35`) alsa da **ön-kayıtlı ek değer kuralında `SPIKE30_VOLCAP10` üstüne istatistiksel kazanç ekleyemedi** (`vs_SPIKE30_VOLCAP10`: `F1 P=0.248`, `H P=0.377`, `13 alt 6/13 med -0.02`, 53g ileride `0` tetiklenme). **Canlıya alınmaz.**
2. **Bulgu A (`PULLBACK_15X`, `SPK30_VC10_PB15`) — MAJÖRLERDE ÇOK GÜÇLÜ, ALTCOİNLERDE `OVERFIT_RISK_ALTS`:**
   - Tek başına `PULLBACK_15X`: Majörlerde `F1 1.90 (P=0.006)`, `H 2.25 (P=0.001)`, 53g ileride `SOL_H +133.4% → +142.3%` — ama `test -0.010` ve 13 altcoinde `5/13 (med -0.01)` nedeniyle `RED`.
   - **`SPK30_VC10_PB15` (`SPIKE30_VOLCAP10 + PULLBACK_15X`):**
     - Majörlerde 6/6 kapıyı çok güçlü geçti: `F1 2.06 (P=0.019, q=0.027)`, `G 2.21 (P=0.009)`, **`H 2.42 (P=0.0035, pozitif ay %69.6, Ex20 +557%)`**, `SOL_H 1.89 (+10,131%, Ex20 +355%)`.
     - **`SPIKE30_VOLCAP10` üstüne net ek değer:** `F1 +0.100 (P=0.0075)`, `H +0.098 (P=0.0015)`.
     - **53g dokunulmamış sunucu ilerisi:** `H +80.4% → +82.8%` (**DD `-2.72% → -2.18%`**), `SOL_H +115.5% → +123.7%`.
     - **Ancak 13 görülmemiş altcoinde `OVERFIT_RISK_ALTS` (`6/13`, medyan Δ `-0.01`; `vs SPIKE30_VOLCAP10` `5/13`, medyan `0.66 → 0.62`):** İnce likiditeli altcoinlerde `<-1σ` ters hareket bazen sahte tepki değil gerçek kırılım olduğu için `1.5×` büyütme ters tepebiliyor.
3. **Canlı karar:**
   - **Canlı `SOL` için en temiz, sıfır bayraklı çekirdek:** **`H + SPIKE30_VOLCAP10`** (6/6 kapı, 8/13 altcoin temiz `0.56 → 0.66`, `tools/crowd_live.py` içinde kodlandı ve `148/148` production testinden geçti).
   - `SPK30_VC10_PB15` majör-spesifik aday olarak kenarda / paper izlemede tutulur; canlıya körlemesine eklenmez.

---

## 2. 4.5 Yıllık Ana Tablo (`2022-03-01 → 2026-10-14`, Saatlik MTM + Gerçek Funding)

| Varyant | Aile | `F1` Sh (`Δ`, `P` / `q`) | `h1 / h2 / test` Δ | `H` Sh (`P`) / PozAy / `Ex20` | `vs SPIKE30_VC10` (`F1` / `H` `P`) | `SOL_H` Sh / `Ex20` | 13 Alt (`vs F1` / `vs SPK`) | Karar |
|---|---|---:|---|---|---|---:|---|---|
| `BASE` | — | 1.79 | — | 2.15 / 60.7% / +281% | — | 1.68 / +118% | baz (`0.56`) | Referans |
| `SPIKE30_VOLCAP10` | *(Çalışma 4)* | 1.96 (+0.164, 0.080/0.159) | `+0.146 / +0.346 / +0.044` | 2.32 (0.025) / 66.1% / +429% | baz | 1.84 / +285% | **8/13 (+0.03, med `0.66`)** | **`PAPER-İZLEME`** *(temiz)* |
| `PULLBACK_15X` | 1 | 1.90 (+0.102, 0.006/0.012) | `+0.198 / +0.031 / -0.010` | 2.25 (0.001) / 64.3% / +378% | — | 1.73 / +154% | 5/13 (-0.01, med `0.50`) | `RED` (`test < 0`) |
| `PULLBACK_3D_15X` | 1 | 1.83 (+0.037, 0.110/0.110) | `+0.052 / +0.021 / +0.021` | 2.18 (0.077) / 60.7% / +313% | — | 1.69 / +122% | 6/13 (0.00, med `0.57`) | `RED` |
| `CARRY_TILT` | 2 | 1.85 (+0.058, 0.247/0.493) | `+0.214 / -0.083 / -0.003` | 2.19 (0.286) / 60.7% / +285% | — | 1.78 / +168% | 6/13 (-0.01, med `0.60`) | `RED` |
| `CARRY_DEFEND` | 2 | 1.79 (+0.000, 0.515/0.515) | `+0.146 / -0.138 / -0.005` | 2.15 (0.504) / 62.5% / +238% | — | 1.71 / +111% | 7/13 (+0.01, med `0.58`) | `RED` |
| **`SPK30_VC10_PB15`** | **3** | **2.06 (+0.264, 0.019/0.027)** | **`+0.349 / +0.375 / +0.031`** | **2.42 (0.004) / 69.6% / +557%** | **`+0.100 (0.008)` / `+0.098 (0.002)`** | **1.89 / +355%** | 6/13 (-0.01) / `5/13 (-0.01)` | **`PAPER-İZLEME`** *(OVERFIT_RISK_ALTS)* |
| `SPK30_VC10_CARRY` | 3 | 2.02 (+0.221, 0.027/0.027) | `+0.344 / +0.317 / +0.010` | 2.35 (0.019) / 67.9% / +403% | `+0.057 (0.248)` / `+0.022 (0.377)` | 1.91 / +339% | 9/13 (+0.07) / `6/13 (-0.02)` | `PAPER-İZLEME` *(ek değer yok)* |

---

## 3. Dokunulmamış 53 Günlük Canlı Sunucu İleri Testi (`2026-10-14 → 2026-12-05`)

| Varyant | `F` Top (DD) | `G` Top (DD) | `H` Top (DD) | `SOL_H` Top (DD) | Tetikleme (`pb / carry / vc / tp`) |
|---|---:|---:|---:|---:|---|
| `BASE` | +42.63% (-4.12%) | +61.67% (-4.61%) | +84.45% (-3.56%) | +133.40% (-6.12%) | `0 / 0 / 0 / 0` |
| `SPIKE30_VOLCAP10` | +40.91% (-4.14%) | +59.64% (-4.62%) | +80.42% (-2.72%) | +115.53% (-5.85%) | `0 / 0 / 19 / 12` |
| `PULLBACK_15X` | +43.81% (-3.87%) | +64.45% (-4.35%) | +86.71% (-3.88%) | **+142.29%** (-6.12%) | `6 / 0 / 0 / 0` |
| **`SPK30_VC10_PB15`** | +42.14% (-3.89%) | +62.51% (-4.36%) | **+82.75% (-2.18%)** | **+123.72%** (-5.85%) | `6 / 0 / 19 / 12` |
| `CARRY_TILT / SPK30_VC10_CARRY` | *(0 tetikleme — funding sakin)* | — | — | — | `0 / 0 / ...` |
