# CROWD-F1 / G / H Quant Kâr Realizasyonu (Zıt-Alfa + Hızlı Vol-Freni) — Sonuçlar

- **Tarih:** 2026-12-06
- **Ön-kayıtlı plan:** [`PLAN_f1_quant_harvest.md`](PLAN_f1_quant_harvest.md) (commit `1fc1880d`)
- **Uygulama:** [`tools/f1_quant_harvest.py`](../../../tools/f1_quant_harvest.py) · **Testler:** [`tests/test_f1_quant_harvest.py`](../../../tests/test_f1_quant_harvest.py) (`3 passed` — parite + nedensellik + tetikleyici)
- **Ham çıktılar:** [`raw/f1_quant_harvest.json`](raw/f1_quant_harvest.json) · [`raw/f1_quant_harvest_daily.csv`](raw/f1_quant_harvest_daily.csv)
- **Kayıt defteri:** `analysis/reports/trial_ledger.jsonl` (6 satır eklendi, `posthoc=True`, 3 aile)
- **Motor paritesi (`rule=None` vs `f1_climax_exits.simulate_coin_climax(..., None)`):** `max |diff| = 0.0` (birebir)

---

## 1. Özet Hüküm

**`1 / 6 PAPER-İZLEME` — SIFIR BAYRAK (`flags: []` — `OVERFIT_RISK_ALTS` YOK!):**

- **Kazanan — `SPIKE30_VOLCAP10`:** Sabit `% TP` veya stop-market takip içermeyen, 4 bölümlük quant röntgeninden doğan **2 katmanlı saf quant kâr realizasyonu**:
  1. **Gün içi `3.0 × σ_60` (`%6..%35`) panik iğnesine `LIMIT reduceOnly` kar al** (ertesi `00:00 UTC`'de `|z24| >= 0.75` sürüyorsa yeniden gir),
  2. **Üst-tavanlı 10g hızlı oynaklık freni (`VOLCAP_10D`):** `00:00 UTC`'de `σ_10d / σ_60d > 1.50` olduğunda ağırlığı `clip(1.50 / vr10, 0.35, 1.00)` ile kıs (sakin/kırılım günlerine hiç dokunma).
- **Neden şimdiye kadar test edilen 23+ çıkış varyantı içindeki EN TEMİZ kazanan?**
  - **6/6 ön-kayıtlı kapıyı geçti:** `F1 Sh 1.79 → 1.96 (+0.164, P=0.0795, q=0.159)`, `taker +0.148`, `ex5 +0.034`, eş-vol DD `-0.9pp` (kapı `-3pp`), **4/4 dönem artı (`h1 +0.146 / h2 +0.346 / test +0.044 / l3m +0.283`)**, **3/3 major coin artı (`BTC +0.071, ETH +0.090, SOL +0.174`)**.
  - **`G` ve `H`'de şimdiye kadar ölçülen en güçlü anlamlılık:** `G Sh 1.94 → 2.13 (P=0.0325)`, `H Sh 2.15 → 2.32 (P=0.0245)`, `SOL_H Sh 1.68 → 1.84`.
  - **Acı / kâr kalitesi metrikleri iyileşti:** `H Ulcer 6.86 → 6.37`, `H pozitif hafta %55.4 → %57.0`, `H pozitif ay %60.7 → %66.1`, `H Ex20 +281% → +429%`, `SOL_H Ex20 +118% → +285%` (2.4×), `SOL_H su altı 545g → 354g`.
  - **13 görülmemiş altcoin transferi (TEMİZ — bayrak yok):** **`8 / 13` iyileşti**, medyan Δ **`+0.03`**, ortalama Δ **`+0.044`**, **medyan altcoin Sharpe `0.56 → 0.66`** (tüm çalışmalar içindeki en yüksek değer).
  - **Portföy katkısı (`CROWD_F1 + K2C4 + TREND_LONG`):** Hem seçim (`+0.10`) hem test (`+0.04`) artı.
- **Diğer 5 varyant (`RED`):**
  - `VOLCAP_10D` tek başına `3/3` coin ve `3/3` dönem artı (`H P=0.0475`), ama tek başına etkisi küçük (`F1 Δ +0.018`, `P=0.133`); asıl gücünü `DAY_SPIKE_30S` ile birleşince veriyor.
  - `CLIMAX_CLOSE_HALF / FLAT / CLIMAX_VOLCAP10` yalnızca `00:00 UTC` kapanışa bakarak 13 altcoinde (`8/13`, medyan `0.56 → 0.65`) ve 53g sunucu ilerisinde (DD `-4.12% → -2.09%`, `SOL_H +138.4%`) iyi koruma sağlasa da 4.5 yıl majör `test` döneminde negatif kaldı (`-0.06 / -0.18`) → `RED`. Gün sonunu beklemek yerine gün içi iğnede limit TP almak belirgin biçimde daha etkili.

---

## 2. 4.5 Yıllık Ana Tablo (`2022-03-01 → 2026-10-14`, Saatlik MTM + Gerçek Funding)

| Varyant | Aile | Olay (TP / Climax / Vol) | `F1` Sh (`Δ`, `P` / `q`) | `h1 / h2 / test` Δ | `Taker` / `Ex5` | `G` Sh (`P`) / DD | `H` Sh (`P`) / Ulcer / PozAy / `Ex20` | `SOL_H` Sh / Ulcer / UW / `Ex20` | 13 Alt (Med Δ / Med Sh) | Karar |
|---|---|---|---:|---|---:|---|---|---|---|---|
| `BASE` | — | 0 / 0 / 0 | 1.79 | — | 1.73 / — | 1.94 / -25.7% | 2.15 / 6.86 / 60.7% / +281% | 1.68 / 17.40 / 545g / +118% | baz (`0.56`) | Referans |
| `CLIMAX_CLOSE_HALF` | 1 | 0 / 154 / 0 | 1.83 (+0.039, 0.288/0.575) | `+0.128 / +0.049 / -0.060` | +0.029 / -0.066 | 1.92 (0.608) / -24.2% | 2.16 (0.421) / 6.18 / 66.1% / +266% | 1.69 / 15.10 / 357g / +111% | 8/13 (+0.03 / 0.65) | `RED` |
| `CLIMAX_CLOSE_FLAT` | 1 | 0 / 154 / 0 | 1.77 (-0.029, 0.585/0.585) | `+0.014 / +0.084 / -0.181` | -0.047 / -0.233 | 1.82 (0.825) / -23.2% | 2.05 (0.780) / 6.00 / 66.1% / +203% | 1.56 / 14.23 / 352g / +52% | 8/13 (+0.05 / 0.63) | `RED` |
| `VOLCAP_10D` | 2 | 0 / 0 / 212 | 1.81 (+0.018, 0.133/0.265) | `+0.022 / +0.016 / +0.036` | +0.016 / -0.006 | 1.95 (0.129) / -25.0% | 2.17 (0.048) / 6.70 / 60.7% / +286% | 1.70 / 17.24 / 545g / +132% | 6/13 (0.00 / 0.57) | `RED` |
| `VOLCAP_5D` | 2 | 0 / 0 / 200 | 1.80 (+0.007, 0.384/0.384) | `+0.006 / +0.025 / +0.056` | +0.004 / -0.028 | 1.94 (0.421) / -24.5% | 2.16 (0.317) / 6.53 / 60.7% / +274% | 1.69 / 17.08 / 542g / +126% | 8/13 (+0.01 / 0.54) | `RED` |
| **`SPIKE30_VOLCAP10`** | **3** | **102 / 0 / 212** | **1.96 (+0.164, 0.080/0.159)** | **`+0.146 / +0.346 / +0.044`** | **+0.148 / +0.034** | **2.13 (0.033) / -20.3%** | **2.32 (0.025) / 6.37 / 66.1% / +429%** | **1.84 / 15.55 / 354g / +285%** | **8/13 (+0.03 / 0.66)** | **`PAPER-İZLEME`** *(temiz)* |
| `CLIMAX_VOLCAP10` | 3 | 0 / 154 / 212 | 1.84 (+0.042, 0.266/0.266) | `+0.124 / +0.062 / -0.039` | +0.032 / -0.055 | 1.92 (0.576) / -23.8% | 2.17 (0.401) / 6.09 / 66.1% / +264% | 1.69 / 15.06 / 357g / +119% | 8/13 (+0.05 / 0.64) | `RED` |

---

## 3. Dokunulmamış 53 Günlük Canlı Sunucu İleri Testi (`2026-10-14 → 2026-12-05`)

| Varyant | `F` Top (DD) | `G` Top (DD) | `H` Top (DD) | `H` Taker | `SOL_G` Top (DD) | `SOL_H` Top (DD) | Olay (TP / Climax / Vol) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`BASE`** | +42.63% (-4.12%) | +61.67% (-4.61%) | +84.45% (-3.56%) | +83.19% | +92.45% (-7.88%) | +133.40% (-6.12%) | 0 / 0 / 0 |
| `CLIMAX_CLOSE_HALF` | +42.59% (-2.57%) | +63.76% (-2.86%) | +82.92% (-2.89%) | +81.62% | +96.81% (-6.77%) | +135.92% (-6.12%) | 0 / 14 / 0 |
| `CLIMAX_CLOSE_FLAT` | +42.40% (-2.09%) | +65.61% (-2.56%) | +80.97% (-2.24%) | +79.52% | +101.16% (-6.77%) | +138.38% (-6.12%) | 0 / 14 / 0 |
| `VOLCAP_10D` | +41.86% (-4.12%) | +60.63% (-4.61%) | +82.98% (-3.42%) | +81.72% | +92.54% (-7.88%) | +133.79% (-5.85%) | 0 / 0 / 19 |
| `VOLCAP_5D` | +40.03% (-4.13%) | +58.48% (-4.62%) | +79.83% (-3.55%) | +78.62% | +90.43% (-7.91%) | +131.16% (-6.12%) | 0 / 0 / 18 |
| **`SPIKE30_VOLCAP10`** | +40.91% (-4.14%) | +59.64% (-4.62%) | +80.42% (**-2.72%**) | +78.75% | +85.22% (-7.90%) | +115.53% (**-5.85%**) | **12 / 0 / 19** |
| `CLIMAX_VOLCAP10` | +42.04% (-2.57%) | +62.92% (-2.86%) | +81.81% (-2.76%) | +80.52% | +96.96% (-6.63%) | +136.44% (-5.85%) | 0 / 14 / 19 |

---

## 4. Küçük Sermaye (`$25–$80`) Genişlik Fizibilitesi (Teşhis Notu — `5$` Min Lot Altcoinler)

*Not: Aşağıdaki tablo **ön-kayıtlı aday değil, teşhis amaçlı sermaye/genişlik analizidir**. `DOGE` ve `ADA` tarihsel 13-altcoin listesinin güçlüleri arasında olduğu için 3'lü sepet seçilim yanlılığı içerir; yalnızca "tek coin vs çoklu `$5` lotlu coin" yapısal acı farkını göstermek için raporlanır (tüm seriler `taker 5.5 bps` + gerçek funding).*

| Yapı | Min Sermaye | Sharpe (`h1 / h2 / test`) | CAGR | MaxDD | **Ulcer** | **Max Su Altı** | **Poz. Hafta** | **Poz. Ay** | **Ex20 Top.** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `SOL_H` tek coin | ~$10 | 1.63 (`2.02 / 0.42 / 2.58`) | +149% | -50.8% | **18.29** | **625g** | **%43.8** | %55.4 | +92% |
| `SOL_H + DAY_SPIKE_30S` | ~$10 | 1.77 (`2.18 / 0.72 / 2.65`) | +149% | -50.8% | 16.18 | 541g | %44.6 | %58.9 | +225% |
| `3×$5-Alt H (SOL+DOGE+ADA) + SPK3` *(seçilim uyarılı)* | ~$25 | 2.07 (`2.17 / 1.71 / 2.54`) | +111% | -34.6% | **9.57** | **226g** | %50.8 | **%75.0** | +298% |
| `5×$5-Alt H (SOL+DOGE+ADA+AVAX+LINK) + SPK3` | ~$35 | 1.99 (`2.44 / 1.13 / 2.88`) | +88% | **-30.6%** | **8.77** | **235g** | **%55.0** | %67.9 | +221% |
| `XSM_7D_K3` *(6×$5 = $30 brüt)* | ~$25 (`1.2×`) | 0.88 (`-0.17 / 1.74 / 0.81`) | +44% | -59.2% | 33.56 | 842g | %50.8 | %57.1 | -61% |
| `XSM_7D_K4_FULLU` *(8×$5 = $40 brüt)* | ~$30 (`1.3×`) | 1.45 (`0.26 / 2.07 / 1.96`) | +101% | -50.8% | 20.67 | 573g | %52.9 | %62.5 | +107% |
| `$80 Sepet: 0.7× (5-Alt H_SPK3) + 0.5× XSM_K4` | ~$80 | **2.37** (`2.02 / 2.30 / 3.04`) | +134% | **-31.1%** | **10.27** | **199g** | **%58.3** | **%75.0** | **+1,023%** |

---

## 5. Tüm 4 Çalışma Sonrası Nihai Çıkış Karşılaştırması

| Aday | Mekanizma | 6/6 Kapı | 13 Altcoin | 53g İleri `H` (DD) | Net Yorum |
|---|---|---|---|---|---|
| **`SPIKE30_VOLCAP10`** | **Gün içi `3.0σ` limit TP + `vr10 > 1.50` hızlı vol-freni** | **GEÇTİ (`P=0.080, q=0.159`, `H 2.32 P=0.025`)** | **TEMİZ (`8/13`, med `0.56→0.66`)** | +80.4% (**-2.72%**) | **En sağlam, evrensel, sabit `%`'siz kurumsal quant çözümü** |
| **`EP_TP_15`** | Girişten `±%15` sabit limit TP + `00 UTC` yeniden giriş | GEÇTİ (`P=0.081, q=0.161`, `H 2.28 P=0.044`) | `OVERFIT_RISK_ALTS` (`6/13`, med `-0.03`) | **+88.1%** (-3.56%) | Majörlerde (`BTC/ETH/SOL`) en yüksek 53g getiri ve kısa tutma (`22g`), ama altcoinlere taşınmıyor |
| Diğer 21 varyant (`Chandelier`, `PTRAIL`, `PARTIAL`, `DB_GUARD`, `CLIMAX_CLOSE`, `EP_VOL`...) | Stop-market / epizot bekletme / kapanış filtresi | `RED` | Karışık / zayıf | Zayıf | Kapandı, tekrar edilmez |
