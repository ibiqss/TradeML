# XSM (`XSM_ALL7` & `XSM_7D_K4`) Quant Kâr Alma ve Risk Dengeleme — Sonuçlar

- **Tarih:** 2026-12-06
- **Ön-kayıtlı plan:** [`PLAN_xsm_quant_harvest.md`](PLAN_xsm_quant_harvest.md) (commit `d4e4ac2c`)
- **Uygulama:** [`tools/xsm_quant_harvest.py`](../../../tools/xsm_quant_harvest.py) · **Testler:** [`tests/test_xsm_quant_harvest.py`](../../../tests/test_xsm_quant_harvest.py) (`3 passed` — `0.0` parite + muhafazakâr stop-öncelikli bağ kırma + kısmi TP / ters-vol)
- **Ham çıktılar:** [`raw/xsm_quant_harvest.json`](raw/xsm_quant_harvest.json) · [`raw/xsm_quant_harvest_daily.csv`](raw/xsm_quant_harvest_daily.csv)
- **Kayıt defteri:** `analysis/reports/trial_ledger.jsonl` (8 satır eklendi, `posthoc=True`, 3 aile)
- **Motor paritesi (`rule=None` vs `xsm_stops_minute.leg(..., fixed_stop=0.50)`):** `max |diff| = 0.0`

---

## 1. Özet Hüküm

**`5 / 8 PAPER-İZLEME` — VE TARTIŞMASIZ EZİCİ LİDER: `BOTH_SPIKE_30S`!**

`CROWD-F1/H` üzerinde 6/6 + 8/13 altcoin temiz geçen **aynı evrensel quant mekanizması (`3.0 × σ` bekleyen `LIMIT reduceOnly` panik-iğnesi kâr alımı)**, 669 coinlik (78 delist dahil) `XSM` evreninde **`13.444` bacağın tamamında** dramatik bir sıçrama yarattı:

- **`XSM_ALL7` (7 hafta gününün tamamı — hafta günü şansı sıfır):**
  - Sharpe: **`1.08 → 1.84`** (**`Δ = +0.759`**, **`P = 0.0005`**, aile BH **`q = 0.0015`**!)
  - Toplam getiri: **`+422% → +1,185%`** (**2.8×**)
  - MaxDD: **`-53.1% → -33.3%`** (**+19.8 puan daha az düşüş**, eş-oynaklık DD **`+13.6pp`**!)
  - **Ulcer (acı): `25.58 → 14.72`** · **En kötü gün: `-13.5% → -6.0%`** · **Pozitif ay: `%50.0 → %69.6`** · **Pozitif hafta: `%50.0 → %56.2`**
  - **4/4 dönem dev artış:** `half1 (2022–23) +0.680` (`-0.64 → +0.04`!), `half2 (2024–25) +0.500`, `test (2025–26) +1.351`, `last3m +2.833`!
  - **Taker 5 bps stresi:** `+0.750` · **En iyi 5 gün hariç (`ex5`):** `+0.565` · **Gerçekleşen kar al:** **`2.826` dolum** (`+20%` görüp zararda biten bacak oranı `%15.8 → %9.3`).
- **`XSM_7D_K4` (Pazar):** Sharpe **`1.54 → 1.72`** (`+0.180`), MaxDD **`-50.2% → -44.7%`**, Ulcer **`19.82 → 15.27`**, Pozitif ay **`%58.9 → %67.9`**.
- **Dokunulmamış canlı sunucu `xsm_paper` ilerisi (`BULLAUSDT` -87% çöküş günü dahil!):**
  - **`SUN`:** **`+13.21% → +30.84%`** (**2.3×**), **`DD -8.62% → -1.51%`**, **`0` stop** (`BULLAUSDT` çöküşünden önce `3σ` zirvede kârı cebe indirdi!), `6` TP dolumu.
  - **`ALL7` (12 gün):** **`+24.00% → +25.91%`**, **`DD -3.09% → -2.41%`**, `40` TP dolumu.
- **İki Quant Motorun Birleşimi (`H_SPIKE30_VOLCAP10 + 0.5× XSM_BOTH_SPIKE_30S`):**
  - **Sharpe `2.89`** (hem `SUN` hem `ALL7`!), **MaxDD `-17.8%`**, **Ulcer `5.75`**, **Pozitif Hafta `%66.1`**, **Pozitif Ay `%82.1`**!
- **Neden `INV_VOL_LEGS` (`RED`, `1.08 → 0.71`) çöktü?** `1/σ_30` ağırlıklandırması momentum hareketini yapan oynak altcoinleri küçültüp uyuşuk coinleri büyüttü; oysa eşit ağırlık + `3.0σ` limit TP oynak coinlerin sıçramasını yakalayıp zirvede kârı kilitledi.

---

## 2. 4.5 Yıllık Ana Tablo (`2022-03-01 → 2026-10-14`, 669 Coin, `13.444` Bacak)

### Referanslar (`STOP50`, Çıkış/TP Yok)

| Referans | Sharpe | Toplam % | MaxDD | Ulcer | Max Su Altı | Poz. Hafta | Poz. Ay | `h1 / h2 / test / l3m` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`ALL7` (`k=4`, 7 gün ort.)** | 1.08 | +422% | -53.1% | 25.58 | 1021g | 50.0% | 50.0% | `-0.64 / 2.46 / 1.05 / 1.90` |
| **`SUN` (`XSM_7D_K4`)** | 1.54 | +2,754% | -50.2% | 19.82 | 640g | 55.0% | 58.9% | `0.27 / 2.12 / 2.25 / 1.33` |
| `H_SPK30_VC10 + 0.5× ALL7` | 2.51 | +8,956% | -23.9% | 8.04 | 177g | 60.3% | 75.0% | `2.27 / 2.65 / 2.77 / 3.61` |
| `H_SPK30_VC10 + 0.5× SUN` | 2.69 | +22,724% | -24.5% | 7.99 | 153g | 60.3% | 78.6% | `2.42 / 2.56 / 3.35 / 3.45` |

### 8 Ön-Kayıtlı Varyant (`ALL7` Ana Kapılar + `SUN` + `H_SPK + 0.5× XSM`)

| Varyant | Aile | TP / Stop | `ALL7` Sh (`Δ`, `P` / `q`) | `h1 / h2 / test` Δ | `ALL7` Top / DD / Ulcer / PozAy / EnKötüGün | `Taker` / `Ex5` / `eqDDΔ` | `SUN` Sh (`Δ`) / DD / PozAy | `H_SPK + 0.5×SUN` Sh / DD / Ulcer / PozHf / PozAy | Karar |
|---|---|---:|---:|---|---|---:|---|---|---|
| **`BOTH_SPIKE_30S`** | **1** | **2826 / 397** | **1.84 (+0.759, 0.0005/0.0015)** | **`+0.68 / +0.50 / +1.35`** | **+1,185% / -33.3% / 14.7 / 69.6% / -6.0%** | **+0.75 / +0.57 / +13.6** | **1.72 (+0.18) / -44.7% / 67.9%** | **2.89 / -17.8% / 5.75 / 66.1% / 82.1%** | **`PAPER-İZLEME`** |
| `BOTH_SPIKE_25S_HALF` | 1 | 3981 / 453 | 1.39 (+0.305, 0.004/0.006) | `+0.27 / +0.09 / +0.69` | +562% / -40.8% / 19.1 / 55.4% / -6.7% | +0.30 / +0.22 / +5.6 | 1.70 (+0.16) / -49.1% / 60.7% | 2.83 / -21.8% / 6.72 / 64.5% / 78.6% | `PAPER-İZLEME` |
| `SHORT_SPIKE_25S` | 1 | 1453 / 437 | 1.31 (+0.224, 0.080/0.080) | `+0.35 / +0.37 / -0.05` | +712% / -49.7% / 23.0 / 57.1% / -8.4% | +0.22 / +0.02 / +3.9 | 1.60 (+0.06) / -52.6% / 58.9% | 2.80 / -24.8% / 7.60 / 61.2% / 80.4% | `RED` (`test<0`) |
| `LONG_TP_25` | 2 | 1780 / 386 | 1.47 (+0.385, 0.053/0.053) | `+0.42 / +0.12 / +0.89` | +561% / -32.6% / 15.9 / 58.9% / -10.6% | +0.38 / +0.22 / +11.9 | 1.63 (+0.09) / -44.8% / 64.3% | 2.75 / -25.4% / 7.19 / 62.0% / 75.0% | `PAPER-İZLEME` |
| `LONG_TP_35` | 2 | 1167 / 403 | 1.43 (+0.343, 0.036/0.053) | `+0.43 / +0.06 / +0.82` | +573% / -36.7% / 16.4 / 62.5% / -10.7% | +0.34 / +0.21 / +9.0 | 1.70 (+0.16) / -44.9% / 66.1% | 2.80 / -24.0% / 7.00 / 64.5% / 76.8% | `PAPER-İZLEME` |
| `LONG_TP_25_HALF` | 2 | 1780 / 453 | 1.31 (+0.222, 0.019/0.053) | `+0.17 / +0.16 / +0.47` | +504% / -43.6% / 20.3 / 55.4% / -10.1% | +0.22 / +0.15 / +3.4 | 1.67 (+0.13) / -47.4% / 64.3% | 2.77 / -22.9% / 7.26 / 62.4% / 76.8% | `PAPER-İZLEME` |
| `INV_VOL_LEGS` | 3 | 0 / 453 | 0.71 (-0.372, 0.986/0.986) | `-0.11 / -0.06 / -1.32` | +139% / -48.6% / 24.5 / 53.6% / -8.3% | -0.37 / -0.46 / -1.1 | 1.29 (-0.25) / -49.9% / 60.7% | 2.54 / -24.2% / 8.13 / 60.3% / 75.0% | `RED` |
| `INV_VOL_SPIKE30` | 3 | 2826 / 397 | 1.43 (+0.341, 0.133/0.265) | `+0.67 / +0.33 / -0.07` | +460% / -29.7% / 12.5 / 66.1% / -7.1% | +0.33 / +0.13 / +14.0 | 1.42 (-0.12) / -46.3% / 67.9% | 2.73 / -19.6% / 6.51 / 63.6% / 82.1% | `RED` |

---

## 3. Dokunulmamış Canlı Sunucu `xsm_paper` İleri Kontrolü (`14` K4 Kararı, `BULLAUSDT` Dahil)

| Varyant | `SUN` (`K4_W6`) Top (DD) | `SUN` TP / Stop | `ALL7` (`K4_W0..W6`, 12g) Top (DD) | `ALL7` TP |
|---|---:|---:|---:|---:|
| `BASE` (`STOP50`) | +13.21% (-8.62%) | 0 / 1 | +24.00% (-3.09%) | 0 |
| **`BOTH_SPIKE_30S`** | **+30.84% (-1.51%)** | **6 / 0** | **+25.91% (-2.41%)** | **40** |
| `BOTH_SPIKE_25S_HALF` | +20.05% (-4.27%) | 6 / 1 | +24.91% (-1.85%) | 45 |
| `LONG_TP_35` | +18.57% (-4.49%) | 2 / 0 | +25.43% (-2.51%) | 22 |
| `LONG_TP_25` | +18.25% (-4.54%) | 2 / 0 | +22.08% (-2.16%) | 24 |
| `INV_VOL_SPIKE30` | +18.14% (-2.78%) | 6 / 0 | +18.39% (-0.97%) | 40 |

---

## 4. Yürütme Notları ve Sıradaki Adım

1. **Tek gerçekçilik notu:** Günlük bar simülasyonunda muhafazakâr `STOP50`-öncelikli bağ kırma uygulandı ve limit TP tam `tp_px` fiyatından dolduruldu; canlı borsada nadir tam-iğne dokunuşlarında (`high == tp_px`) kuyruk sırası dolmama ihtimali için canlı paper izlemede 1-tick geçiş kuralı (`through`) ayrıca izlenecektir.
2. **Önerilen adım:** Sunucudaki [`tools/xsm_paper.py`](../../../tools/xsm_paper.py) içine **`XSM_SPK30`** (`BOTH_SPIKE_30S` — her bacağa her `00:00 UTC`'de güncellenen `prev_close × (1 ± clip(3.0×σ_30, %10, %45))` `LIMIT reduceOnly` kar al defteri) gölge paper bacağı olarak eklenip canlı piyasada `XSM_7D_K4` ve `XSM_ENS` ile yan yana izlenmelidir.
