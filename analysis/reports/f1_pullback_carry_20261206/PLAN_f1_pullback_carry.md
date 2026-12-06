# CROWD-F1 / G / H Ters-Tepki Boyutlama (Pullback Boost) ve Funding Carry — Ön-Kayıtlı Plan

- **Tarih:** 2026-12-06
- **Kapsam:** 4 bölümlük quant röntgeninde (`14.238` coin-gün) tespit edilen kalan iki bulgunun (`Bulgu A`: aleyhimize `<-1σ` ters tepkide ertesi gün `+112..+142 bp` majör / `med +68 bp` 13 altcoin; `Bulgu B`: coin'in kendi 24s funding carry yönü) tek başına ve kazanan `SPIKE30_VOLCAP10` çıkışı ile birleşik testi.
- **Referans tabanlar:** Hem ham `F1 / G / H / SOL_H` (`BASE`, `0.0` parite), hem de `SPIKE30_VOLCAP10` (ek değer ölçümü için).
- **Veri ve dönem:** `2022-03-01 → 2026-10-14` (`half1 / half2 / test / last3m`), `REAL_USDT_BNB` (`1.8 bps/taraf` maker + `5.5 bps/taraf` taker stresi), **13 görülmemiş altcoin** (taker) ve **dokunulmamış 53 günlük canlı sunucu ilerisi (`2026-10-14 → 2026-12-05`)**.
- **Veri görülme durumu:** `posthoc=True`, 6 satır `analysis/reports/trial_ledger.jsonl` defterine yazılır.

---

## 1. Kilitli 6 Varyant (3 Aile — Parametre Arama Yok)

Tüm özellikler `d0 00:00 UTC` anında **tamamen nedenseldir** (`t <= d0`):
- `sigma_60`: `d0` itibarıyla 60 günlük kapanış getiri std (`min_periods=30`, yedek `0.04`).
- `st1 = side * (c(d0) / c(d0-1) - 1) / sigma_60` (önceki 24s bizim yönümüzdeki hareket).
- `st3 = side * (c(d0) / c(d0-3) - 1) / (sigma_60 * sqrt(3))` (önceki 3g bizim yönümüzdeki hareket).
- `carry24 = -side * sum(fund_hourly[(d0-24h, d0]]) * 10000` (bps/24s; `+` ise funding alıyoruz, `-` ise ödüyoruz).

| # | Varyant | Aile | Tam Kural |
|---|---|---|---|
| 1 | `PULLBACK_15X` | `pullback_boost_v1` | Aktif günde `st1 <= -1.0` ise ağırlık **`×1.50`**, değilse `×1.00`. |
| 2 | `PULLBACK_3D_15X` | `pullback_boost_v1` | Aktif günde `st3 <= -1.0` ise ağırlık **`×1.50`**, değilse `×1.00`. |
| 3 | `CARRY_TILT` | `funding_carry_v1` | `carry24 >= +5.0 bp` → **`×1.35`**, `carry24 <= -3.0 bp` → **`×0.65`**, ara → `×1.00`. |
| 4 | `CARRY_DEFEND` | `funding_carry_v1` | `carry24 <= -3.0 bp` → **`×0.50`**, değilse `×1.00`. |
| 5 | `SPK30_VC10_PB15` | `quant_full_stack_v1` | `SPIKE30_VOLCAP10` + `PULLBACK_15X` *(panikte `3σ` limit kar al + `vr10` freni + aleyhe `<-1σ` tepkide `×1.50`)*. |
| 6 | `SPK30_VC10_CARRY` | `quant_full_stack_v1` | `SPIKE30_VOLCAP10` + `CARRY_TILT`. |

---

## 2. Kabul Kapıları (Ön-Kayıtlı, `F1` Üzerinde)

Standart 6/6 kapı (`P <= 0.10`, aile BH `q <= 0.20`, `3/3` dönem `Δ >= 0`, `eq_dd_delta >= -3.0pp`, `taker Δ > 0`, `ex5 > 0`).
- **Ek kural (Aile 3 komboları için):** `SPK30_VC10_PB15` ve `SPK30_VC10_CARRY`'nin canlıya tercih edilmesi için yalnızca `BASE`'i değil, **`SPIKE30_VOLCAP10` üstüne de eşleştirilmiş pozitif `ΔSharpe` (`vs SPIKE30_VOLCAP10`)** ve **13 altcoinde medyan `Δ >= 0`** üretmesi gerekir.
- 13 altcoinde medyan `Δ < 0` olan `PAPER-İZLEME` adayları otomatik **`OVERFIT_RISK_ALTS`** bayrağı alır.
