# XSM (`XSM_ALL7` & `XSM_7D_K4`) Quant Kâr Alma ve Risk Dengeleme — Ön-Kayıtlı Plan

- **Tarih:** 2026-12-06
- **Kapsam:** 669 Binance USD-M coinlik (78 delist dahil, survivorship-bias-free) evrende `XSM` (`STOP50` risk kuralı üstüne) için 4 bölümlük röntgende (`13.444` bacak) tespit edilen **3 kâr alma / risk dengeleme ailesinin** testi.
- **Birincil değerlendirme yüzeyi:** Hafta günü şansını sıfırlamak için **7 hafta gününün tamamının ortalaması (`XSM_ALL7`, `k=4`, `13.444` bacak)** birincil kapı yüzeyidir; **`XSM_7D_K4` (Pazar)** ve **`H_SPIKE30_VOLCAP10 + 0.5× XSM`** portföy yığını ek olarak raporlanır.
- **Referans taban:** `XSM_STOP50` (`±%50` sabit stop, `taker 5 bps/taraf`, `1%` delist cezası, gerçek günlük funding).
- **Muhafazakâr dolum kuralı:**
  - Aynı gün barında hem `STOP50` hem `LIMIT TP` görülürse **her zaman `STOP50` önce dolmuş kabul edilir (en kötümser varsayım)**.
  - Limit TP yalnız tam `tp_px` fiyatından dolar (gap bonusu yok), `1.8 bps` maker maliyeti uygulanır; ayrıca `5 bps` taker ve `2×` maliyet stresi zorunlu kontrol edilir.
- **Veri ve dönem:** `2022-03-01 → 2026-10-14` (`half1: 2022-03..2023-12`, `half2: 2024-01..2025-10`, `test: 2025-11..2026-10`, `last3m`). `posthoc=True` olarak 8 satır `analysis/reports/trial_ledger.jsonl` defterine yazılır. Ek olarak sunucudaki canlı `xsm_paper` ileri kayıtları üzerinde dokunulmamış forward kontrolü yapılır.

---

## 1. Kilitli 8 Varyant (3 Aile — Parametre Arama Yok)

Tüm eşikler yalnız giriş anında (`d0`) veya önceki gün kapanışında (`t-1`) bilinen **`sigma_30`** (30 günlük getiri std, `min 20`, yedek `0.05`) ile **tamamen nedensel** hesaplanır:

| # | Varyant | Aile | Tam Kural (`STOP50` korunur) |
|---|---|---|---|
| 1 | `BOTH_SPIKE_30S` | `xsm_spike_tp_v1` | LONG ve SHORT bacakta her gün `prev_close × (1 + side × clip(3.0×σ_30, %10, %45))` `LIMIT reduceOnly` → **`%100` kar al** (haftanın kalanında düz). |
| 2 | `BOTH_SPIKE_25S_HALF` | `xsm_spike_tp_v1` | LONG ve SHORT bacakta `prev_close × (1 + side × clip(2.5×σ_30, %8, %40))` → **`%50` kısmi kar al**, kalan `%50` hafta sonuna kadar taşınır (bacak başına 1 kez). |
| 3 | `SHORT_SPIKE_25S` | `xsm_spike_tp_v1` | Yalnız **SHORT** bacaklarda `prev_close × (1 - clip(2.5×σ_30, %8, %40))` → `%100` kar al; LONG bacaklar dokunulmaz. |
| 4 | `LONG_TP_25` | `xsm_asym_tp_v1` | Yalnız **LONG** bacaklarda girişten `+%25` `LIMIT reduceOnly` → `%100` kar al; SHORT bacaklar dokunulmaz. |
| 5 | `LONG_TP_35` | `xsm_asym_tp_v1` | Yalnız **LONG** bacaklarda girişten `+%35` `LIMIT reduceOnly` → `%100` kar al; SHORT bacaklar dokunulmaz. |
| 6 | `LONG_TP_25_HALF` | `xsm_asym_tp_v1` | Yalnız **LONG** bacaklarda girişten `+%25` → **`%50` kısmi kar al**, kalan `%50` hafta sonuna kadar taşınır; SHORT dokunulmaz. |
| 7 | `INV_VOL_LEGS` | `xsm_invvol_combo_v1` | Bacak içi ters-vol ağırlığı: her LONG bacak `∝ 1/σ_30` (toplam `+0.50`, sınır `[0.04, 0.25]`), her SHORT bacak `∝ 1/σ_30` (toplam `-0.50`, sınır `[-0.25, -0.04]`). |
| 8 | `INV_VOL_SPIKE30` | `xsm_invvol_combo_v1` | `INV_VOL_LEGS` + `BOTH_SPIKE_30S` birleşimi. |

---

## 2. Kabul Kapıları (Ön-Kayıtlı, `XSM_ALL7` Üzerinde)

`PAPER-İZLEME` için **6/6 kapı** zorunlu (`XSM_ALL7` vs `XSM_ALL7 BASE`):
1. Eşleştirilmiş blok-bootstrap `ΔSharpe > 0` ve `P(Δ <= 0) <= 0.10`.
2. Aile içi BH `q <= 0.20`.
3. `half1`, `half2`, `test` **3/3 dönem `ΔSharpe >= 0.0`**.
4. Eş-oynaklık DD farkı `>= -3.0pp`.
5. `Taker 5 bps` (TP'nin de taker dolduğu stres) `ΔSharpe > 0.0`.
6. En iyi 5 fark günü hariç (`ex5`) `ΔSharpe > 0.0`.
