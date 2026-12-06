# CROWD-F1 / G / H Quant Kâr Realizasyonu (Zıt-Alfa Kapanış Tükenişi + Üst-Tavanlı Hızlı Vol-Freni) — Ön-Kayıtlı Plan

- **Tarih:** 2026-12-06
- **Kapsam:** `CROWD-F1` (`|z24| >= 0.75`), `G` (`F1 × DVT`), `H` (`F1 × DVT × Fee`) ve tek coin `SOL_H` üzerinde; sabit `% TP` ve stop-market takip kullanmadan, 4 bölümlük röntgende (`14.238` coin-gün) hem majörlerde hem 13 görülmemiş altcoinde tespit edilen **iki kurumsal quant mekanizmasının** testi.
- **Referans taban:** Çıkışsız/frensiz `F1 / G / H / SOL_H` (`tools/f1_climax_exits.py` ile `0.0` saatlik MTM + gerçek `fund_hourly` paritesi).
- **Veri ve dönem:** `2022-03-01 → 2026-10-14` (`half1: 2022-03..2023-12`, `half2: 2024-01..2025-10`, `test: 2025-11..2026-10`, `last3m`), maliyet profili `REAL_USDT_BNB` (`1.8 bps/taraf` maker + `5.5 bps/taraf` taker stresi). Ayrıca **13 görülmemiş altcoin** (taker) ve **dokunulmamış 53 günlük canlı sunucu ilerisi (`2026-10-14 → 2026-12-05`)** zorunlu doğrulama olarak raporlanır.
- **Not (veri görülme durumu):** Tarihsel 4.5 yıl veri seti daha önce röntgende incelendiği için tüm denemeler `posthoc=True` olarak `analysis/reports/trial_ledger.jsonl` defterine yazılır. Gerçek dış-örneklem testi 13 görülmemiş altcoin transferi + dokunulmamış 53 günlük canlı sunucu ilerisi + sonraki canlı paper gözlemidir.

---

## 1. Kilitli 6 Varyant (3 Aile — Parametre Arama Yok)

Tüm özellikler `d0 00:00 UTC` anında **tamamen nedenseldir** (yalnız `t <= d0` kapanış/OHLC kullanılır; gelecek mum sızıntısı sıfırdır):
- `sigma_60`: `d0` itibarıyla bilinen 60 günlük kapanış getiri standart sapması (`min_periods=30`, yedek `0.04`).
- `sigma_10`: `d0` itibarıyla bilinen 10 günlük kapanış getiri standart sapması (`min_periods=7`).
- `sigma_5`: `d0` itibarıyla bilinen 5 günlük kapanış getiri standart sapması (`min_periods=4`).
- `vr10 = sigma_10 / sigma_60`, `vr5 = sigma_5 / sigma_60` (NaN ise `1.0`).
- **Önceki 24 saatlik zirve-kapanış tükenişi (`climax_close`):** Önceki 24 saatte (`(d0-24h, d0]`) hedef `side` yönünde gün içi uç hareket `fav_ext >= 2.0 * sigma_60` **VE** kapanışta geri çekilme `snap < 0.5 * sigma_60` (yani mum panik ucuna yapışık kapanmış, tepkisini henüz vermemiş) **VEYA** `1g kapanış hareketi >= 2.5 * sigma_60`.

| # | Varyant | Aile | Tam Kural (`d0 00:00 UTC` + gün içi) |
|---|---|---|---|
| 1 | `CLIMAX_CLOSE_HALF` | `climax_close_counter_v1` | Yalnız `00:00 UTC`: `climax_close` doğruysa ertesi 24 saat hedef ağırlığı **`0.5×`** yap; değilse `1.0×`. |
| 2 | `CLIMAX_CLOSE_FLAT` | `climax_close_counter_v1` | Yalnız `00:00 UTC`: `climax_close` doğruysa ertesi 24 saat hedef ağırlığı **`0.0×`** yap (24s nakitte kal); ertesi gün sinyal sürüyorsa dön. |
| 3 | `VOLCAP_10D` | `fast_vol_cap_v1` | Yalnız `00:00 UTC`: hedef ağırlığı `clip(1.50 / vr10, 0.35, 1.00)` ile çarp (sakin/kırılım `vr10 <= 1.50` iken `1.0×`, panikte risk tavanı). |
| 4 | `VOLCAP_5D` | `fast_vol_cap_v1` | Yalnız `00:00 UTC`: hedef ağırlığı `clip(1.60 / vr5, 0.35, 1.00)` ile çarp. |
| 5 | `SPIKE30_VOLCAP10` | `quant_harvest_combo_v1` | Gün içi `DAY_SPIKE_30S` (`3.0σ`, `%6..%35` limit TP + `00 UTC` yeniden giriş) **+ `VOLCAP_10D`** (`clip(1.50 / vr10, 0.35, 1.00)`). |
| 6 | `CLIMAX_VOLCAP10` | `quant_harvest_combo_v1` | Yalnız `00:00 UTC`: `CLIMAX_CLOSE_HALF` **+ `VOLCAP_10D`** (gün içi emir gerektirmez, iki çarpan çarpılır). |

---

## 2. Kabul Kapıları (Ön-Kayıtlı, `F1` Üzerinde)

Bir varyantın **`PAPER-İZLEME`** alması için **6/6 kapıyı** geçmesi gerekir; aksi halde **`RED`**:
1. **Eşleştirilmiş blok-bootstrap kazanç:** `ΔSharpe > 0` ve `P(Δ <= 0) <= 0.10`.
2. **Aile içi çoklu test (BH):** `q <= 0.20`.
3. **Dönem tutarlılığı:** `half1`, `half2` ve `test` dönemlerinin **3/3'ünde** `ΔSharpe >= 0.0`.
4. **Eş-oynaklık düşüşü:** `equal_vol_dd_pct - base_dd >= -3.0pp`.
5. **Taker stresi (`5.5 bps/taraf`):** `ΔSharpe_taker > 0.0`.
6. **Tek-olay dayanıklılığı:** En iyi 5 fark günü çıkarıldığında (`ex5`) `ΔSharpe > 0.0`.

- **Altcoin genelleme bayrağı:** `PAPER-İZLEME` alan bir varyant 13 görülmemiş altcoinde `medyan ΔSharpe < 0` üretirse otomatik **`OVERFIT_RISK_ALTS`** bayrağı alır.
- **Ek zorunlu raporlama (Acı / Kâr Kalitesi Skoru):** Her varyant için `Ulcer Index`, `Su Altı Gün %`, `Max Su Altı (gün)`, `Pozitif Hafta %`, `Pozitif Ay %`, `En Kötü Ay %`, `Ex20 Toplam %` ve `G / H / SOL_H` sonuçları ile 53 günlük sunucu ileri testi raporlanır.
