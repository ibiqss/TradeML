# Tek borsa (Binance USD-M) altcoin adayları — sonuç (2026-11-22)

Plan: [PLAN_binance_alts.md](PLAN_binance_alts.md) (sonuçlardan önce yazıldı).
Araç: `tools/binance_alts_study.py`, birim testleri: `tests/test_binance_alts_study.py` (2/2 geçti).
Veri: yerel `data/snapshots/xcoins*` (52 Binance USD-M altcoini, delist dahil `FTT, EOS, FTM, BLZ`) + `refresh_20261014` (BTC/ETH/SOL).
Dinamik likidite filtresi (nedensel, son 30g medyan günlük hacim ≥ $10M): günde 23–36 uygun coin (medyan 29).
Maliyet: `REAL_USDT_BNB` taker 5 bps/taraf + gerçek 8s Binance funding + delist cezası 100 bps.
Ham çıktı: `raw/binance_alts.json`, `raw/daily_returns.csv`. Deneme defteri: `XSM_7D_K4`, `XSM_14D_K4`, `XSM_7_21_K4`, `ENF_3BP_H3`, `ENF_5BP_H3`.

---

## 1. Aile 1 — Haftalık Kesitsel Momentum (`XS_MOM`): **3 / 3 PAPER-İZLEME**

Haftada 1 kez (Pazar 00:00 UTC), risk-ayarlı geçmiş getiriyle en güçlü `K=4` altcoin **LONG** (+12.5%/coin), en zayıf `K=4` altcoin **SHORT** (−12.5%/coin), toplam brüt `1.0`, dolar-nötr.

| kural | karar | Sharpe (`all`) | `h1 / h2 / test` | 2× stres | toplam % | MaxDD % | pozitif ay | en uzun su altı | en iyi 20g hariç Sh | `P(≤0)` / `BH q` / `p_rand` | F1 kor. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`XSM_7D_K4`** | **PAPER-İZLEME** | **1.21** | 1.56 / 1.20 / **0.88** | **1.09** | +475.1 | −33.3 | **%71.4** (40/56) | 296 g | +0.26 | `0.0015 / 0.0015 / 0.000` | **0.03** |
| **`XSM_14D_K4`** | **PAPER-İZLEME** | **1.42** | 1.45 / 1.94 / 0.64 | **1.34** | +745.1 | −35.5 | **%67.9** (38/56) | 247 g | **+0.59** | `0.0005 / 0.0008 / 0.000` | **−0.01** |
| **`XSM_7_21_K4`** | **PAPER-İZLEME** | **1.51** | 1.93 / 1.78 / 0.61 | **1.42** | **+881.9** | **−29.3** | **%67.9** (38/56) | **211 g** | **+0.65** | `0.0005 / 0.0008 / 0.000` | **0.05** |
| `XSM_7D_K3_SMALL` (6 coin) | betimleyici | 1.20 | 1.56 / 1.17 / 0.86 | 1.10 | +638.9 | −41.4 | %66.1 | 219 g | +0.26 | `0.002` | 0.04 |
| `XSM_7D_K4_DELAY1D` (Pzt) | betimleyici | 1.16 | 1.27 / 0.96 / **1.42** | 1.04 | +424.2 | −33.9 | %66.1 | 288 g | +0.21 | `0.004 / pR=0.002` | 0.04 |
| `XSM_14D_K4_DELAY1D` (Pzt) | betimleyici | 1.21 | 1.31 / 1.32 / **0.96** | 1.13 | +508.0 | **−25.5** | %58.9 | 207 g | +0.31 | `0.004 / pR=0.000` | 0.02 |

Yıllık Sharpe ve getiri ayrıştırması (yıllık puan):

| kural | `2022 / 2023 / 2024 / 2025 / 2026` | fiyat / funding / maliyet / net | son 3 ay (`last3m`) | F1+K2C4+TREND üçlüye katkı (seçim / test) |
|---|---|---|---|---|
| `XSM_7D_K4` | **2.20 / 1.02 / 1.39 / 0.91 / 0.86** | +47.3 / +1.6 / −4.3 / +44.6 | −%2.7 (`Sh +0.03`) | **2.31→2.67 / 1.86→1.98** |
| `XSM_14D_K4` | **1.81 / 1.17 / 1.64 / 2.30 / 0.25** | +52.0 / +4.3 / −3.1 / +53.1 | −%17.6 (`Sh −1.19`) | 2.31→2.89 / 1.86→1.88 |
| `XSM_7_21_K4` | **2.17 / 1.72 / 1.60 / 1.77 / 0.47** | +57.0 / +2.8 / −3.5 / +56.3 | −%16.6 (`Sh −1.30`) | 2.31→2.89 / 1.86→1.84 |

### Okuma (`XS_MOM`)
- **Üç varyant da ön kayıtlı tüm kapıları açık ara geçti:** 500 rastgele sepetin medyanı Sharpe `−0.19`, üç varyant da `p_rand = 0.000`; blok bootstrap `P ≤ 0.0015`; `BH q ≤ 0.0015`; beş yılın beşinde pozitif.
- **Maliyet ve gecikme dayanıklılığı yüksek:** Haftalık ciro yıllık 62–86× → gerçek taker maliyeti yılda yalnız **%3.1–4.3**; üstelik funding bacağı **+%1.6 ile +%4.3 pozitif** (maliyetin neredeyse tamamını karşılıyor). 2× komisyonda Sharpe `1.51 → 1.42`. Pazar yerine Pazartesi girilince (1 gün gecikme) edge korunuyor, hatta son 11 ay test Sharpe'ı yükseliyor (`0.88 → 1.42`).
- **Düzenlilik profili F1'den çok farklı:** Çarpıklık düşük (`+0.26 .. +0.88`, F1'de `+3.1`), pozitif ay oranı **%68–71.4** (56 ayın 38–40'ı pozitif), en iyi 20 gün çıkarılsa bile `XSM_14D_K4` ve `XSM_7_21_K4` hâlâ `+0.59 / +0.65` Sharpe'ta (kâr birkaç dev günden değil, düzenli haftalık yayılımdan geliyor).
- **CROWD-F1 ile sıfır korelasyon (`−0.01 .. +0.05`):** Tamamen bağımsız ikinci kaynak.

---

## 2. Aile 2 — Tek Borsa Ekstrem Negatif Funding (`EXT_NEG_FUND`): **0 / 2 RED**

| kural | karar | olay (coin) | ort. / medyan (bps) | isabet | fiyat / funding | Sharpe (`h1 / h2 / test`) | 2× stres | MaxDD % | `P(≤0)` / `p_month` |
|---|---|---|---|---|---|---|---|---|---|
| `ENF_3BP_H3` (`≤−3 bp`, BTC hedge) | **RED** | 896 (46) | +74.5 / **−31.1** | %46.8 | +44.9 / +52.6 | +0.07 (`+0.29 / −0.12 / −0.05`) | −0.18 | −59.8 | `0.437 / 0.000` |
| `ENF_5BP_H3` (`≤−5 bp`, BTC hedge) | **RED** | 411 (42) | +79.9 / **−56.0** | %45.7 | +16.5 / +86.6 | +0.25 (`+0.85 / −0.15 / −0.23`) | +0.11 | −55.9 | `0.311 / 0.000` |
| `ENF_3BP_NAKED_DESC` (hedgesiz) | betimleyici | 912 (46) | +86.8 / +27.0 | %52.0 | +39.9 / +56.9 | +0.21 (`+0.35 / +0.35 / −0.16`) | +0.13 | −51.8 | `0.305 / 0.000` |
| `ENF_3BP_ETH_DESC` | betimleyici | 897 (45) | +70.4 / −39.0 | %46.5 | +38.6 / +52.0 | +0.17 (`+0.05 / +0.38 / +0.12`) | −0.06 | −61.1 | `0.369 / 0.000` |
| `ENF_3BP_SOL_DESC` | betimleyici | 898 (46) | +11.5 / −39.7 | %47.3 | +8.2 / +20.2 | −0.16 (`−0.09 / −0.19 / −0.25`) | −0.36 | −61.2 | `0.611 / 0.036` |

### Okuma (`EXT_NEG_FUND`)
- Funding bacağı gerçekten pozitif akıyor (+53 ile +87 bps / 3 gün), ama "düşen bıçak" etkisi nedeniyle medyan getiri **negatif (−31 / −56 bps)**, isabet %46 ve portföy DD'si **−%56 ile −%60**. 2024–2026'da (`half2` ve `test`) iki varyant da negatif Sharpe. Aile temiz biçimde kapandı (**RED**).

---

## 3. Zayıf Yanlar ve Dürüst Uyarılar (`XS_MOM` İçin Mutlaka Bilinmesi Gerekenler)

1. **Son 3 ay momentum çarpışması (`last3m`: 2026-07 → 2026-10):** `XSM_14D_K4` −%17.6, `XSM_7_21_K4` −%16.6 düşmüş (`XSM_7D_K4` −%2.7, `K=3` +%6.0). Altcoin momentum stratejilerinin bilinen ana riski ani kısa-sıkışma rotasyonlarıdır (en kötü gün −%10..−%15, tam `1.0×` brütte MaxDD −%29..−%35; yarı boyutta / `0.5×` brütte DD ~−%15'e iner).
2. **Yerel 52 coin evreninin kısmi seçilim riski:** Yerel `xcoins*` klasörleri tüm 522 Binance perp'i değil, geçmişte indirilmiş 52 coini içeriyor (`xcoinsU` delist edilen `FTT, EOS, FTM, BLZ`'yi içerse de `xcoinsS` 2026'da hayatta kalmış 20 ciddi altcoini içeriyor). Delist/çöken coinlerin eksik olması short-kaybeden tarafını muhtemelen zayıflatmış olsa da, yeni yükselen coinlerin seçilim etkisi ancak **canlı Binance tam hacim top-40/50 evreninde** (veya görülmemiş 50+ Binance altcoininde) test edilerek sıfırlanabilir.
3. **2022–2026 görülmüş dönemdir:** Kesin onay (`KABUL`) yalnız kilitli kuralın **ileriye dönük paper** kaydıyla verilir.

## Sonraki Temiz Adım
1. **Gerçek OOS / Survivorship-Free Doğrulama:** Mevcut 52 coinin **dışındaki** likit Binance USD-M altcoinlerinde (veya canlı Binance top-50 hacim evreniyle) aynı sabit `XSM_7D_K4` / `XSM_7_21_K4` kuralını sınamak,
2. **Haftalık Paper Kaydedici:** Sadece Binance kamu API'siyle (anahtarsız, 50 satır stdlib) her Pazar 00:00 UTC'de `XSM_7D_K4` ve `XSM_7_21_K4` kararlarını append-only kaydedip gerçek ileri veri toplamaya başlamak.
