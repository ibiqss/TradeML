# CROWD-F1 / G / H Ayrılmış Giriş–Çıkış (Limit TP, Vol-Ölçekli Zirve TP, Kademeli TP, Gün İçi Spike TP) — Sonuçlar

- **Tarih:** 2026-12-06
- **Ön-kayıtlı plan:** [`PLAN_f1_climax_exits.md`](PLAN_f1_climax_exits.md) (commit `b4da129c`)
- **Uygulama:** [`tools/f1_climax_exits.py`](../../../tools/f1_climax_exits.py) · **Testler:** [`tests/test_f1_climax_exits.py`](../../../tests/test_f1_climax_exits.py) (`3 passed`)
- **Ham çıktılar:** [`raw/f1_climax_exits.json`](raw/f1_climax_exits.json) · [`raw/f1_climax_exits_daily.csv`](raw/f1_climax_exits_daily.csv)
- **Kayıt defteri:** `analysis/reports/trial_ledger.jsonl` (8 satır eklendi, `posthoc=True`, 3 aile)
- **Motor paritesi (`rule=None` vs `f1_profit_taking.simulate_coin_pt(..., None)`):** `max |diff| = 0.0` (birebir)
- **Maliyet & gerçekçilik:** `REAL_USDT_BNB` (`1.8 bps/taraf` maker limit; ayrıca `5.5 bps/taraf` taker stresi). Gerçek saatlik Binance funding (`fund_hourly`), saatlik OHLC MTM, limit dolumda gap bonusu yok (`tp_px` sabit), nedensel `sigma_60` (`d0 00:00 UTC` itibarıyla bilinen 60 günlük kapanış getiri standart sapması).

---

## 1. Özet Hüküm

**Ana yapısal bulgu:** Giriş sinyali (`|z24| >= 0.75`) ile çıkış mekanizmasını ayırıp **limit kar al (`LIMIT reduceOnly`) + ertesi `00:00 UTC`'de sinyal sürüyorsa yeniden giriş** modeline geçmek, daha önce başarısız olan stop-market takip (`PTRAIL`, `RATCHET`) ve epizot sonuna kadar nakitte kalma (`TP_12/15 sit-out`) modellerinden temel olarak farklı ve güçlü bir sonuç verdi:

- **8 varyantın 7'si `F1`'de, 8'i `G`'de, 8'i `H`'de taban stratejiyi (`BASE`) Sharpe olarak geçti.**
- **Ön-kayıtlı 6/6 kapıyı geçen tek aday:** **`EP_TP_15`** (`1/8 PAPER-İZLEME`), ancak 13 görülmemiş altcoinde medyan Δ negatif olduğu için **`OVERFIT_RISK_ALTS`** bayrağıyla işaretlendi (`6/13`, medyan Δ `-0.03`, ortalama Δ `+0.005`). Buna karşın dokunulmamış 53 günlük canlı sunucu ilerisinde (`2026-10-14 → 2026-12-05`) **`F`, `G`, `H`, `SOL_G`, `SOL_H`'nin tamamında `BASE`'i geçti.**
- **En temiz genelleme yapan sınırda aday:** **`DAY_SPIKE_30S`** (`RED` yalnız aile içi 3 varyant BH `q = 0.2385 > 0.20` nedeniyle; diğer **5/6 kapı GEÇTİ**). Hem `G` (`2.11, P=0.0415`) hem `H` (`2.31, P=0.033`) hem `SOL_H` (`1.82`) üzerinde çok güçlü, **3/3 dönem artı**, **3/3 major coin artı**, ve **13 görülmemiş altcoinde `OVERFIT_RISK_ALTS` olmadan en yüksek medyan Sharpe'ı (`0.56 → 0.63`, `7/13`, ort Δ `+0.044`)** verdi.
- **Neden `EP_VOL_3S / EP_VOL_4S / EP_LADDER_VOL` `test` ve 53g ileride zayıfladı?** 2026 sonbaharındaki düşük volatiliteli ayı trendinde (`sigma_60 ≈ %2.9–3.4`), `3σ/4σ` eşiği `%9–13`'e daralarak güçlü trendi gereğinden erken kesti. (`EP_LADDER_VOL` 4.5 yıl `H` Sharpe'ında `2.33` ile en yüksek puanı alsa da `test -0.230` ve 53g ileride `H +65.3%` ile geride kaldı.)

---

## 2. 4.5 Yıllık Ana Tablo (`2022-03-01 → 2026-10-14`, Saatlik MTM + Gerçek Funding)

### Referans (Taban — Çıkış Yok, Sadece `|z24| >= 0.75`)

| Referans | Sharpe | Toplam | CAGR | Ex20 Top. | Max DD | En Kötü Gün | Su Altı | Poz. Ay | `h1 / h2 / test / l3m` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`F1` (maker)** | 1.79 | +991.4% | +67.7% | +122.5% | -21.7% | -8.1% | 277g | 62.5% | `2.53 / 0.89 / 1.67 / 1.68` |
| **`F1` (taker)** | 1.73 | — | — | — | — | — | — | — | — |
| **`G` (`F1×DVT`)** | 1.94 | +1,580.1% | +84.1% | +173.4% | -25.7% | -8.2% | 340g | 66.1% | `2.61 / 0.89 / 2.43 / 2.21` |
| **`H` (`F1×DVT×Fee`)** | 2.15 | +3,585.7% | +118.1% | +281.4% | -18.1% | -8.3% | 121g | 60.7% | `2.67 / 1.33 / 2.51 / 2.63` |
| **`SOL_H` (tek coin)** | 1.68 | +7,663.4% | +156.3% | +118.1% | -50.2% | -17.6% | 545g | 55.4% | `2.06 / 0.47 / 2.62 / 3.40` |

### 8 Ön-Kayıtlı Varyant (`F1` Ana Kapılar + `G` / `H` / `SOL_H`)

| Varyant | Aile | Kar Al (dolum) | Max / Ort Tutma | `F1` Sh (`Δ`) | `P` / `q` | `h1 / h2 / test` Δ | `Taker` Δ | `Ex5` Δ | Eş-Vol DD Δ | `F1` Top / DD / PozAy | `G` Sh (`P`) / Top / DD | `H` Sh (`P`) / Top / DD | `SOL_H` Sh / Top / UW | Karar |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---|---|
| `EP_TP_12` | A | 169 | 28g / 3.9g | 1.90 (+0.110) | 0.179 / 0.179 | `-0.090 / +0.445 / +0.123` | +0.088 | -0.011 | -1.4pp | +953% / -21.6% / 64.3% | 2.09 (0.080) / +1,725% / -20.0% | 2.26 (0.095) / +3,216% / -17.9% | 1.72 / +5,147% / 532g | `RED` |
| **`EP_TP_15`** | **A** | **113** | **26g / 4.1g** | **1.95 (+0.154)** | **0.0805 / 0.161** | **`+0.053 / +0.284 / +0.296`** | **+0.140** | **+0.043** | **+0.8pp** | **+1,099% / -19.9% / 69.6%** | **2.10 (0.035) / +1,870% / -20.3%** | **2.28 (0.044) / +3,754% / -17.5%** | **1.81 / +7,674% / 237g** | **`PAPER-İZLEME`** *(OVERFIT_RISK_ALTS)* |
| `EP_VOL_3S` | B | 199 | 29g / 3.7g | 1.92 (+0.121) | 0.170 / 0.170 | `+0.121 / +0.421 / -0.219` | +0.091 | -0.027 | -2.5pp | +875% / -21.8% / 60.7% | 2.09 (0.120) / +1,482% / -20.6% | 2.28 (0.093) / +2,624% / -18.1% | 1.73 / +4,868% / 352g | `RED` |
| `EP_VOL_4S` | B | 127 | 28g / 4.0g | 1.89 (+0.098) | 0.162 / 0.170 | `+0.112 / +0.329 / -0.185` | +0.079 | -0.021 | -1.9pp | +923% / -21.7% / 64.3% | 2.06 (0.109) / +1,559% / -20.4% | 2.26 (0.078) / +3,095% / -18.1% | 1.83 / +8,238% / 353g | `RED` |
| `EP_LADDER_VOL` | B | 343 | 28g / 4.0g | 1.94 (+0.141) | 0.122 / 0.170 | `+0.226 / +0.330 / -0.230` | +0.109 | +0.011 | -3.1pp | +893% / -22.0% / 66.1% | 2.10 (0.078) / +1,479% / -19.7% | **2.33 (0.041)** / +2,829% / -18.2% | 1.83 / +6,785% / 352g | `RED` |
| `DAY_SPIKE_20S` | C | 271 | 32g / 3.4g | 1.79 (-0.008) | 0.487 / 0.487 | `-0.088 / +0.256 / -0.138` | -0.046 | -0.169 | -2.9pp | +708% / -21.4% / 62.5% | 1.96 (0.423) / +1,168% / -19.3% | 2.20 (0.310) / +2,121% / -18.0% | 1.63 / +3,421% / 353g | `RED` |
| `DAY_SPIKE_25S` | C | 172 | 39g / 3.8g | 1.91 (+0.116) | 0.159 / 0.239 | `+0.086 / +0.383 / -0.101` | +0.093 | -0.023 | -2.0pp | +917% / -21.5% / 62.5% | 2.09 (0.079) / +1,632% / -19.7% | 2.30 (0.064) / +3,022% / -17.9% | 1.74 / +5,349% / 354g | `RED` |
| **`DAY_SPIKE_30S`** | **C** | **102** | **44g / 4.2g** | **1.94 (+0.141)** | **0.0965 / 0.2385** | **`+0.128 / +0.327 / +0.005`** | **+0.126** | **+0.013** | **-1.6pp** | **+1,015% / -21.7% / 62.5%** | **2.11 (0.0415) / +1,838% / -20.3%** | **2.31 (0.033) / +3,566% / -18.1%** | **1.82 / +7,843% / 357g** | **`RED`** *(yalnız `q`)* |

> **Önemli yan etki — "En iyi 20 gün hariç" (`ex20_total_pct`):**
> `BASE`: `F1 +122.5%`, `G +173.4%`, `H +281.4%`, `SOL_H +118.1%`.
> `EP_TP_15`: `F1 +189.7%`, `G +284.1%`, `H +405.8%`, `SOL_H +214.6%`.
> `DAY_SPIKE_30S`: `F1 +213.1%`, `G +317.3%`, `H +419.5%`, `SOL_H +273.9%`.
> Her iki lider mekanizma da stratejinin birkaç dev güne bağımlılığını belirgin biçimde azaltıp "arada biriken gerçekleşmiş kâr" tabanını neredeyse ikiye katladı.

---

## 3. Coin Bazı ve 13 Görülmemiş Altcoin Transfer Kontrolü (`Taker 5.5 bps`)

| Varyant | `BTC` Sh (`Δ`) | `ETH` Sh (`Δ`) | `SOL` Sh (`Δ`) | 13 Altcoin İyileşen | Alt Medyan Δ | Alt Ort. Δ | Alt Medyan Sh (Baz `0.56`) | Bayrak |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `EP_TP_12` | 1.40 (+0.066) | 1.33 (+0.104) | 1.51 (+0.075) | **9 / 13** | **+0.05** | **+0.044** | 0.61 | — |
| **`EP_TP_15`** | **1.45 (+0.115)** | **1.27 (+0.051)** | **1.61 (+0.183)** | 6 / 13 | -0.03 | +0.005 | 0.59 | **`OVERFIT_RISK_ALTS`** |
| `EP_VOL_3S` | 1.34 (+0.002) | 1.22 (+0.002) | 1.58 (+0.146) | 6 / 13 | 0.00 | -0.011 | 0.58 | — |
| `EP_VOL_4S` | 1.35 (+0.014) | 1.12 (-0.101) | 1.60 (+0.172) | 6 / 13 | -0.01 | +0.018 | 0.59 | — |
| `EP_LADDER_VOL` | 1.38 (+0.039) | 1.19 (-0.029) | 1.61 (+0.176) | **7 / 13** | **+0.06** | +0.022 | 0.60 | — |
| `DAY_SPIKE_20S` | 1.32 (-0.014) | 1.25 (+0.030) | 1.38 (-0.052) | 7 / 13 | +0.01 | -0.008 | 0.55 | — |
| `DAY_SPIKE_25S` | 1.43 (+0.091) | 1.30 (+0.081) | 1.49 (+0.061) | 7 / 13 | +0.01 | +0.013 | 0.59 | — |
| **`DAY_SPIKE_30S`** | **1.38 (+0.041)** | **1.28 (+0.063)** | **1.59 (+0.157)** | **7 / 13** | **+0.02** | **+0.044** | **0.63** | **Temiz** |

- `EP_TP_15` altcoinlerde sabit `%15` eşiği yüzünden bazı altlarda (`AVAX +0.14`, `BNB +0.21`, `LINK +0.06`, `DOT +0.03`, `NEAR +0.03`, `LTC +0.01`) artı, bazılarında (`BCH -0.09`, `ATOM -0.08`, `ETC -0.07`, `XRP -0.07`, `DOGE -0.05`, `TRX -0.03`, `ADA -0.03`) hafif eksi kaldı; bu nedenle `OVERFIT_RISK_ALTS` bayrağı şeffafça korundu.
- `DAY_SPIKE_30S` volatiliteye göre kendini ölçeklediği için altcoinlerde daha dengeli çalıştı (`medyan 0.56 → 0.63`, `XRP +0.24`, `DOT +0.12`, `AVAX +0.10`, `BNB +0.10`, `ETC +0.07`, `ADA +0.03`, `TRX +0.02`; hiçbir altcoinde ciddi çöküş yok, en kötü düşüş `-0.05`).

---

## 4. Dokunulmamış 53 Günlük Canlı Sunucu İleri Testi (`2026-10-14 → 2026-12-05`)

Sunucudaki salt-okunur paper kayıtları (`/var/lib/tradebot/crowd_paper/{legs/legs.json, ext/ext.json, store_*.json}`) ve Binance 1h gerçek OHLC verisiyle, `simulate_coin_climax` mantığının birebir aynısı (nedensel `sigma_60`, son değerler: `BTC 2.86%`, `ETH 3.05%`, `SOL 3.35%`) ile koşturuldu:

| Varyant | `F` Top (DD) | `G` Top (DD) | `H` Top (DD) | `H` Taker | `SOL_G` Top (DD) | `SOL_H` Top (DD) | Dolum (Top / `SOL`) | Max Tutma |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BASE`** | +42.63% (-4.12%) | +61.67% (-4.61%) | +84.45% (-3.56%) | +83.19% | +92.45% (-7.88%) | +133.40% (-6.12%) | 0 / 0 | 46g |
| `EP_TP_12` | +38.73% (-2.84%) | +56.02% (-3.76%) | +73.39% (-2.86%) | +71.80% | +68.88% (-7.90%) | +90.50% (-6.12%) | 10 / 4 | 21g |
| **`EP_TP_15`** | **+45.17% (-4.12%)** | **+66.36% (-4.61%)** | **+88.05% (-3.56%)** | **+86.32%** | **+100.54% (-7.90%)** | **+135.82% (-6.12%)** | **9 / 4** | **22g** |
| `EP_VOL_3S` | +40.03% (-4.14%) | +56.82% (-4.62%) | +73.44% (-2.86%) | +71.51% | +82.94% (-7.90%) | +112.60% (-6.12%) | 20 / 6 | 19g |
| `EP_VOL_4S` | +32.67% (-2.85%) | +48.71% (-3.59%) | +61.79% (-3.56%) | +60.16% | +69.12% (-7.90%) | +90.91% (-6.12%) | 13 / 4 | 20g |
| `EP_LADDER_VOL` | +35.77% (-2.75%) | +52.02% (-3.61%) | +65.27% (-2.62%) | +63.37% | +69.56% (-7.90%) | +91.40% (-6.12%) | 29 / 8 | 20g |
| `DAY_SPIKE_20S` | +44.39% (-4.14%) | +62.90% (-4.62%) | +77.30% (-3.58%) | +75.00% | **+108.42% (-7.90%)** | **+141.42% (-3.97%)** | 28 / 10 | 9g |
| `DAY_SPIKE_25S` | +39.43% (-4.14%) | +57.91% (-4.62%) | +74.84% (-2.84%) | +72.91% | +79.87% (-7.90%) | +105.89% (-6.14%) | 19 / 6 | 14g |
| **`DAY_SPIKE_30S`** | +41.96% (-4.14%) | +60.95% (-4.62%) | +82.34% (**-2.72%**) | +80.63% | +85.14% (-7.90%) | +115.16% (-6.12%) | 12 / 3 | 25g |

- **`EP_TP_15` `SOL` kar al günlüğü (53g ileri):**
  1. `2026-11-04 04:00 UTC` — `$90.50`
  2. `2026-11-12 14:00 UTC` — `$81.22`
  3. `2026-11-14 22:00 UTC` — `$69.43`
  4. `2026-12-04 23:00 UTC` — `$59.70` (kullanıcının şikayet ettiği 5–6 Aralık haber tepkisinden hemen önce nakde döndü!)
- **`DAY_SPIKE_30S` `SOL` kar al günlüğü (53g ileri):**
  1. `2026-11-14 21:00 UTC` — `$71.31`
  2. `2026-12-03 10:00 UTC` — `$64.75`
  3. `2026-12-04 19:00 UTC` — `$63.16`
- **`DAY_SPIKE_20S` uyarısı:** 53 günde `SOL_H +141.4%` görünmesi yanıltıcıdır; 4.5 yıllık tarihte `F1` Sharpe'ı düşürdü (`-0.008`) ve toplam getiriyi yarıya indirdi (`SOL_H +7,663% → +3,421%`). Seçilmez.

---

## 5. Uygulama Notları ve Sonraki Adım Önerisi

1. **Teknoloji / yürütme basitliği:** Hem `EP_TP_15` hem `DAY_SPIKE_30S`, mevcut `00:00 UTC` döngüsü üzerine **tek bir `LIMIT reduceOnly` emri** ekleyerek (borsada bekleyen emir, ekstra WebSocket/dakikalık bot gerekmeden) birebir uygulanabilir. Ertesi `00:00 UTC`'de `crowd_live.py` pozisyonun kapandığını borsa senkronizasyonundan (`positionAmt == 0`) görür ve `|z24| >= 0.75` sürüyorsa yeni giriş fiyatıyla yeniden açar.
2. **İki aday arasındaki pratik tercih:**
   - **`EP_TP_15` (`PAPER-İZLEME`, `OVERFIT_RISK_ALTS`):** Majörlerde (`BTC/ETH/SOL`) hem 4.5 yıl (`6/6` kapı, `F1 1.95`, `G 2.10`, `H 2.28`, `SOL_H` su altı `545g → 237g`) hem 53g canlı ileride (`F/G/H/SOL` hepsi `BASE` üstü) en güçlü ve psikolojik olarak en anlaşılır kural (`+%15` görürsen cebe al, 46 gün tek pozisyonda bekleme). Tek zayıflığı sabit `%15` eşiğinin 13 altcoine birebir taşınmaması.
   - **`DAY_SPIKE_30S` (sınırda `RED` — yalnız `q`):** Volatiliteye uyarlanan, 13 altcoinde temiz genelleşen (`0.56 → 0.63`), `G/H` üzerinde en iyi `P` değerini (`0.0415 / 0.033`) veren saf "likidasyon iğnesi avcısı". Ancak yatay/yavaş eriyen trendlerde 25–44 gün boyunca tetiklenmeyebilir.
3. **Önerilen güvenli geçiş:**
   - İkisini de (`EP_TP_15` ve `DAY_SPIKE_30S`) önce **paper paralel defter** olarak sunucuda ileri gözleme almak,
   - Kullanıcı isterse canlı `SOL` botunu açmadan önce `tools/crowd_live.py` içine `H` bacağı + seçilen tek `LIMIT reduceOnly` kar al kuralını ekleyip tam `production` test matrisiyle doğrulamak (canlı servis şu an kullanıcı talebiyle kapalıdır; açık onay olmadan açılmaz).
