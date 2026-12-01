# XSM Çöküş Korumalı Varyantlar — İleri Paper Ön Kayıt (2026-12-01, ileri veri görülmeden)

Kaynak teşhis: `2022-03-01 → 2026-11-27` tam Binance USD-M evreni (`binance_um_1d_20261122` + `binance_um_nov_delta_20261128` + `listings_20261122/BTCUSDT`).
**Statü:** `DATA_SEEN` (tarihsel + Ekim–Kasım 2026 OOS görüldükten sonra kuruldu; yalnız ileri paper verisiyle değerlendirilir).
Mevcut `XSM_7D_K4` ve `XSM_ENS` kitaplarının kuralları ([PLAN_xsm_forward.md](../xsm_robust_20261123/PLAN_xsm_forward.md)) **değiştirilmez**.

## 1. Tarihsel Doğrulama Özeti (Gerekçe — `2022-03-01 → 2026-11-27`, gerçek funding + 5 bps taker + STOP50)

| Kitap | Sh | `2×` Maliyet Sh | Toplam | MaxDD | Poz. Ay | 44g OOS (`10-15..11-27`) | `vs ENS_42` (`dSh / P`) | `G+0.5×` Sh / DD / `P` | `H+0.5×` Sh / DD / `P` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `XSM_ENS` (mevcut 42 kitap) | `+0.86` | `+0.71` | `+219%` | `-50.2%` | `%52.6` | `-23.0%` | baz | `2.15 / -28.4% / 0.149` | `2.35 / -21.6% / 0.143` |
| `XSM_SBTC` (frensiz kontrol) | `+1.02` | `+0.85` | `+252%` | `-29.1%` | `%61.4` | `-11.2%` | `+0.16 / 0.384` | `2.19 / -23.4% / 0.063` | `2.37 / -21.7% / 0.065` |
| **`XSM_SBTC_BH`** *(ana aday 1)* | **`+1.24`** | **`+1.09`** | `+254%` | **`-17.5%`** | `%59.6` | **`-5.7%`** | `+0.39 / 0.237` | **`2.24 / -20.8% / 0.018`** | **`2.42 / -18.6% / 0.018`** |
| `XSM_LCAP` (frensiz kontrol) | `+1.05` | `+0.89` | `+287%` | `-43.4%` | `%57.9` | `-19.1%` | `+0.19 / 0.246` | `2.24 / -28.8% / 0.053` | `2.42 / -22.3% / 0.056` |
| **`XSM_LCAP_BH`** *(ana aday 2)* | **`+1.36`** | **`+1.21`** | **`+324%`** | `-31.1%` | **`%61.4`** | `-11.9%` | **`+0.50 / 0.081`** | **`2.30 / -28.2% / 0.006`** | **`2.47 / -20.5% / 0.006`** |

- Günlük `G / H` korelasyonları: `XSM_SBTC_BH` `0.034 / 0.030`; `XSM_LCAP_BH` `0.049 / 0.050`.
- Sunucu mevcut 7g paper penceresinde (`2026-11-24 → 2026-11-30`, BTC freni aktif `btc_r30 = -22%..-26%`): `BASE_K4 +18.34%` (`XSM_ENS +13.32%`), `SBTC_RAW +5.91%`, `SBTC_BH +1.47%`, `LCAP_RAW +4.70%`, `LCAP_BH +1.19%`.

## 2. Donuk Kurallar (4 yeni 0-ağırlık gölge kitap; 2 karar alt-kitabı/gün)

Ortak taban: mevcut `xsm_paper.py` skoru `r7 / sigma30`, uygunluk (`≥ 30` gün kapanış, 30g medyan hacim `≥ 10M USD`), 7 günlük bacak, `STOP50` (1m dolum), `taker 5 bps`, gerçek funding, `%1` delist cezası, 7 haftanın günü eşit ortalaması (`W0..W6`, `k = 4`, gün şansına kapalı).

- **BTC giriş freni (`BH`, sıfır ekstra turnover — yalnız yeni açılan 7g bacağa giriş anı `D 00:00 UTC`'de uygulanır):**
  - `btc_r30 = close(BTC, D) / close(BTC, D - 30) - 1`
  - `btc_vol20 = stdev(1g BTC getirileri, D-19..D, ddof=1) * sqrt(365)`
  - `brake = (btc_r30 < -0.07) or (btc_vol20 > 0.55)`
  - `bh_mult = 0.25` eğer `brake`, aksi halde `1.0`.
- **Karar alt-kitabı 1 (`SBTC_W{wd}`):**
  - Short: `BTCUSDT` hariç en düşük skorlu 4 uygun altcoin (`-1/8` her biri).
  - Long: `BTCUSDT` (`+1/2`), `BTCUSDT` kline geçmişi mevcutsa.
  - Bundan 2 kitap hesaplanır: **`XSM_SBTC`** (`1.0×` kontrol) ve **`XSM_SBTC_BH`** (`bh_mult` frenli ana aday).
- **Karar alt-kitabı 2 (`LCAP_W{wd}`):**
  - Short: en düşük skorlu 4 uygun altcoin (`-1/8` her biri).
  - Long: son 7 günlük getirisi `r7 <= +0.50` (`+%50`) olan uygun coinler arasından en yüksek skorlu 4 coin (`+1/8` her biri).
  - Bundan 2 kitap hesaplanır: **`XSM_LCAP`** (`1.0×` kontrol) ve **`XSM_LCAP_BH`** (`bh_mult` frenli ana aday).
- Tüm kitaplar **sıfır portföy ağırlığıyla** kaydedilir; canlı emir yoktur.

## 3. İleri Dönem ve Karar Kuralları

- **Başlangıç:** Sunucu kurulumundan sonraki ilk tam `00:00 UTC` karar günü (`2026-12-02`; geçmişe dönük karar eklenmez).
- **Kıyaslama:** Mevcut `XSM_ENS` ve `XSM_7D_K4` ile birebir aynı ileri günlerde yan yana raporlanır (`paper_digest.py`).
- **İlk değerlendirme:** En erken 26 hafta sonra (tam güç `407` gün).
- **Kapatma:** 0.5 ölçekli ileri düşüş `-%30`'u aşarsa kitap kapanır.
- **Ağırlık verme:** Ayrı kullanıcı onayı gerekir; ileri dönemde pozitif Sharpe, `H + 0.5×` eşleştirilmiş kazanç `> 0`, durdurma eşiği aşılmamış ve takip paritesi (seçim `%100`, günlük fark `< 5 bps`, stop kayma medyanı `≤ 100 bps`) temiz olmalıdır.
