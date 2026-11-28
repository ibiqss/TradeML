# Son Durum Özeti: Opus/Repo Denetimi, Aday Elemesi ve 2026-11-27 Taze OOS Sonuçları

**Tarih:** 2026-11-28 / 2026-11-29  
**Kapsam:** Repo/Opus adli denetimi, elimizden kaçan/raftaki adayların örneklem hızı filtresi ve kalan 3 yüksek sıklıklı adayın (`XPREM_KR`, `HL_E2_NOTIONAL`, `XSM` + iyileştirmeleri) `2026-11-27` kapanışına kadar güncellenmiş verilerle taze OOS testi.  
**Ham çıktılar:** `raw/hl_e2_updated_20261128.json`, `raw/xsm_updated_20261128.json`, `raw/xsm_variants_daily_20261128.csv`.  
**Yeni veri deltaları (eski snapshot'lara dokunulmadı):** `data/snapshots/binance_um_nov_delta_20261128/`, `data/snapshots/upbit_krw_20261128/`, `data/snapshots/hydromancer_all_delta_20261128/`.  
**Sunucu:** Değişiklik yapılmadı (salt-okunur araştırma).

---

## 1. Yönetici Özeti (Kısa Gerçek)

1. **"Opus büyük bir edge'i gömdü" tezi büyük ölçüde kapandı:** Rafta bekleyen veya sınırda kalan yüksek sıklıklı adayları `2026-11-27` verisiyle test edince gizli bir para makinesi çıkmadı (`XPREM_KR` kesin `RED`, `XSM` taze 44 günde `-%25` düştü).
2. **Gerçekten çalışan tek mekanizma ailesi:** Perakende kalabalığın tersine konumlanma — Binance majörlerde **`G / H`** (45g canlı paper `+%36.2 / +%45.8`) ve Hyperliquid altcoinlerde **`HL_E2_NOTIONAL`** (taze 10g OOS `+%1.15`, 44g `+%1.86`, 11/12 ay artı, `PAPER-İZLEME` geçti).
3. **Kamuya açık Binance 1d/1h fiyat + hacim + funding + borsalar arası prim alanı kurudu:** 250+ denemeden sonra yeni bağımsız yüksek-frekanslı yön alfası çıkmıyor.

---

## 2. Repo ve Claude Opus Adli Denetim Özeti

- **Kod tabanı oranı:** Takip edilen repo **1,819 `.py` (429,277 LOC)** + 459 `.md` (24,181 LOC) + 251,898 takip dışı dosya. Sunucuda gerçekten çalışan üretim kodu (`deploy/deployments.jsonl`): **19 `.py` dosyası = 4,717 LOC (`%1.10`)**.
- **Atıf ayrımı:**
  - *Ekim başı (`a47a93fa`, Codex dönemi, 338,583 LOC):* v2 hash-noter bürokrasisi (`research_governance.py` 5,989 LOC, `trial_receipts.py` 2,552 LOC), `config/pipeline_freeze.json`, `SKILL.md` ve karantinalı Ollama `analysis/strategy_factory/discovery/` kafesi (3,298 LOC; 0 kez kullanıldı, `discovery_contracts.py` içinde `"futur"` yasağı onaylı `"FUTURES_CONTEXT"` girdisini otomatik reddediyor).
  - *Opus dönemi (`2026-10-08 → 2026-11-26`):* **537 / 770 commit (`%69.7`)**, 32 ana + 24/24 alt-agent oturumu, `+92,547 / -35,123` Python LOC. Bunun yalnızca **`+5,482` LOC'u (`%5.9`)** üretimde; `+47,876` LOC tek seferlik `tools/`, `+12,628` LOC kapı/dispatch, `+11,348` LOC sonradan terk edilen v2 `research/` + `live_trading/`.
- **Gereksiz ağırlıklar ve keyfi engeller:**
  - 2026-10-08..12 arası 25 Opus commit'iyle yamalanan (`lean_backtrader`, `frozen_dispatch`, `evidence_cache`, `rule_controls_v3`) v2 hattı 23 Ekim'de terk edildi (`analysis/research_protocol/` altında 18,524 ölü dosya).
  - 2026-10-14'te yazılan `staged_gates.py` + `trial_registry.py` varsayılan kapalı bırakıldı (3 satır kayıt, hiç açılmadı).
  - `tools/research_eval.py`'deki sabit `PRIOR_TRIALS = 300` havuzlu DSR, ölçülen 41 satırın 27'sini (`%65.9`) `< 0.05`'e ezdi.
  - `tools/crowd_live.py` güvenlik katmanı (dead-man switch, `MARK_PRICE` stop, `reduceOnly`, `equity_cap`, `kill_dd`) **sağlam**, fakat `A..G` sabit listesi canlıda `H` (`DXG`) bacağını kodla kilitliyor.

---

## 3. Aday Elemesi (Örneklem Hızı ve OOS Filtresi)

### A. Temiz Testte Haklı Olarak Ölenler (Kapandı)
- `EFS` (uç funding ödeme saati): 392 görülmemiş coinde / 10,108 işlemde net `-1.0 bps`, toplam `-%50.2`, DD `-%77.3`, `PBO 0.806`.
- `C4` / `F1_IDLE_C4` ve `C3D`: Görülmemiş altcoinlerde rastgele girişin altında (`p_rand = 0.52..0.96`; `C3D` `Sh -0.35`).
- `CARRY_POS`: 2025 `%1.37`, 2026 `%0.04` (arbitraj bitmiş).
- `NL_D10_H28`: Sabit miktarda olaya özgü fark 2025'te `+47 bps`, 2026'da sıfır; stop kaymasına aşırı hassas.
- `Launchpool`, `Spot Delist (SDEL1)`, `Coinbase Alt Primi`, `DefiLlama TVL/Ücret`, `Trapped Side / IN_SHORT`, `CFTC/On-chain yön`: Tümü temiz testte negatif/gürültü.

### B. Kullanıcı Kararıyla Elenenler
- **Çok seyrek olaylar (paper doğrulaması 2–5 yıl sürer):** `MON2_SHORT_7D_S25` (~5–6 gün/yıl), `FDEL1_SHORT_PRE` (~10–12 gün/yıl + son duyuruda anında `reduceOnly` riski), `ANN2_K1_SKIP` (~30 olay/yıl + funding erimesi).
- **F1 altcoin genişlemesi (`F1_OWN_DOGE`, `F1_OWN_ADA`):** Yıllık tutarsızlık ve F1 tekrarı nedeniyle elendi.

---

## 4. 2026-11-27 Taze OOS Test Sonuçları (Kalan 3 Yüksek Sıklıklı Aday)

### 4.1. `#3 HL_E2_NOTIONAL` (Hyperliquid Altcoin Küçük-Hesap Notional) — **`PAPER-İZLEME` GEÇTİ**
- **Veri:** `hydromancer_all_20261119` (`2025-07-29 → 2026-11-18`) + yeni 9 günlük S3 delta (`2026-11-19 → 2026-11-27`).
- **Taze görülmemiş OOS:**
  - `2026-11-18 → 2026-11-27` (10 gün): **`+%1.15`** (aynı 10 günde `E1 -%0.94`, `E3 -%1.35`, `E4 -%3.45`).
  - `2026-10-15 → 2026-11-27` (44 gün): **`+%1.86`** (`Sharpe 1.11`).
- **Tam dönem (`2025-10 → 2026-11-27`):** Sharpe **`1.78`**, yıllık `+%30.2`, MaxDD **`-%8.4`**, `boot_p = 0.0460`, **BH `q = 0.1840 <= 0.20`** (önceki `0.202` eşiğinden geçti), `2×` maliyet (20 bps) Sharpe **`0.78`**, `h1 / h2 = 2.93 / 0.64`, `F1` korelasyonu `0.02`.
- **Aylık seri (%):** `2025-10: +3.10`, `2026-01: +2.84`, `02: +4.59`, `03: +2.74`, `04: +1.50`, `05: +2.87`, `06: +1.33`, `07: +2.34`, `08: +6.00`, `09: +0.80`, `10: -0.72`, `11: +0.90` (**12 aktif ayın 11'i pozitif**).
- **Kısıtlar:** ~1 yıl veri geçmişi, `h2` (`0.64`) daha zayıf, ort. ~13 coin + hedge gerektiği için canlıda en az `~$300+` sermaye ve günlük S3 (`LAG=2`) akışı ister.

### 4.2. `#4 XSM` ve İyileştirmeleri (Binance 669 Kripto Altcoin) — **44g OOS'TA AĞIR DÜŞÜŞ**
- **Veri:** `binance_um_1d_20261122` (`≤2026-10-31`, %100 gerçek funding) + `binance_um_nov_delta_20261128` (`2026-11-01 → 27` S3 1d OHLCV + tutulan 113 coinin tamamı için S3 `1h premiumIndexKlines` funding tahmini). `smart_stops_study.simulate_leg_chandelier` ile parite farkı `< 1e-13`.
- **Funding hassasiyeti (1–27 Kasım):** `XSM_K4_STOP50` `-%16.34` (0-funding `-%15.31`), `XSM_ENS_STOP50` `-%10.71` (0-funding `-%9.88`) — kayıp doğrudan fiyat hareketinden.

| Varyant | Tarihsel (`≤10-14`) Sh / DD | 15–31 Ekim | 1–27 Kasım | **44g OOS / DD** | Tam Dönem Sh / DD | 2026 Sh |
|---|---:|---:|---:|---:|---:|---:|
| `XSM_K4_NOSTOP` | `1.45` / `-50.8%` | `-10.40%` | `-22.11%` | **`-30.20%`** / `-31.5%` | `1.29` / `-50.8%` | `2.06` |
| `XSM_K4_STOP50` *(sunucu)* | `1.55` / `-50.2%` | `-11.01%` | `-16.34%` | **`-25.56%`** / `-26.9%` | `1.39` / `-50.2%` | `1.64` |
| `XSM_K4_CHAND4S` | `1.69` / `-44.1%` | `-7.10%` | `-14.24%` | `-20.33%` / `-22.4%` | `1.55` / `-48.9%` | `1.48` |
| `XSM_K4_HIVOL_HALF` | `1.62` / `-39.9%` | `-11.01%` | `-6.71%` | `-16.99%` / `-18.5%` | `1.47` / `-39.9%` | `1.92` |
| `XSM_K4_EC90_HALF` | `1.58` / `-41.8%` | `-9.34%` | `-8.06%` | `-16.65%` / `-18.1%` | `1.47` / `-41.8%` | `1.68` |
| **`XSM_K4_CHAND4S_HIVOL`** | `1.76` / `-35.3%` | `-7.10%` | `-4.44%` | **`-11.23%`** / `-13.5%` | **`1.63`** / **`-37.0%`** | `1.81` |
| `XSM_ENS_STOP50` *(sunucu)* | `1.06` / `-49.8%` | `-15.33%` | `-10.71%` | **`-24.40%`** / `-26.3%` | `0.85` / `-49.8%` | **`0.34`** |
| `XSM_ENS_CHAND4S` | `1.11` / `-46.1%` | `-15.16%` | `-8.74%` | `-22.57%` / `-25.4%` | `0.91` / `-46.1%` | `0.52` |
| `XSM_ENS_CHAND4S_HIVOL` | `1.13` / `-37.0%` | `-15.16%` | `-8.13%` | `-22.05%` / `-23.8%` | `0.88` / `-37.0%` | `0.61` |

- **Çıkarım:** `XSM` kesinlikle **0 ağırlıkta** kalmalı. `XSM_ENS` 2026'da zayıf (`Sh 0.34`). `CHAND4S + HIVOL_HALF` `K4` üstünde OOS kaybını yarıdan fazla kesti (`-25.6% → -11.2%`; BTC `hi_vol` 13/44 günde aktif).
- **Veri hijyeni uyarısı:** Binance USD-M'de Kasım 2026 itibarıyla 258 yeni sembol arasında `AAPLUSDT`, `ADBEUSDT`, `ABBVUSDT`, `AMATUSDT` gibi TradFi hisse perp'leri bulunuyor; sunucudaki `xsm_paper.py` evren filtresi ileride buna karşı kontrol edilmeli.

### 4.3. `#1 XPREM_KR` (Upbit KRW Alt Primi Kesiti) — **KESİN `RED`**
- **Veri:** 302/302 Upbit KRW marketi `2026-11-27`'ye kadar indirildi (`230` Binance eşleşmesi, gün başı medyan `45` uygun coin).
- **`FADE` (plan yönü):** `2022–10-14` Sharpe **`0.07`** (`-%0.0`, DD `-%23.7`), 44g OOS **`-%4.71`** (Ekim `-%1.42`, Kasım `-%3.34`), tam dönem `P = 0.538`, `PBO = 0.636`, **8/9 grid negatif**, 2026 Sharpe **`-1.24`**. Kompozisyon: brüt fiyat **`+%57.8`**, funding **`-%26.9`**, maliyet **`-%32.4`** (toplam `-%59.3` tüm brütü yutuyor).
- **`FOLLOW` (teşhis):** Sharpe **`-1.09`** (`-%51.1`, 9/9 grid negatif).
- **Karar:** Upbit primi, Coinbase primi ve DefiLlama kesitinin üçü de kapandı.

---

## 5. Sunucudaki Güncel Durum ve Sonraki Karar Noktası

- **Aktif canlı:** `crowd-live` (`G`, yalnız `SOL`, küçük sermaye).
- **Aktif paper + Telegram + `ops_health` (commit `1199e575` / `0c71c651`):** `CROWD` (`H` #1 `+%45.8`, `G` `+%36.2`), `XSM` (`XSM_ENS` + `XSM_7D_K4`, 0 ağırlık), `UNLOCK` (`V0/V1`, 0 ağırlık), `xex-recorder`, `deribit-quotes`.
- **Açık stratejik seçenekler:**
  1. Aramayı durdurup tek kanıtlı motor **`G / H`** üzerine odaklanmak (`H` canlıya düşünüldüğünde `crowd_live.py`'deki `A..G` sınırı ve profil güncellenir).
  2. Çalışan tek mekanizma olan perakende kalabalık karşıtını **`HL_E2_NOTIONAL`** paper kaydı ve `xex-recorder` verisiyle büyütmek.
  3. Kamuya açık Binance perp yön stratejisi aramayı tamamen bırakıp farklı bir piyasa/veri yapısına geçmek.
