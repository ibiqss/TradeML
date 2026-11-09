# CROWD-F1 testleri nasıl yapıldı, kodda nerede, ne kadar güvenilir (2026-11-09)

**Güncelleme:** yedi önerinin metne birebir hali ve formül karşılaştırması için [RESULTS_critique_v2.md](RESULTS_critique_v2.md); aşağıdaki bölüm 4 ilk koşuyu anlatır ve kısmi uygulamadır.

Bu dosya, 2026-11-09'da F1 üzerinde yapılan testleri kod bağlamıyla anlatır. Asıl odak yedi önerili test (`tools/crowd_critique_tests.py`). Satır numaraları bu commit'e aittir.

## 1. Kısa özet

- Testin altyapısı doğrulandı. F1 ağırlıkları ve maliyetli kitap, test motoru kullanılmadan ham dosyalardan yeniden kuruldu; **birebir aynı** çıktı (bölüm 6).
- **Bir hata bulundu ve düzeltildi:** büyük hesap testinde eksik veri "ayrışma" sayılmıştı. Sonuç değişti (bölüm 7).
- **Sohbette söylenen iki şey yanlıştı, biri de kanıtsızdı** (bölüm 7).
- "0 / 7" sonucu şu demektir: hiçbir değişiklik önceden yazılmış kuralı geçmedi. "F1 en iyisidir" demek **değildir** (bölüm 8).

## 2. Test edilen şey: CROWD-F1

Veri `data/snapshots/refresh_20261014`. Dönem `research_core.SEL0` → `END`: 2022-03-01 → 2026-10-14, BTC / ETH / SOL.

| adım | ne yapılıyor | kod |
|---|---|---|
| Veri zamanı | 1h mum açılış + 1 s'te, 5m L/S oranı `create_time` + 5 dk'da bilinir | `tools/crowd_context_all.py:37` (`ctx_frame`) |
| Oranı saatlik yapmak | O saatte bilinen son değer; 2 saatten eskiyse boş | `tools/combo_context_study.py:54` (`known`) |
| z | 90 günlük ortalama ve std, en az 30 gün | `tools/combo_context_study.py:64` (`z`) |
| z24 | z'nin 24 saatlik ortalaması, en az 12 saat | `tools/crowd_context_all.py` (`f["z24"]`) |
| SMA rejimi | 00:00 kapanışları, 200 gün, en az 60 | `tools/crowd_variants.py:36` (`regime`) |
| Ağırlık | z24 > 0.75 short, < −0.75 long; trendle aynıysa 1, tersse 0.5 | `tools/crowd_signal_variants.py:55` (`weights`) |

## 3. Kâr-zarar nasıl hesaplanıyor

Motor `tools/crowd_economics.py:110` (`coin_book`), `"maker"` modu; canlı paper'da kullanılan modelin araştırma karşılığı.

- D günü 00:00 satırındaki ağırlık, 1/3 katsayısıyla D+1 s … D+24 s satırlarında tutulur.
- Saatlik getiri = tutulan pozisyon × kapanış değişimi − tutulan pozisyon × funding. Funding, ödemenin ait olduğu saate yazılır (`combo_context_study.py:75`, `accrual=True`).
- Ağırlık değişimi limit emir sayılır: 60 dakikalık 5m barlar (`maker_execution.py:43`) fiyatı 1 bp geçerse maker 1.8 bps, geçmezse 5 bps + 60. dakika kapanışına kadar kayma (`REAL_USDT_BNB`).
- Coinlerin günlük sonuçları toplanır.

## 4. Yedi test

Her biri tek değişiklik. Tablo kodu `tools/crowd_critique_tests.py:116-117`. Eşik 0.75, boyut, saat, tutma aynı.

| ad | amaç | kural | kod |
|---|---|---|---|
| LOG | 2:1 ve 1:2 oranları simetrik olsun | z, `log(oran)` üzerinden | `:67` (`LOGZ`) |
| REL | Ortak piyasa etkisini çıkar, coin'e özgü aşırılığı al | z24 − üç coinin ortalaması; önceki 365 günde z24 ile aynı dağılıma ölçeklenir | `rescaled` `:30` |
| REL_NEUTRAL | Piyasa yönünden tamamen bağımsız ol | REL ağırlıkları − günlük üç coin ortalaması | `:116` |
| HYST | Eşik çevresinde aç-kapatı azalt | 0.75 üstünde gir, aynı yönde 0.30 üstünde kal | `hysteresis` `:42` |
| INVVOL | Coinleri eşit riskle taşı | ağırlık × (1/σ) / ortalama(1/σ); σ 30 günlük | `:114-115` |
| TOP | Büyük hesaplar kalabalıkla aynı mı? | `toptrader_z` 24 s ortalaması; aynı / ayrışma; **yalnız seçim döneminde** iyi olan grupta işlem; veri yoksa filtre yok | `:98`, `:117` |
| SPEED4 | Kalabalık büyüyor mu çözülüyor mu, yöne göre | `dz24 = z24 − 24 s önceki z24`; long ve short için seçim döneminde iyi olan grup | `:100`, `:106` |

Grup seçimleri (ham JSON `chosen_on_selection`): TOP `same`; SPEED4 `long_unwinding` ve `short_piling`.

## 5. Karar kuralı

`tools/gate_reeval.py:43` (`paired_gain`), `:33` (`blocks`): F1 ve varyantın aynı günleri birlikte, ortalama 10 günlük bloklarla 2000 kez yeniden örneklenir; kazancın ≤ 0 olma oranı P.
Geçmek için: P ≤ 0.10, yedi varyantta Benjamini–Hochberg q = 0.20 ve half1, half2, test kazancı ≥ 0. Kural sonuçlardan önce commit edildi (3c4936d1). En üst sonuç PAPER-İZLEME.

## 6. Bağımsız kontroller (`tools/verify_critique.py`, ham `raw/verify_critique.json`)

| kontrol | sonuç |
|---|---|
| F1 ağırlıkları, yardımcı kod kullanılmadan ham dosyadan | 3 coinde 1688 / 1688 gün aynı |
| Taker kitap, motor kullanılmadan | Sharpe 1.7634 = 1.7634, günlük en büyük fark 0 |
| RESID, ölçekleme, HYST, RANK'te geleceğe sızma (kesim sonrası veri bozulunca geçmiş değişmemeli) | hepsi temiz |
| Kontrolün çalıştığının kanıtı (bilerek tüm dönem regresyonu) | yakalandı |
| Eksik girdi | `dz24` eksik gün 0; `toptrader` eksik ~%20 (2022 ve 2023 başı): **hataya buradan ulaşıldı** |

Kontrol edilmeyenler: limit emir dolum modeli burada yeniden yazılmadı (2026-10-19 denetiminde ve canlı karşılaştırmada test edilmişti: 9 değişikliğin 8'i maker doldu). LOG ve INVVOL için ayrı sızma kontrolü yok; ikisi de yalnız geçmişe bakan `rolling` kullanıyor.

## 7. Düzeltmeler

**Kod hatası.** `np.sign(NaN) == ...` False verdiği için büyük hesap verisi olmayan günler "ayrışma" sayıldı. Düzeltme `:98`.

| | hatalı koşu | düzeltilmiş |
|---|---|---|
| Seçim döneminde iyi grup | ayrışma | aynı yön |
| Aynı yön / ayrışma (bps) | +30.3 / +33.4 | +30.3 / +16.2 |
| TOP Sharpe | 1.26 | 1.86 |
| P(kazanç ≤ 0) | 0.98 | 0.36 |
| Kural | geçmedi | geçmedi |

**Sohbette yanlış söylenenler.**
1. "Büyük hesaplar aynı yönde mi ayrışıyor mu fark etmiyor (+30 ve +33)": yanlıştı, hatalı veriden geliyordu. Düzeltilmiş halde aynı yön +30.3, ayrışma +16.2; ama son 11 ayda tersine dönüyor (+22.9 / +33.8).
2. "Üç coinde ortak bahis endişesi geçerli çıkmadı": yanlıştı. Genel beta −0.06 ama pozisyonlu günlerin %23'ünde üç coin aynı yönde; o günlerde beta +0.75 / −0.89. Yani o günler gerçekten piyasa yönüne bahis (ortalama +50 / +38 bps kazanmış olsa da).
3. "Sinyal zayıf bir kaza gibi davranmıyor": dayanağı yoktu; bölüm 8.

## 8. Bu testler neyi söyleyemez

- **Taban avantajlı.** F1'in 0.75 eşiği, 00:00 saati, 24 saati ve 90 günü aynı veride seçildi. Seçilmiş kazanana karşı yapılan her karşılaştırma varyantın aleyhine eğilimlidir. Bu yüzden "geçmedi" ≠ "daha kötü".
- **Belirsizlik geniş.** Kazanç %90 aralıkları çoğunda sıfırı kapsıyor (TOP −0.27 … +0.46, REL −1.40 … +0.20). Aralığı tamamen negatif olan tek varyant REL_NEUTRAL.
- **Her öneri tek ayarla denendi.** Başka eşikler veya pencereler denenmedi (bilerek; çoklu denemeyi artırmamak için).
- **Veri görülmüş.** Son 11 ay onlarca kez kullanıldı; sonuçlar en fazla paper adayı üretir.
- **TOP 2022'de yok.** O yıl filtre uygulanmadı.
- **Olgu tabloları brüt.** Maliyet ve funding yok; t değerleri günlere göre kümeli.
- **Lot simülasyonları** bugünkü fiyatla sabit lot değeri kullanır. **Stop simülasyonu** son fiyatla çalışır (yürütücü mark fiyat). Marjin ve tasfiye modellenmedi.

## 9. Aynı gün yapılan diğer testler

| çalışma | soru | kod | rapor |
|---|---|---|---|
| Küçük sermaye | 200 $'da lot + stop + evren | `tools/small_capital.py` (`real_w:30`, `stops:41`, `book:60`) | `../small_capital_20261109/RESULTS_small_capital.md` |
| Karar saati | Daha sık analiz, dilimleme | `tools/crowd_f1_timing.py` | `../small_capital_20261109/RESULTS_f1_timing.md` |
| Sinyal tanımı | Artık, yüzdelik sıra, hız | `tools/crowd_signal_variants.py` (`residual_signal:34`, `rank_signal:49`) | `../small_capital_20261109/RESULTS_signal_variants.md` |

Her üçünde taban kontrolü `research_core.crowd(0.75)` ile yapıldı (fark 0). Büyük hesap verisi kullanmadıkları için bu hatadan etkilenmediler; `dz24` eksik gün sayısı 0.

## 10. Yeniden üretmek

```bash
.venv/Scripts/python.exe -W ignore tools/crowd_critique_tests.py analysis/reports/critique_20261109/raw
```

```bash
.venv/Scripts/python.exe -W ignore tools/verify_critique.py analysis/reports/critique_20261109/raw/verify_critique.json
```
