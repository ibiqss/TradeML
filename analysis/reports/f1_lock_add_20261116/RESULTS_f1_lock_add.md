# CROWD-F1 dinamik kâr koruma ve kârdayken ekleme — sonuç (2026-11-16)

Plan `PLAN_f1_lock_add.md` (commit 1a65785c, sonuçlardan önce). Araç `tools/f1_lock_add.py` + `tools/exit_sim.py` aktivasyon eki (commit 93fe3f9e),
testler `tests/test_f1_lock_add.py` (kaydırma testi dahil). Ham: `raw/f1_lock_add.json`, günlük seriler `raw/f1_lock_add_series.parquet`. Trial ledger'a
6 satır (`f1_lock_add_v1`). **Karar: 0 / 6 — hepsi RED.** Canlı ve paper değişmez.

## Kullanıcının gözlemi doğru (betimleyici, 2022-03 → 2026-10, 575 F1 epizotu, coin başına)
| | epizot | payı | zirve ort. | bitiş ort. | geri verilen ort. | zirvenin yarısından fazlasını geri veren | zararla biten |
|---|---|---|---|---|---|---|---|
| girişten ≥ +1σ gören | 263 | %46 | +%13.5 | +%6.8 | %6.8 | %54 | **%27** |
| girişten ≥ +%3 gören | 281 | %49 | +%12.9 | +%6.2 | %6.8 | %56 | **%30** |
| +1σ'yı hiç görmeyen | 312 | %54 | — | **−%2.65** | — | — | — |

σ medyanı BTC %2.5, ETH %3.2, SOL %4.3. Toplam epizot sonucu (birim boyut) +%949; bunun **+%1894'ü** +1σ'yı görüp onun üstünde biten epizotlardan
geliyor, geri kalan her şey toplamda negatif. "+%3'te iken geri verip zararla kapanan" işlem gerçekten sık (+%3'ü görenlerin %30'u), ama kârın
tamamını taşıyan da aynı noktadan devam eden epizotlar; ikisi o anda ayırt edilemiyor.

## Varyantlar (taban CROWD-F1; Sharpe / toplam % / maks. DD)
| varyant | tetik | seçim | test (son 11 ay) | Sharpe kazancı yarı1 / yarı2 / test | P(kazanç ≤ 0) | net puan | üçlü portföy seçim / test | karar |
|---|---|---|---|---|---|---|---|---|
| **F1** | — | 1.84 / +%563 / −22.1 | 1.64 / +%58.5 / −20.2 | — | — | — | 2.31 / 1.86 | taban |
| LOCK_EP_1 (+1σ'da kur, 1σ iz, giriş tabanı, epizot sonuna kadar düz) | 243 kilit | 1.68 / +%200 / −17.1 | 0.85 / +%16.4 / −15.1 | −0.16 / −0.02 / −0.79 | 0.84 | −123 | 2.39 / 1.50 | RED |
| LOCK_EP_2 (+2σ'da kur) | 170 | 1.58 / +%207 / −16.7 | 1.40 / +%34.3 / −12.7 | −0.31 / −0.10 / −0.24 | 0.82 | −105 | 2.33 / 1.81 | RED |
| LOCK_DAY_1 (günlük, ertesi gün yeniden gir) | 218 | 1.69 / +%410 / −20.5 | 1.33 / +%41.1 / −20.1 | −0.34 / +0.17 / −0.31 | 0.93 | −40 | 2.27 / 1.68 | RED |
| ADD_EP_1 (+1σ'da %50 ekle, epizot sonuna kadar) | 266 ek | 1.74 / +%979 / −27.6 | 1.72 / +%92.6 / −25.2 | −0.19 / −0.01 / +0.08 | 0.82 | +88 | 2.25 / 1.91 | RED |
| ADD_EP_1_LOCK (ekle + kilit) | 266 / 243 | 1.67 / +%253 / −18.2 | 0.96 / +%23.7 / −16.7 | −0.26 / +0.07 / −0.68 | 0.86 | −98 | 2.37 / 1.56 | RED |
| ADD_DAY_1 (günlük ek, 00:00'da kaldır) | 660 | 1.71 / +%658 / −29.7 | 1.68 / +%73.0 / −20.9 | −0.15 / −0.14 / +0.04 | 0.88 | +29 | 2.24 / 1.90 | RED |

BH q hepsinde 0.93. Hiçbir varyant ön kayıtlı kuralın hiçbir kapısını geçmiyor.

## Okuma
- **Kilit**: düşüşü 3–7 puan azaltıyor (yalnız seçimde −22 → −17), ama getiriyi yarıdan fazla kesiyor; testte kayıp daha büyük (−0.79 Sharpe). Kilit
  tetiklenen epizotların bir kısmı geri dönüp zararla bitecekken korunuyor, ama daha fazlası +%13'lük ortalama zirveye ve ötesine gidecekken
  +%3–5'te kapanıyor. Epizot düzeyinde "düz kal" en pahalısı; günlük yeniden giriş bedeli azaltıyor ama sıfırlamıyor (R3 ile aynı ders).
- **Ekleme**: ham getiri artıyor (ADD_EP_1 seçim +%979, test +%93) ama bu kaldıraç: Sharpe düşüyor ve DD derinleşiyor (−27.6). Aynı riski
  tabanın boyutunu büyüterek de almak mümkün; kârdayken ekleme bilgi taşımıyor (eklenen kısım ortalamada taban kadar kazanmıyor).
- **Ekle + kilit**: iki etkinin kötü tarafları birleşiyor.
- Son 3 ayda eklemeler iyi görünüyor (+0.40 / +0.46 Sharpe) ama 92 gün, kural dışı; kabul için kullanılmaz.

## Canlı boyutta
Bugünkü canlı (yalnız SOL, ~9.5 $, kaldıraçsız, ~10 $ tavan): %50 ek ≈ 4.75 $ Binance 5 $ minimumunun altında, taban + ek ≈ 14 $ tavanın üstünde.
Ekleme geçseydi bile bugünkü boyutta uygulanamazdı. Kilit uygulanabilir ama zarar veriyor.

## Sonuç
Gözlem doğru, çare değil: F1'in kârı az sayıda uzun koşudan geliyor, kâr koruma o koşuları kesiyor, ekleme ise risk-ayarlı hiçbir şey katmıyor.
Mevcut kural (her 00:00'da yeniden değerlendir, borsada 4σ felaket stopu) kalır. Bu aile kapandı; aynı aktivasyon / iz / ek parametrelerinde
yeni tarama yapılmaz.
