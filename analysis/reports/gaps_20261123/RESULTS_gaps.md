# Paper öncesi eksik kapatma — sonuç (2026-11-23)

Plan: [PLAN_gaps.md](PLAN_gaps.md) (commit 1bd80738, sonuçlardan önce). Araçlar: `tools/gaps_study.py`, `tools/gaps_run.py`,
`tools/hourly_klines_download.py`, `tools/gaps_orderbook_sample.py`, `tools/gaps_minute.py`; testler `tests/test_gaps_study.py` (4/4).
Ham: `raw/gaps.json`, `raw/orderbook_measured.csv`, `raw/orderbook_sample.json`, `raw/hourly_needs.json`.
Veri: `data/snapshots/hourly_gaps_20261123` (622 coin, 2 736 coin-ay 1h, eksik yok), `data/snapshots/cryptohftdata_gaps_20261123`
(459 saatlik emir defteri, 13 sağlayıcıda yok), `data/snapshots/minute_stops_20261123` (128 stop günü 1m, coin + BTC).
Donmuş kurallar: XSM_7D_K4_FULLU, NL_D10_H28 (sabit miktar). Ağırlıklar (A3, karar): **G + 0.5 × XSM + 0.3 × NL**.

## Hüküm (plan ölçütleriyle)
- **XSM → paper'a girer.** Ölçülen maliyetle Sharpe 1.41 (≥ 0.75), test +%159.
- **NL → plan ölçütüyle paper'a girmez.** B1'in kötümser stop dolumunda (stop saatinin yükseği) kontrol P 0.381 > 0.10.
  Dakikalık inceleme (posthoc, aşağıda) bu sınırın aşırı kötümser olduğunu gösteriyor: gerçekçi stop-market dolumunda kontrol P 0.089 (geçer),
  dakikanın yükseğinden dolumda 0.137 (geçmez). **NL'in kaderi stop kaymasına bağlı; geçmiş veriden kesin karar çıkmıyor.**
- **Kaldıraç:** 2x hesap kaldıracında gün içi özsermaye bakım teminatının en az 8.6 katı → plan ölçütüyle 2x'e izin var (paper 1x ile de başlayabilir).

## A. Yeni veri gerektirmeyenler
| | sonuç |
|---|---|
| A1 çakışma | NL short açıkken XSM aynı coinde long: 15 coin-gün (%0.14, 3 olay); aynı yönde short: 66 coin-gün (%0.6). İhmal edilebilir. |
| A2 lot | XSM 300 USD'den itibaren bacakların %100'ü açılabiliyor (bacak = sermaye × 0.5 / 8 ≥ 5 USD). **NL BTC hedge'iyle 3 333 USD altında hiç açılamıyor** (slot 0.1 × 0.3 × sermaye ≥ 100 USD). 300–3 000 USD'de üçlü fiilen G + 0.5 × XSM: Sharpe 2.33, DD −%27.2. 10 000 USD'de tam üçlü: 2.55 / −%21.5. G'nin kendi lot kısıtı burada yok (canlı profil simülasyonu `b6a78d03`). |
| A4 NL kontrol, yaşama şartı yok | 461 olay, fark +318 bps, **P 0.0905** (geçer, ama sınırda). |

## B. Saatlik / dakikalık
**B1 — NL stop dolumu** (128 stop):

| model | stop başı ek zarar (ort. / p90, bps) | Sharpe | half1 / half2 / test (%) | p | kontrol farkı / P |
|---|---|---|---|---|---|
| günlük (mevcut) | — | 1.18 | +86.5 / +144.5 / +19.5 | 0.003 | +327 / 0.085 |
| **plan B1: stop saatinin yükseği** | 856 / 1 895 | 0.78 | +78.7 / +88.7 / +4.9 | 0.033 | +82 / **0.381** |
| posthoc: dakika, stop seviyesi (boşlukta açılış) | 7 / 164 | 1.18 | +85.7 / +144.3 / +19.7 | 0.003 | +318 / 0.089 |
| posthoc: dakika, tetik dakikasının yükseği | 201 / 530 | 1.09 | +83.6 / +132.3 / +15.7 | 0.004 | +264 / 0.137 |

Okuma: saatlik yükseğe dolum bir alt sınır; gerçek stop-market emri tetik dakikasında doluyor. Gerçek kayma "seviye" ile "dakikanın yükseği"
arasında. Kontrol P'nin 0.10 eşiği bu aralığın tam ortasında. Yeni coinlerde ani yükselişte stop-market kayması ölçülmeden NL'e para konamaz.

**B2 — hesap düzeyi (üçlü, A3 ağırlıkları):** günlük kapanışta DD −%21.5, gün içi en derin DD **−%25.9**; en kötü tek gün gün içi −%20.0.
Brüt pozisyon ortalama 1.27, en yüksek 2.74. Özsermaye / bakım teminatı (bakım = brüt × %2) en düşük: 1x 17.7, 2x 8.6, 3x 4.5.

**B3 — XSM bacakları gün içi (13 504 coin-gün):** pozisyon aleyhine en kötü tek saat −%139, en kötü gün içi −%315 (short tutulan bir coin gün içinde
4 katına çıktı); %1 dilim −%33, %5 dilim −%16; −%30'dan kötü 176 coin-gün. Bacak ağırlığı 0.5 × 1/8 olduğundan −%315'lik bir bacak hesabın
yaklaşık −%20'si. Stop / tavan varyantları antibleed'de RED olduğu için kural değişmez; bu kuyruk riski kabul edilerek paper'a girilir.

## C. Emir defteri (2025-06-28 → 2026-10-14, 00:00 UTC, 446 / 459 örnek)
| | n | yarım spread medyanı (bps) | 100 USD emir maliyeti medyanı | 1 000 USD emir maliyeti medyanı / p90 |
|---|---|---|---|---|
| NL girişleri | 151 | 1.3 | 1.5 | 2.9 / 8.1 |
| NL çıkışları (yalnız zaman çıkışı) | 99 | 1.7 | 2.7 | 4.7 / 9.4 |
| XSM emirleri | 196 | 0.9 | 1.2 | 2.5 / 6.4 |
Maliyet orta fiyata göre; 1 000 USD emir her örnekte görülen derinlikle tamamen doluyor. Önceki gün hacmine göre taraf başı ölçülen maliyet
(taker 5 bps dahil, medyan): <10M 11.3 · 10–30M 8.5 · 30–100M 8.0 · >100M 6.7 bps.

Ölçülen maliyetle yeniden koşu: XSM Sharpe 1.45 → **1.41** (test +%159); NL 1.18 → **1.22** (varsayılan 15 bps ölçülenden yüksekti); üçlü 2.55 → 2.54.
Sınırlar: yalnız 00:00 anı ve 2025-06 sonrası; stop çıkışları (ani yükseliş anı) örneklemde yok — NL'in asıl maliyet riski orada.

## Geçmişten ölçülemeyenler → paper kaydedicinin alanları
- Gerçek stop-market dolum fiyatı ve tetik anındaki emir defteri (NL için belirleyici)
- Yeni listelemelerde pozisyon üst sınırı / kaldıraç dilimleri
- İşlem durdurma
- Delist duyurusu zamanı
- 2025-06 öncesi spread

## Düzeltmeler ve notlar
- İlk koşuda (13:51 UTC) emir defteri penceresi yanlıştı: saat başı ilk olayın zamanından alınıyordu (23:59:59.9 → bir önceki saat), 459 örnekten
  152'si işlenebildi. Düzeltildi (saat dosya yolundan), ikinci koşuda 446 işlendi. Defterdeki ilk 3 `gaps_v1` satırı (13:51) bu yüzden geçersiz;
  geçerli olanlar ikinci koşunun satırları.
- `full_depth_seen_1k` özet alanı ikinci koşuda tip hatasıyla yanlış yazıldı (0.007); CSV'den yeniden hesaplanıp JSON'da düzeltildi (1.0), kod düzeltildi.
- Dakikalık stop incelemesi planda yoktu (posthoc); plan ölçütü saatlik sınırdır ve hüküm ona göre verildi.
