# Yeni Perp Listeleme Short'u — Sonuç (2026-11-23)

Plan: [PLAN_new_listing.md](PLAN_new_listing.md) (commit `e56b7e8a`, veri ve sonuçlardan önce yazıldı). Araç: `tools/new_listing_study.py`. Veri: `data/snapshots/listings_20261122/` (672 Binance USD-M perp + BTCUSDT, delist dahil, SHA-256 manifestli). Dönem: `2022-03-01 → 2026-10-14`. Maliyet: coin bacağı `15 bps/taraf` (taker 5 + 10 bps yeni coin kayması), BTC `5 bps/taraf`, gerçek funding uzlaşmaları, `%50` stop, `100 bps` delist cezası. Deneme defteri: 3 satır (`NL_D3_H14`, `NL_D3_H28`, `NL_D10_H28`).

## Karar: 1 / 3 geçti — `NL_D10_H28` **PAPER-İZLEME** (`NL_D3_H14` ve `NL_D3_H28` RED)

| Varyant | Olay | Sharpe | `half1 / half2 / test` (%) | Toplam / DD | `p` / BH `q` | Olay ort. / Kontrol ort. / **Fark (bps)** | Kontrol `P(fark≤0)` | Karar |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `NL_D3_H14` | 506 | `0.53` | `+15.7 / +131.5 / -18.6` | `+91.3% / -65.7%` | `0.114 / 0.114` | `+242.9 / +112.1 / +130.8` | `0.316` | **RED** |
| `NL_D3_H28` | 506 | `0.65` | `+42.7 / +150.5 / -18.1` | `+159.2% / -70.3%` | `0.056 / 0.083` | `+446.2 / +246.8 / +199.4` | `0.298` | **RED** |
| **`NL_D10_H28`** | **461** | **`1.03`** | **`+73.2 / +149.4 / +34.1`** | **`+566.7% / -54.3%`** | **`0.005 / 0.015`** | **`+623.8 / +253.6 / +370.2`** | **`0.055`** | **PAPER-İZLEME** |

## `NL_D10_H28` Ayrıntıları
- **Neden `D=10` kazandı, `D=3` kaybetti?** Listelemeden sonraki ilk haftada sert short squeeze'ler yaşanıyor (`D=3` test döneminde `-18%`). 10. günden sonra girmek ilk squeeze dalgasını atlayıp arz/airdrop/kilit açılımı erimesini yakalıyor (`hit = %60.5`, medyan işlem **`+1,122.3 bps`**).
- **Yıllara göre olay ve olgun-altcoin kontrolü (bps):**
  - `2022` (`n=13`): olay `+1,317.1` vs kontrol `-125.4` (**fark `+1,442.5`**)
  - `2023` (`n=81`): olay `+694.0` vs kontrol `+104.9` (**fark `+589.1`**)
  - `2024` (`n=117`): olay `+534.4` vs kontrol `+61.1` (**fark `+473.3`**)
  - `2025` (`n=210`): olay `+707.6` vs kontrol `+493.2` (**fark `+214.4`**)
  - `2026` (`n=40`): olay `+78.1` vs kontrol `-16.3` (**fark `+94.4`**)
  - **5 takvim yılının 5'inde de** hem mutlak olarak pozitif hem de rastgele olgun altcoin kontrolünün üstünde.
- **Çıkış ve funding:** `333` zaman çıkışı, `128` (`%27.8`) stop çıkışı. Ortalama coin funding katkısı `-22.1 bps/olay` (hafif maliyet, ana getiri fiyat farkından). Ortalama eşzamanlı açık pozisyon `7.1` (max `25`, günlerin `%23.2`'sinde `n > 10` tavanı devreye girdi).
- **Temiz evren doğrulaması (en iyi / en kötü 5):**
  - En iyi 5: `ZEREBROUSDT (+149.8%)`, `ALCHUSDT (+148.8%)`, `GPSUSDT (+132.7%)`, `USUALUSDT (+123.4%)`, `MUBARAKUSDT (+116.8%)`
  - En kötü 5 (hepsi gap stop): `XPINUSDT (-104.0%)`, `LABUSDT (-98.7%)`, `TRUSTUSDT (-86.6%)`, `BTWUSDT (-78.3%)`, `TRUTHUSDT (-76.5%)`
  - Yeniden listelenmiş/isim değiştirmiş hatalı sembol kirliliği yok (`9` isim değişimi, `1` yeniden listeleme, `68` düşük likidite, `1` funding eksik elendi).

## Rejim ve Portföy Sinerjisi (`F1`, `G`, `XSM_669`)
- **Tam kör nokta dolgusu:** `research_eval` rejim kırılımında `NL_D10_H28` en yüksek Sharpe'ı **F1'in en uyuşuk olduğu sakin/yatay rejimlerde** üretiyor: `RANGE/LOVOL` Sharpe **`+2.35`**, `TREND_STRENGTH=LOW` Sharpe **`+2.34`**, `RV=LOW` Sharpe **`+1.97`**, `UP/LOVOL` Sharpe **`+1.88`**.
- **Bağımsızlık (2022-03 → 2026-10):** Korelasyon `F1 = +0.01`, `G = +0.01`, `H = -0.003`, `XSM_669 = +0.039`. `research_eval` standart portföy katkısı: seçim/test `1.92 / 1.41 → 2.29 / 1.65` (**`+0.348` Sharpe, `P = 0.075`**), etkin bağımsız bahis `2.78 → 3.68`.
- **Üçlü sinerji (betimleyici ağırlıklar, tam boy `G` / `H` üstüne):**
  - `G`: Sharpe `1.93`, DD `-26.4%`, su altı `341g`, pozitif ay `%67.9`, ex20 `+174%` (`Sh20 0.94`)
  - **`G + 0.5×XSM + 0.3×NL`:** Sharpe **`2.51`** (`2.45 / 2.23 / 3.13`, `P = 0.046`), DD **`-22.1%`**, su altı **`99g`**, pozitif ay **`%78.6`**, ex20 **`+2,279%`** (`Sh20 1.77`)
  - **`H + 0.5×XSM + 0.3×NL`:** Sharpe **`2.68`** (`2.52 / 2.51 / 3.23`, `P = 0.037`), DD `-22.6%`, pozitif ay **`%73.2`**, ex20 **`+3,244%`** (`Sh20 1.92`)

## Uyarılar ve Sermaye Sınırı
- **Tek başına derin DD (`-54.3%`) ve negatif çarpıklık (`-0.21`) + gap stop riski:** 128 stop'un en kötüleri tek günde `%50` stopu boşlukla geçerek `-76%..-104%` zarar yazdı. Bu yüzden tek başına değil, küçük ağırlıkta (`0.25–0.35×`) portföy bacağı olarak uygundur.
- **2026 yavaşlaması:** 2026'da 40 olayda ortalama `+78 bps` (2022–25 ortalaması `+534..+1,317 bps`); yeni listeleme priminin daralıp daralmadığı **paper ileri izlemede** görülecek.
- **Küçük sermaye kısıtı:** BTCUSDT minimum emri (~$50–100) nedeniyle 10 slotlu BTC-hedged kural ancak **~$1,000+ sermayede** tam uygulanabilir (küçük sermayede `ETH/SOL` hedge alternatifi ayrı bir ön-kayıtlı plan gerektirir).

## Ek: sabit miktar muhasebesi ile sağlamlık kontrolü (2026-11-23, posthoc betimleyici — hüküm değişmez)

Kayıtlı araç her pozisyonu **günlük sabit ağırlığa yeniden dengelenen** short olarak hesaplıyor (planın "Σ ağırlık × günlük getiri" tanımı).
Gerçek işlemde sabit miktar tutulur: stop'ta coin zararı ~%50'de durur (boşluk hariç), kazanç en fazla %100'dür. Yukarıdaki −%76…−%104'lük
"gap stop" zararları bu muhasebeden geliyor (örn. XPIN önce düşüp sonra stop seviyesine yükseldi; düşük tabandan hesaplanan günlük getiriler
toplandı). Aynı olaylar, kontrol çekilişleri ve kapı sabit miktarla yeniden hesaplandı: `tools/new_listing_fixedqty.py`, ham `raw/robust_fixed_qty.json`.

| varyant | Sharpe | toplam / DD | p | half1 / half2 / test (%) | olay / kontrol / fark (bps) | kontrol P | en kötü olay |
|---|---|---|---|---|---|---|---|
| NL_D3_H14 | 0.71 | +172 % / −50.7 % | 0.052 | +22.4 / +128.1 / **−2.7** | +279 / +122 / +157 | 0.262 | −79 % |
| NL_D3_H28 | 0.84 | +282 % / −52.8 % | 0.017 | +55.1 / +140.3 / **−6.8** | +450 / +268 / +182 | 0.286 | −79 % |
| **NL_D10_H28** | **1.18** | **+653 % / −46.6 %** | **0.003** | +86.5 / +144.5 / +19.5 | +611 / +284 / **+327** | **0.085** | −71 % |

NL_D10_H28 yıllara göre (sabit miktar, olay / kontrol bps): 2022 +1397 / −53 · 2023 +890 / +135 · 2024 +588 / +65 · **2025 +585 / +538** ·
**2026 −7 / −1** (n = 40).

Okuma:
- Hüküm sabit miktarda da ayakta: D10_H28 tüm kapıları geçiyor (kontrol P 0.085 ≤ 0.10, ama sınıra yakın). D3 varyantları yine RED.
- **Olaya özgü fark 2022–24'te.** 2025'te yeni coinler olgun altcoinlerle aynı hızda eriyor (fark ~+47 bps); 2026'da fark sıfır. Yukarıdaki
  "5 yılın 5'inde kontrolün üstünde" ifadesi günlük dengeleme muhasebesine ait; sabit miktarda 2026'da fark yok.
  Yani son 2 yılda kazancın büyük kısmı "yeni listeleme" değil, "altcoin short + BTC long" genel etkisi — XSM ile aynı kaynağa yakın.
- Yukarıdaki portföy ağırlıkları (`G + 0.5×XSM + 0.3×NL`, `H + …`) sonuçlar görüldükten sonra seçildi: posthoc, karar kanıtı değil.
- Defter satırları `commit bf6e511a, tool_dirty false` diyor ama araç o commit'te yoktu (izlenmiyordu); araç bu commit ile eklendi.
- Paper'a girerse kural sabit miktar muhasebesiyle izlenmeli (gerçek işlem böyle).
