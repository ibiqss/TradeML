# CROWD canlı — pozisyon ne zaman kapanır? (2026-11-21)

Kodla satır satır doğrulandı: `tools/crowd_live.py` (sunucuda kurulu sürüm, `deploy/deployments.jsonl`). Canlı ayar
(`/etc/tradebot/crowd_live.env`): mod live, bacak **G**, yalnız **SOL**, SCALE 1.5, kaldıraç 1, sermaye üst sınırı 20 USD, kill 0.35.

Kâr hedefi, iz süren stop, kısmi kâr al ve "kâr al + yeniden gir" yoktur: hepsi test edildi ve tutmaktan kötü çıktı
(`analysis/reports/f1_lock_add_20261116`, `f1_partial_tp_20261117`, 2026-11-21 keşif hesabı).

## 1. Normal yol: her gün 00:00 UTC kararı (TR 03:00)

Karar paper kaydedicisinden gelir (`decisions.jsonl`: z24, 200 günlük rejim, `CROWD_MA200`). Hedef ağırlık
`w = CROWD_MA200 / 3 × DVT çarpanı × 1.5` (`new_day`, satır ~614); G'de |z24| < 0.75 ise `w = 0` (satır 615).

| durum | sonuç |
|---|---|
| \|z24\| < 0.75 | hedef 0 → pozisyon kapanır |
| z24 ters tarafa geçti (≤ −0.75 iken short) | önce reduceOnly ile kapat, sonra ters yönü aç (satır 710) |
| z24 aynı tarafta ≥ 0.75 | tutulur; boyut hedefe göre düzeltilir (aşağıdaki minimum kuralıyla) |
| fiyat 200 günlük ortalamanın ters tarafına geçti | sinyal **yarım boyut** (`CROWD_MA200` = ±0.5) |

Emir: 00:00–01:00 arası post-only limit (karar fiyatı ya da daha iyisi); dolmazsa 01:00'den sonra MARKET; giriş penceresi 02:00'de kapanır.
Gün içinde sinyal çıkışı yoktur: karar günde bir kez verilir.

### Minimum emir kuralı (Binance SOL: en az 5 USD, adım 0.01 SOL)
- **Hedefin kendisi** 5 USD'nin altındaysa hedef 0 olur → pozisyon kapanır (`MIN_NOTIONAL`, satır 624).
- **Büyütme** farkı 5 USD'nin altındaysa emir gitmez (`SKIP_MIN_NOTIONAL`, satır 712). Örnek 2026-11-21: hedef −0.16, tutulan −0.14,
  fark 0.02 SOL ≈ 1.4 USD → atlandı.
- **Küçültme ve kapatma** her büyüklükte yapılır (reduceOnly, minimum kuralı yok).

### Yarım boyut hesabı (2026-11-21 değerleriyle)
Tam sinyal: 0.333 × 1.138 × 1.5 = 0.569 → 20 × 0.569 × 0.97 = 11.0 USD → 0.16 SOL.
Yarım sinyal: 0.25 × çarpan × 20 × 0.97 = 4.85 × çarpan USD, aşağı yuvarlanır.
- Çarpan 1.14 iken 5.52 USD → 0.08 SOL (≥ 5 USD) → **pozisyon yarıya iner, kapanmaz.**
- Çarpan ~1.05'in altına inerse yarım hedef 5 USD'nin altında kalır → **pozisyon kapanır.**
SOL short için yarım boyut, fiyat 200 günlük ortalamanın (~88.6, 2026-11-20) üstüne çıkınca başlar.

## 2. Felaket stopu (borsada bekleyen emir)
STOP_MARKET closePosition, mark fiyatına göre, **karar fiyatı ± 4 × σ** (σ = son 60 günlük günlük getirilerin std'si; satır 12, 916).
2026-11-21: 68.82 × (1 + 4 × 0.0272) = **76.32** (≈ %10.9). Her gün yeniden kurulur. Tetiklenirse coin bir sonraki karara kadar düz kalır.
σ yoksa %15 yedek stop.

## 3. Kill-switch
Hesap değeri **zirvenin** %35 altına inerse (`equity <= peak × 0.65`) her şey kapatılır, açık emirler iptal edilir ve kalıcı olarak düz kalır
(yeniden açmak operatörün işi). 2026-11-21: zirve 23.82 → eşik ≈ 15.48 USD. Para çekmek de bunu tetikler (toplam bakiyeye bakar).

## 4. Veri yoksa kapat (fail closed)
- Paper kararı eksik / geç / bozuksa o gün emir yok; 02:00 UTC'den sonra açık pozisyon kapatılır.
- G'nin DVT çarpanı (`legs/legs.json`) o gün yoksa plan kurulmaz; 02:00'de aynı şekilde kapatılır.

## 5. Dışarıdan kapanma
Pozisyon Binance uygulamasından, stoptan ya da tasfiyeyle kapanırsa bot bunu bildirir ve coin bir sonraki karara kadar düz kalır.

## Canlı kayıt denetimi (2026-11-16 → 11-21, `crowd_live/events.jsonl` + paper `decisions.jsonl`)
Her gün SOL z24 1.47–1.94, rejim −1 → tam short; kural gereği hiçbir gün çıkış yok. Kayıtlar kurallarla uyumlu:
- 11-16 (bacak F, 1/3): limit dolmadı → 01:02 MARKET −0.09; stop 72.71 × (1 + 4 × 0.0314) = 81.86. 17:02 pozisyon dışarıdan (kullanıcı, elle)
  kapandı → `STOPPED`, ertesi karara kadar düz (madde 5).
- 11-17 (G, ×1.5): limit 00:13'te doldu −0.14; stop 80.44. 11-18 / 19 / 20: tut, stop her gün yenilendi (83.65 / 81.94 / 81.39).
- 11-21: hedef −0.16, büyütme 0.02 SOL < 5 USD → `SKIP_MIN_NOTIONAL`; stop 76.32.
- Zararsız gürültü: 11-16 `-4168` (Multi-Assets hesapta isolated olmuyor, cross kullanılıyor), 11-18 `-4067` (açık stop emri varken pozisyon
  modu ayarı denenmiş; pozisyon etkilenmedi).
- Sinyal kaynaklı kapanış (|z24| < 0.75) canlıda henüz hiç olmadı. Aynı kod yolu kuru filoda çalıştı: reduceOnly limit kapanışlar
  (11-12, 11-16, 11-18, 11-21) ve dolmayan limitte 01:04 reduceOnly MARKET (11-18 ETH).

## Uzun geçmiş simülasyonu (2022-03 → 2026-10-14, SOL, keşif hesabı, 2026-11-21)
Daha önce test edilenler: yarım boyut (araştırma defterinde hep vardı) ve 4σ stop (200 $, üç coin: Sharpe −0.01, `small_capital_20261109`).
Canlının bugünkü ayarları (yalnız SOL, G × 1.5, 20 $ üst sınır, aşağı yuvarlama, 5 $ minimum, küçük büyütmeyi atlama, kill %35) ilk kez
simüle edildi; saatlik kapanışlar, her dolum 4.5 bps, fonlama dahil. Başlangıç 20 USD:

| ayar | son değer | toplam | DD | Sharpe | not |
|---|---|---|---|---|---|
| ideal G SOL (yuvarlama / minimum / üst sınır yok, bileşik) | 131.6 | +558 % | −28.2 % | 1.50 | stop 1 |
| canlı kuralları, üst sınır yok (bileşik) | 107.6 | +438 % | −27.9 % | 1.49 | 108 gün minimum altı → düz |
| **canlı kuralları (20 $ üst sınır)** | **55.5** | **+177 %** | **−13.6 %** | **1.59** | 304 gün minimum altı → düz, 179 büyütme atlandı |

- Kill-switch hiç tetiklenmedi; stop canlı ayarında hiç tetiklenmedi (idealde 1 kez). Stopsuz da sonuç aynı.
- Yarım sinyal günlerinin (473) 304'ünde 20 $ hesapta hedef 5 $'ın altında kalıyor → pozisyon yok.
- Getiri farkının büyük kısmı 20 $ üst sınırdan (hesap büyüse de pozisyon ~11 $'da kalıyor, bileşik yok); Sharpe değişmiyor.
Betik: oturum geçici klasörü `live_rules_sim.py` (repoya alınmadı).

## H (DXG) üzerinde çıkış kuralları (üç coin, üst sınır yok, bileşik; keşif hesabı 2026-11-21)
Saatlik kapanışlar, her dolum 4.5 bps, fonlama dahil (taban +3135 %, defter tabanı maker ücretle +3433 %).

| ayar | toplam | DD | Sharpe | en kötü gün / ay | tetiklenme |
|---|---|---|---|---|---|
| H tabanı | +3135 % | −18.6 % | 2.11 | −8.6 % / −8.5 % | — |
| H + 4σ stop | +3119 % | −18.3 % | 2.10 | −8.3 % / −8.3 % | stop 7 kez |
| H + kill %35 (kalıcı ya da 30 gün ara) | +3135 % | −18.6 % | 2.11 | aynı | hiç |
| H + stop + kill (canlı kuralları) | +3119 % | −18.3 % | 2.10 | −8.3 % / −8.3 % | stop 7, kill 0 |

Stop 4.5 yılda 7 kez çalıştı: getiriden 16 puan (taban getirinin ~%0.5'i) aldı, DD'yi 0.3 puan, en kötü günü 0.3 puan iyileştirdi. Kill eşiğine
(zirveden −%35) en kötü düşüş (−%18.6) hiç yaklaşmadı. İkisi de sigorta: geçmişte maliyetleri ve faydaları küçük.
Betik: oturum geçici klasörü `h_exit_sim.py`.
