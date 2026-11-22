# Yeni perp listeleme short'u — ön kayıt (2026-11-22, sonuçlardan önce)

Durum: veri indirilmeden ve hiçbir getiri görülmeden yazıldı. Görülen tek şey listeleme sayıları (yıl başına: 2022 23, 2023 99, 2024 130,
2025 244, 2026 48; `universe_20261015/daily_quote_volume.parquet` ilk geçerli gün). Repoda bu aileden önceki deneme yok.

## Mekanizma
Binance USD-M'de yeni listelenen coinler ilgi / hype ile pahalı başlar; dolaşım düşük, FDV yüksek, ardından kilit açılımı ve airdrop satışı gelir.
Beklenti: listelemeden sonraki haftalarda coin BTC'ye göre geride kalır. Bu "altcoinler BTC'ye göre eriyor" genel etkisinden **fazla** olmalı;
bu yüzden karar kontrol grubuna karşı verilir (aşağıda).

## Evren ve olay
- Evren: `data/snapshots/universe_20261015` içindeki 672 Binance USD-M USDT perp (Vision arşivi, delist dahil; exchangeInfo `COIN`, stablecoin /
  endeks / BTC / ETH / SOL hariç). Liste sabit, genişletilmez.
- Listeleme günü L: yeni indirilen Vision 1d mumlarında sembolün ilk mumunun tarihi.
- **Tekrar listeleme / isim değişikliği hariç:** (a) baştaki rakam öneki (`1000`, `1000000`, `1M`) atılmış taban adı L'den önce başka bir sembolde
  varsa; (b) şu bilinen isim değişiklikleri / taşımalar: POL (MATIC), S (FTM), RENDER (RNDR), 1000BTTC (BTT), VIC (TOMO), T (KEEP / NU), G (GAL),
  A (EOS), LUNA2 (LUNA), 1000LUNC (LUNA). Liste sonradan genişletilmez; kalan hatalı etiketler gürültü sayılır ve betimleyici listede gösterilir.
- Olay penceresi: giriş günü ≥ `rc.SEL0` (2022-03-01) ve çıkış günü ≤ `rc.END` (2026-10-14). Tutma bitmeden veri biterse (delist) olay kalır, aşağıdaki
  delist kuralı uygulanır.
- Likidite: girişten önceki tamamlanmış gün (L+D−1) quote hacmi ≥ 10 M USD; değilse olay alınmaz.

## Kural (sabit)
- Giriş: L+D gününün 00:00 UTC açılışı. Coin **short**, aynı notional **BTC long** (oran 1.0 sabit; yeni coinde beta ölçülemez).
- Çıkış: L+D+H gününün açılışı.
- Stop: tutma boyunca bir günün yükseği ≥ giriş × 1.5 ise iki bacak birden kapanır; fiyat = max(giriş × 1.5, o günün açılışı) (boşluklu açılışta kötü
  fiyat). BTC bacağı aynı günün kapanışından kapanır.
- Delist: coin verisi tutma bitmeden biterse son mevcut kapanışta çıkılır, coin bacağına ek 100 bps ceza.
- Varyantlar (aile, BH q birlikte): **NL_D3_H14** (D=3, H=14), **NL_D3_H28** (D=3, H=28), **NL_D10_H28** (D=10, H=28). Başka varyant yok.

## Portföy ve maliyet
- Olay başına hedef ağırlık 0.10 (coin bacağı; BTC bacağı aynı). Açık olay sayısı n > 10 olduğunda her olayın ağırlığı 1/n; toplam coin bacağı ≤ 1.0.
  Günlük ağırlık değişimi de maliyet öder.
- Maliyet: coin bacağı taraf başına taker 5 bps + 10 bps ek kayma (yeni coin spread'i) = 15 bps; BTC bacağı 5 bps (`REAL_USDT_BNB` taker_side).
- Funding: gerçek uzlaşmalar (Vision `fundingRate` aylık arşivi; yeni coinlerde 4 s / 1 s aralığı olduğu gibi). Short coin pozitif funding alır,
  BTC long BTC funding'i öder. Funding verisi olmayan olay **dışarıda kalır** ve sayısı raporlanır (sıfır ile doldurulmaz).
- Günlük net = Σ ağırlık × (−coin getirisi + BTC getirisi) − maliyet + funding, 00:00 → 00:00 UTC günleri.

## Kontrol (karar için zorunlu)
Her olay için aynı giriş gününde rastgele bir **olgun altcoin**: aynı evrenden, ilk mumu girişten ≥ 365 gün önce, önceki gün hacmi ≥ 10 M USD, çıkış
gününe kadar verisi olan. Aynı kural (short + BTC long, aynı D / H, stop, maliyet, funding). Olay başına 200 çekiliş ortalaması.
İstatistik: olaylar üzerinde ortalama (olay − kontrol) net getirisi; takvim ayına göre blok bootstrap (2000) ile tek yönlü P(fark ≤ 0).

## Karar
Değerlendirme `research_eval.Ctx.evaluate_series` (günlük net, gerçek dönemler, portföy katkısı, deftere yazım). Bu bir short-only kural olduğu için
`evaluate_series`'in rastgele giriş kontrolü yok; yukarıdaki kontrol ek kapı olarak uygulanır.
- **PAPER-İZLEME:** evaluate p ≤ 0.10, aile içi BH q ≤ 0.20, half1 / half2 / test toplamları ≥ 0, işlem sayısı ≥ kapının alt sınırı, **kontrol farkı
  P ≤ 0.10**, kaynak F1 / COIL ile aynı değil.
- **RED:** biri sağlanmazsa. Önceden kayıtlı bir aile kuralı olmadığı için KABUL çıkmaz.

## Betimleyici (karara girmez)
- Yıllara göre olay sayısı ve ortalama; stop sayısı; funding katkısı; kontrol grubunun kendi getirisi.
- En iyi / en kötü 15 olay (yanlış etiketlenmiş listeleme var mı diye elle bakış).
- F1, G ve `binance_single_venue_20261122` XSM bacaklarıyla korelasyon; G ile G + NL tam boyut karşılaştırması.
- Küçük sermaye: BTC hedge bacağının minimum notional'ı ~100 USD (BTCUSDT); 10 slotla hedge'li kural ancak ~1 000 USD üstünde uygulanabilir.
  20–200 USD'de hedge'siz bir varyant **bu planda yok**; sonuçlara bakıldıktan sonra eklenirse posthoc etiketlenir.

## Araç ve veri
- İndirme: `tools/new_listing_data.py` → `data/snapshots/listings_20261122/` (1d OHLCV + funding, 672 sembol, S3 aynası, sha256 manifest).
- Çalışma: `tools/new_listing_study.py`, test `tests/test_new_listing_study.py` (nedensellik: giriş fiyatı ve likidite yalnız L+D'den önce bilinen veriden;
  stop / çıkış mekaniği sentetik veriyle).
- Çıktı: `RESULTS_new_listing.md`, `raw/new_listing.json`, `raw/new_listing_events.csv`, deneme defteri satırları NL_D3_H14 / NL_D3_H28 / NL_D10_H28.
