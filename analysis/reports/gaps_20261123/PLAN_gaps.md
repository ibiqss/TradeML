# Paper öncesi eksik kapatma — XSM_7D_K4_FULLU ve NL_D10_H28 — ön kayıt (2026-11-23)

Bu çalışma yeni varyant aramaz. İki **donmuş** kural yeniden ölçülür:
- `XSM_7D_K4_FULLU` (`tools/xsm_full_universe.py`, 669 coin, Pazar 00:00, K=4, taker 5 bps)
- `NL_D10_H28` sabit miktar muhasebesiyle (`tools/new_listing_fixedqty.py`, commit 2279d09d)

Önceki görülmüş bilgi: iki kuralın günlük sonuçları, antibleed (stop / tavan / ters oynaklık varyantları RED; SOL / ETH hedge betimleyici,
DATA_SEEN), regime_throttle (RED), canlı profil uzun dönem simülasyonu (`b6a78d03`). Bunlar tekrar test edilmez.
Emir defteri: yalnız bir dosya (DMCUSDT 2025-07-04 00 saat) şema için açıldı.

## A. Yeni veri gerektirmeyenler
- **A1 çakışma:** XSM'nin long ve NL'in short tuttuğu aynı coin-gün sayısı ve bu günlerin iki bacağa PnL payı (ve aynı yönde yığılma: XSM short + NL short).
- **A2 lot / sermaye:** 300 / 1 000 / 3 000 / 10 000 USD sermayede, ağırlıklar G 1.0 / XSM 0.5 / NL 0.3. Alt coin minimum emri 5 USD, BTCUSDT 100 USD
  (exchangeInfo buradan erişilemiyor; bu değerler canlıda doğrulanacak, adım yuvarlaması yok). Bir bacağın notional'ı minimumun altındaysa o bacak
  açılmaz (NL'de iki bacak birden). Rapor: açılabilen işlem payı, Sharpe, toplam.
- **A3 paper ağırlıkları (karar, test değil):** `G + 0.5 × XSM + 0.3 × NL`. Ağırlık araştırması yapılmaz.
- **A4 NL kontrol sağlamlığı:** kontrol havuzu çıkışa kadar yaşama şartı olmadan (delist olan kontrol coini de olayla aynı delist cezasıyla), sabit miktar.
  Tek koşu.

## B. Saatlik mumlar (Vision 1h, yalnız pozisyon tutulan aylar)
- **B1 NL kötümser stop dolumu:** stop günü, yükseği stop seviyesini ilk aşan saat bulunur; coin bacağı o saatin **yükseğinden**
  (stop seviyesinden kötüyse) kapanır, BTC bacağı o saatin kapanışından. Boşluklu açılış kuralı aynı. Tam kapı (evaluate_series + kontrol) yeniden koşar.
- **B2 hesap düzeyi gün içi düşüş:** üçlünün (A3 ağırlıkları) saatlik piyasa değeri; en kötü gün içi düşüş, günlük kapanış düşüşüne göre farkı,
  ortalama / en yüksek brüt pozisyon. Cross-margin'de 1x / 2x / 3x hesap kaldıraçlarında gün içi en düşük özsermaye / bakım teminatı oranı
  (bakım teminatı brüt notional'ın %2'si varsayımı).
- **B3 XSM gün içi:** tutulan coinlerde en kötü tek saatlik ve tek günlük gün içi bacak hareketi; yalnız ölçüm (stop / tavan zaten RED).

## C. Emir defteri (cryptohftdata, 2025-06-28 → 2026-10-14)
- Örneklem (sabit, tohum 20261123): tüm NL_D10_H28 girişleri bu pencerede + rastgele 100 NL çıkışı + rastgele 200 XSM rebalance emri (coin-gün).
  BTC hedge bacağı ölçülmez (BTC spread'i ihmal edilebilir).
- Ölçüm: o günün 00 saat dosyası; ilk 60 saniyenin güncellemeleriyle kurulan kitapta 00:01:00 anındaki en iyi alış / satış → yarım spread; kitapta
  görülen seviyelerle 100 / 1 000 USD piyasa emrinin orta fiyata göre maliyeti (görülmeyen seviye yok sayılır → alt sınır). Dosya yoksa örnek düşer, sayılır.
- Sonuç: coin başına ölçülen taraf maliyeti (yarım spread + etki + taker 5 bps) medyanı; XSM ve NL donmuş kurallar bu maliyetle (2025-06+ için ölçülen,
  öncesi için hacim dilimine göre aynı medyan) yeniden koşar.

## Paper'dan düşürme ölçütleri (önceden yazılı)
Bir bacak paper'a **girmez** eğer:
- NL: A4'te ya da B1'de kontrol P > 0.10, ya da evaluate p > 0.10, ya da half1 / half2 / test toplamlarından biri < 0; C'deki ölçülen maliyetle Sharpe < 0.5.
- XSM: C'deki ölçülen maliyetle Sharpe < 0.75 ya da test toplamı < 0.
- Üçlü: B2'de 2x hesap kaldıracında gün içi özsermaye bakım teminatının 3 katının altına bir kez bile inerse, paper 1x ile başlar (düşürme değil, ölçek).
Geçen bacaklar A3 ağırlıklarıyla paper'a girer; kurallar değişmez.

## Geçmişten ölçülemeyenler (paper kaydedicinin alanları)
2025-06 öncesi spread, yeni listelemelerde pozisyon üst sınırı ve kaldıraç dilimleri, işlem durdurma, delist duyurusu zamanı, gerçek dolum fiyatı.

## Araç ve çıktı
`tools/gaps_study.py` (+ `tests/test_gaps_study.py`), saatlik indirici `tools/hourly_klines_download.py` (taban adres ayarlanabilir),
emir defteri `tools/fetch_cryptohftdata.py` (mevcut). Çıktı `RESULTS_gaps.md`, `raw/`. Defter: yalnız B1 / C yeniden koşuları, `posthoc: true`,
`family: gaps_v1` (karar ölçütü yukarıda; yeni aday değil).
