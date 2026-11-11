# Koşullu opsiyon alımı — sonuç (2026-11-11)

Plan: [PLAN_long_straddle.md](PLAN_long_straddle.md) (commit 1f50e1c5, sonuçlardan önce). Araç `tools/long_straddle.py` (commit 906741d0), ham `raw/long_straddle_v1.json`, işlemler `raw/trades.csv`, gün tablosu `raw/days.csv`. BTC ve ETH, 2022-03 → 2026-10, 1688 karar günü / coin; fiyatı ya da uzlaşması olmayan gün 1 (BTC) ve 3 (ETH).

## Karar: 0/5, hepsi RED

| | LS_IMPULSE | LS_FUNDING | LS_VOLUME | LS_TWO | LS_CHEAP |
|---|---|---|---|---|---|
| İşlem (hafta) | 369 (180) | 281 (130) | 310 (155) | 269 (146) | 292 (140) |
| Prim / ödeme / maliyet, % notional | 4.15 / 4.35 / 0.20 | 3.76 / 4.05 / 0.19 | 4.48 / 4.50 / 0.21 | 4.39 / 4.49 / 0.21 | 3.17 / 3.00 / 0.17 |
| Ortalama / medyan net, % notional | +0.002 / −1.08 | +0.109 / −0.89 | −0.192 / −1.18 | −0.103 / −1.15 | −0.334 / −1.02 |
| Kazanma | %36 | %40 | %34 | %37 | %33 |
| Haftalık t (p) | 0.01 (0.50) | 0.35 (0.36) | −0.63 (0.74) | −0.33 (0.63) | −1.53 (0.94) |
| Aynı ay rastgele, % (p) | −0.306 (0.06) | −0.228 (0.07) | −0.204 (0.48) | −0.232 (0.30) | −0.363 (0.44) |
| half1 / half2 / test, % | +0.32 / −0.40 / +0.38 | −0.05 / +0.36 / −0.02 | −0.24 / −0.34 / +0.32 | +0.00 / −0.29 / +0.15 | −0.61 / −0.18 / −0.26 |
| BTC / ETH, % | −0.08 / +0.09 | −0.11 / +0.33 | −0.30 / −0.08 | −0.16 / −0.04 | −0.72 / +0.06 |
| Spread stresi (%6), % | −0.123 | −0.004 | −0.326 | −0.235 | −0.429 |
| En iyi 5 çıkınca, % | −0.306 | −0.271 | −0.542 | −0.457 | −0.617 |
| Ödenen prime göre toplam getiri | %0.0 | +%2.8 | −%4.1 | −%2.2 | −%10.0 |
| Çarpıklık | 2.39 | 2.91 | 2.66 | 2.41 | 3.06 |
| F1 korelasyonu (haftalık) | 0.38 | 0.31 | 0.32 | 0.26 | 0.16 |

Koşulsuz (her gün, 3372 coin-gün): prim %4.19, ödeme %3.90, maliyet %0.20, ortalama net **−%0.49**, kazanma %33. Satış çalışmasındaki primle uyumlu.

## Okuma

- **Koşullar hareketi biliyor, opsiyon piyasası da biliyor.** Şok günlerinde ortalama ödeme %4.34 (diğer günler %3.80), ama prim de %4.47 (diğer günler %4.12). Yüksek hacimde aynı: ödeme %4.53, prim %4.86. Bilgi fiyatın içinde.
- **Şok ve funding rastgele girişten biraz iyi** (yaklaşık +0.3 puan, p 0.06 / 0.07): koşulsuz alımın −%0.49'luk kaybını sıfıra yaklaştırıyor, ama sıfırın üstüne çıkarmıyor. Dönemler ve coinler tutarsız, stres altında negatif, en iyi 5 işlem çıkınca negatif.
- **Ucuz opsiyon (LS_CHEAP) en kötüsü.** IV gerçekleşen oynaklığa göre düşükken alınan opsiyon daha çok kaybediyor: ödeme %3.00, prim %3.17. Piyasa sakin dönemi doğru fiyatlıyor.
- **F1'den bağımsız değil** (haftalık korelasyon 0.26–0.38): ikisi de büyük hareketten kazanıyor.

## Yan bulgu (karara girmedi)
Pencere içindeki gerçek alıcı işlemlerinde fiyatın mark üstündeki payı (medyan): BTC %0.03–0.46, ETH %0.24–0.89 (yıllara göre). Planın varsayımı %3'tü. Bu, işlem **gerçekleşen** anların farkıdır (fark dar olduğunda işlem olur; blok ve kombo işlemler dahil), bu yüzden gerçek alış-satış farkının alt sınırıdır. Yine de %3 varsayımı Deribit için muhtemelen yüksektir. Maliyet %0.5 alınsaydı LS_FUNDING yaklaşık +%0.21, LS_IMPULSE +%0.10 olurdu; ikisi de anlamlı değil (t < 1) ve bu hesap sonuçtan sonra yapıldı.

## Sınırlar
- Strike sentetik (S0); gerçek strike aralıklıdır. IV, ±%5 bandındaki işlemlerin medyanıdır (gülümseme nedeniyle tam ATM'den biraz yüksek olabilir; alıcı için temkinli yön).
- Fiyat Deribit; küçük hesabın işlem yapabileceği Bybit / Binance'te fark ölçülmedi.
- Vade çoğunlukla 2.3 ya da 3.3 gün; 72 saatlik tarama ufkuyla tam aynı değil.
