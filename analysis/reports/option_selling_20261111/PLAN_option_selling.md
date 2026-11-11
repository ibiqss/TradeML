# Plan — haftalık opsiyon satışı (2026-11-11; sonuçlardan önce yazıldı)

**Soru.** BTC / ETH haftalık opsiyonlarını satmak, maliyet sonrası bağımsız bir getiri kaynağı mı?

**Mekanizma.** Volatilite risk primi: alıcılar korunma ve kaldıraçlı kazanç için ima edilen oynaklığı gerçekleşenden yüksek öder; satıcı bu primi taşıdığı kuyruk riskinin karşılığı olarak alır. Karakteri bilinir: sık küçük kazanç, seyrek büyük kayıp. Negatif çarpıklık eleme nedeni değildir ama ayrıca raporlanır.

**Görülen.** Deribit opsiyon *akışı* (0/14 + 0/5) ve dealer gamma (0/3) denendi; opsiyon *satışı* hiç simüle edilmedi. Son 11 ay bağımsız değildir.

**Uygulanabilirlik notu.** Deribit verisiyle test edilir; Binance opsiyonları farklı likidite ve ücrete sahiptir, sonuç birebir taşınmaz. Deribit BTC/ETH opsiyonları coin ile marjinlenir; burada sonuç USD olarak hesaplanır, coin marjininin ek fiyat maruziyeti dahil değildir.

## Fiyatlama (kaynak: `data/snapshots/deribit_options_full_20261016`)
- Giriş: her Cuma 10:00 UTC. Fiyat: [08:00, 10:00) içindeki son işlemin `mark_price` × o işlemin `index_price` (USD). S0 = penceredeki `index_price` medyanı. Vade: bir sonraki Cuma 08:00.
- Uzlaşma: vade öncesi [07:30, 08:00) içindeki işlemlerin `index_price` ortalaması (Deribit'in 30 dakikalık TWAP kuralına yakın).
- Gerekli opsiyonlar pencerede işlem görmemişse o hafta atlanır; atlanan sayı raporlanır.

## Kurallar (coin başına 1 coin notional, vadeye kadar tutulur)

| kural | pozisyon | hedge |
|---|---|---|
| SHORT_STRADDLE | S0'a en yakın strike'ta call + put satış (ikisinin de markı olan) | yok |
| SHORT_STRANGLE | strike'ı 1.07·S0'a en yakın call + 0.93·S0'a en yakın put satış | yok |
| HEDGED_STRADDLE | SHORT_STRADDLE | Binance perp ile her 24 saatte bir delta hedge (Black-Scholes, giriş IV'si sabit, r = 0) |

## Maliyet
- Deribit işlem ücreti: opsiyon başına min(%0.03 × S0, %12.5 × opsiyon fiyatı).
- Uzlaşma ücreti, yalnız vadede değeri olan opsiyonda: min(%0.015 × uzlaşma fiyatı, %12.5 × ödeme).
- Alış-satış farkı: satış fiyatı mark'ın %3 altında (varsayım). Stres: %6.
- Hedge: perp taker 5 bps / taraf.

## Ölçüm
Haftalık net getiri = (prim − ödeme − maliyetler + hedge sonucu) / S0. BTC ve ETH ayrı, havuzda birlikte. Haftalık t (aynı haftanın iki coini bir küme), dönemler, coinler, en kötü hafta, haftalık ES %5, çarpıklık, 1× notional ile kümülatif DD, en iyi 5 hafta çıkınca, F1 ve TREND_LONG ile haftalık korelasyon.

## Karar (önceden sabit)
**PAPER-İZLEME**, hepsi birden:
1. En az 30 hafta.
2. Ortalama haftalık net > 0; kümelenmiş tek yönlü p ≤ 0.10 ve üç kuralın ailesinde BH q ≤ 0.20.
3. half1, half2, test ortalamaları ≥ 0.
4. Spread stresinde (%6) ortalama > 0.
5. BTC ve ETH ortalamaları ayrı ayrı ≥ 0.

Aksi RED. Geçen kural için en kötü hafta ve ES ayrıca yorumlanır; paper önerisi kullanıcı onayı ister. Kurallar sonuçtan sonra değiştirilmez.

Araç `tools/option_selling.py`, testler `tests/test_option_selling.py`.
