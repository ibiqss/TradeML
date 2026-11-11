# Plan — koşullu opsiyon alımı (long straddle) (2026-11-11; sonuçlardan önce yazıldı)

**Soru.** Büyük hareket olasılığını yükselten koşullarda BTC / ETH'de kısa vadeli call + put almak, maliyet sonrası para kazandırıyor mu? Yani bu koşullar hareketi opsiyonun fiyatladığından daha iyi mi biliyor?

**Mekanizma.** `big_move_20261109` taramasında son 24 saat şoku, yüksek funding ve yüksek hacim, 72 saatte büyük hareket olasılığını yükseltti ama yön vermedi. Perp ile yön gerekir; straddle yön istemez, hareketin büyüklüğünden kazanır. Kayıp ödenen primle sınırlıdır (likidasyon yok). Karakter: sık küçük kayıp, seyrek büyük kazanç.

**Bilinen karşı görüş.** Koşulsuz alıcı kaybeder: `option_selling_20261111` satıcının haftada %0.23 prim topladığını gösterdi. Opsiyon piyasası aynı koşulları görür; ima edilen oynaklık zaten yükselmiş olabilir. Kural ancak koşullar fiyatlanandan fazlasını söylüyorsa geçer.

**Görülen.** Üç koşul (şok, funding, hacim) önceki çalışmanın sonucundan seçildi; orada ölçülen şey fiyat hareketiydi, opsiyon fiyatına göre sonuç hiç görülmedi. Son 11 ay 54'ten fazla planda kullanıldı; en iyi sonuç PAPER-İZLEME olabilir.

**Uygulanabilirlik notu.** Fiyat kaynağı Deribit (en küçük emir 0.1 BTC / 1 ETH). Küçük hesapta işlem Bybit / Binance'te (0.01 BTC) olur; oradaki alış-satış farkı ölçülmedi, sonuç birebir taşınmaz. SOL için opsiyon verisi yok, kapsam dışı.

## Fiyatlama (kaynak: `data/snapshots/deribit_options_full_20261016`, işlem kayıtları)
- Karar t = her gün 00:00 UTC. Pencere W = [t − 4 s, t).
- Vade E: W içinde, kalan süresi 2–9 gün olan ve paraya yakın (|strike / index − 1| ≤ %5) en az 3 işlemi bulunan vadelerden, kalan süresi 3 güne en yakın olan (eşitlikte kısa olan).
- IV: o vadenin W içindeki paraya yakın işlemlerinin `iv` medyanı. S0: W içindeki son işlemin `index_price` değeri.
- Straddle fiyatı: strike = S0, r = 0 Black-Scholes; prim = 2 · S0 · (2Φ(σ√T / 2) − 1), σ = IV / 100, T = (E − t) yıl. Sentetik strike kullanılır; gerçek strike'lar aralıklıdır, bu bir yaklaşımdır ve sonuçta sınırlama olarak yazılır.
- Uzlaşma ST: [E − 30 dk, E) içindeki işlemlerin `index_price` ortalaması. Ödeme = |ST − S0|.
- Gerekli veri yoksa o gün atlanır; atlanan sayı raporlanır.

## Maliyet
- İşlem ücreti: opsiyon başına min(%0.03 × S0, %12.5 × opsiyon fiyatı), iki opsiyon.
- Alış-satış farkı: alış fiyatı mark'ın %3 üstünde (varsayım; satış çalışmasıyla aynı). Stres: %6.
- Uzlaşma ücreti, değeri olan bacakta: min(%0.015 × ST, %12.5 × ödeme).
- Bilgi amaçlı (karara girmez): W içindeki paraya yakın, 2–9 günlük alıcı işlemlerinde `price / mark_price − 1` medyanı, coin ve yıla göre.

Net = (ödeme − prim − maliyet) / S0. Ayrıca prim getirisi = net · S0 / (prim + maliyet).

## Özellikler (hepsi t anında bilinir; `tools/big_move_study.panel`)
- `P_impulse`, `P_funding`, `P_volume`: |24 s getiri| / σ, `funding_z`, `volume_z` değerlerinin kendi önceki 365 günündeki yüzdelik sırası.
- `P_ivrv`: IV / (σ30 · √365 · 100) oranının aynı yöntemle yüzdelik sırası (σ30 = günlük getirinin önceki 30 gün std'si).

## Kurallar (coin başına tek pozisyon; vade dolmadan yeni giriş yok)

| kural | giriş koşulu | gerekçe |
|---|---|---|
| LS_IMPULSE | `P_impulse` ≥ 0.80 | şoktan sonra büyük hareket olasılığı en çok artan koşul |
| LS_FUNDING | `P_funding` ≥ 0.80 | pahalı kaldıraç boşalırken hareket büyür |
| LS_VOLUME | `P_volume` ≥ 0.80 | yüksek hacim, hareketin sürdüğü dönem |
| LS_TWO | üç koşuldan en az ikisi | daha seyrek, daha güçlü durum |
| LS_CHEAP | `P_ivrv` ≤ 0.20 | opsiyon, gerçekleşen oynaklığa göre ucuz |

Parametre aramak yok; sayılar sabittir. Tarama tablosu (betimleyici): her koşul için tüm günlerde (örtüşen) ortalama net, koşul var / yok.

## Ölçüm
İşlem sayısı, ortalama / medyan net, kazanma oranı, haftaya göre kümelenmiş t (tek yönlü p), dönemler (half1 / half2 / test), coinler, stres, en iyi 5 işlem çıkınca ortalama, çarpıklık, yıllara göre, toplam ödenen prim, prim getirisi, haftalık toplamlarla F1 ve TREND_LONG korelasyonu, haftalık Sharpe.
Rastgele kontrol: her işlem için aynı coin ve aynı ayda rastgele bir karar günü (300 çekiliş); p = rastgele ortalamanın kuralın ortalamasına eşit ya da büyük olduğu çekiliş payı.

## Karar (önceden sabit)
**PAPER-İZLEME**, hepsi birden:
1. En az 30 işlem.
2. Ortalama net > 0; kümelenmiş tek yönlü p ≤ 0.10 ve beş kuralın ailesinde BH q ≤ 0.20.
3. half1, half2, test ortalamaları ≥ 0.
4. Spread stresinde (%6) ortalama > 0.
5. BTC ve ETH ortalamaları ayrı ayrı ≥ 0.
6. Rastgele kontrol p ≤ 0.10.

Aksi RED. Geçen kural için en iyi 5 işlem çıkınca sonuç ayrıca yorumlanır; paper önerisi kullanıcı onayı ister. Kurallar sonuçtan sonra değiştirilmez.

Araç `tools/long_straddle.py`, testler `tests/test_long_straddle.py`.
