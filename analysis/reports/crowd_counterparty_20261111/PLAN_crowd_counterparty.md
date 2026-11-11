# Plan — F1'in bilinmeyenleri: karşı taraf, tetik, kendi fikri mi, kazanç ve kayıp günleri (2026-11-11; sonuçlardan önce yazıldı)

**Amaç: açıklama, kural değil.** Bu çalışmadan çıkan hiçbir koşul F1'e filtre, boyut ya da yeni kural olarak eklenmez; böyle bir öneri ayrı bir planla, yeni veriyle sınanır. Sonuçlar "F1 neden çalışıyor ve ne zaman bozulabilir" sorusuna kanıt olarak kullanılır.

**Veri.** Binance 5 dakikalık metrikler (2021-12 →): tüm hesapların sayı oranı (`count_long_short_ratio`, F1'in girdisi), büyük hesapların (marjine göre üst %20) sayı oranı (`count_toptrader_long_short_ratio`) ve para oranı (`sum_toptrader_long_short_ratio`), OI (kontrat), taker alış/satış hacim oranı. Likidasyonlar: cryptohftdata 2025-06-28 → 2026-10-14 (yalnız 16 ay). Tüm hesapların para oranı yayımlanmıyor; toplam piyasada her long'un karşısında short olduğundan bilgi gruplar arası dağılımdadır.

**Birim.** F1'in pozisyon açık olduğu her coin-gün (BTC, ETH, SOL; 2022-03 → 2026-10-14). Yön = F1'in pozisyon işareti; kalabalık tarafı bunun tersi. r = yön × 24 saatlik getiri (00:00 → 00:00), maliyetsiz, bps. Aynı günün coinleri birbirinden bağımsız sayılmaz: istatistikler gün kümelenmiş, bootstrap gün bloklarıyla.

Değişkenler 90 günlük z (24 saat ortalaması), `research_core` / `combo_context_study` ile aynı. "F1 tarafına hizalı" = yön × değişken; pozitif, büyük hesapların F1 ile aynı tarafa yaslandığı anlamına gelir.

## S1 Karşı taraf kim? (karar anında bilinen)
- **Para:** yön × büyük hesap para z.
- **Sayı:** yön × büyük hesap sayı z.
- **Büyüklük yoğunlaşması:** ln(para oranı) − ln(sayı oranı) = büyük hesaplarda ortalama long pozisyonun ortalama short pozisyona oranı; z'si × yön (pozitif: büyük pozisyonlar F1 tarafında).
- **Ham para tarafı:** yön × işaret(ln para oranı).
Her biri için: pozitif / negatif grubun ortalama r'si, fark (gün bloklu bootstrap, 2000), Spearman(değişken, r); dört test BH. Fark half1 / half2 / test ayrı raporlanır.

## S2 Tetik ne? (gün içinde olanlar; açıklama, karar anında bilinmez)
Coin-gün, r'nin en iyi %10'u (kazanç), en kötü %10'u (kayıp) ve kalanı (orta). Her grupta:
- Kalabalık tarafının likidasyonu: gün içi kalabalık tarafı likidasyon USD'sinin önceki 60 güne göre z'si (yalnız 16 ay).
- OI değişimi: günün sonu / başı − 1 (kontrat).
- Kalabalığın çözülmesi: kalabalık tarafı × (z24 gün sonu − gün başı); negatif = kalabalık geri çekiliyor.
- Büyük paranın kayması: yön × (büyük hesap para z gün sonu − başı).
- Taker baskısı: yön × gün içi ortalama ln(taker alış/satış oranı).
- En büyük saatlik hareketin saati (UTC).
Kazanç ve kayıp grupları arasındaki fark için permütasyon p (2000), değişkenler arasında BH. Saat için dağılım tablosu.

## S3 Kalabalık kendi fikriyle mi, fiyat iterek mi yüklendi?
Etiketsiz, sürekli ölçüm. Her coin-gün için kalabalık z24'ünün 72 saatlik değişimi, 24 / 72 / 168 saatlik geçmiş getirilerle açıklanır: regresyon her gün yalnız önceki 365 günle (en az 180) kurulur. Artık = fiyatın açıklamadığı yüklenme. Epizot (aynı yönde ardışık aktif günler) başında: kalabalık tarafı × artık ve artık payı |artık| / (|artık| + |tahmin|). Spearman(bunlar, epizot toplam r'si) ve bu değişkenin sıra üçte birlerinde (eşit sayılı) ortalama epizot r'si.

## S4 Büyük kazanç gününü büyük kayıp gününden ayıran ne?
S1 ve S2 değişkenlerinin kazanç ve kayıp gruplarında farkı (S2 ile aynı tablo, S1 değişkenleri eklenir). Ayıran değişken bulunsa bile kural yapılmaz.

Araç `tools/crowd_counterparty.py`, testler `tests/test_crowd_counterparty.py`.
