# F1 kazanç gününün anatomisi — sonuç (2026-11-12; betimleyici, görülmüş veri)

Plan: [PLAN_f1_win_anatomy.md](PLAN_f1_win_anatomy.md) (commit f450a26b, sonuçlardan önce). Araç `tools/f1_win_anatomy.py`, testler `tests/test_f1_win_anatomy.py` (7 test), ham `raw/f1_win_anatomy.json`, coin-günler `raw/coin_days.csv`. 2780 aktif coin-gün (F1 pozisyonda), 2284 pasif coin-gün (karşılaştırma). Likidasyon ölçümü 616 aktif coin-günde var (2025-07-28 sonrası). İşlem kuralı türetilmedi.

## Gruplar (aktif coin-günler, F1'in 24 saatlik brüt getirisine göre)

| ölçü | en kötü %10 | %10–40 | %40–60 | %60–90 | en iyi %10 |
|---|---|---|---|---|---|
| F1 getirisi (R) | −%6.0 | −%1.7 | +%0.1 | +%2.1 | +%8.0 |
| Kalabalık kendi tarafına ekliyor mu (dCROWD) | −0.301 | −0.161 | −0.031 | +0.069 | +0.078 |
| Açık pozisyon değişimi (dOI) | −%1.1 | −%1.0 | −%0.5 | +%0.8 | +%0.9 |
| Kalabalık tarafı tasfiyesi, olağanın katı (ortalama / medyan) | 0.95 / 0.66 | 0.83 / 0.63 | 1.10 / 0.74 | 2.38 / 1.73 | **5.35 / 2.83** |
| Karşı taraf tasfiyesi, olağanın katı | 3.11 / 1.84 | 1.68 / 1.21 | 0.91 / 0.72 | 1.07 / 0.84 | 1.50 / 1.04 |
| Büyük hesaplar girişte bizim tarafta (pay) | %48 | %47 | %43 | %44 | %45 |
| En iyi 4 saatin kontra getirisi | %1.8 | %1.4 | %1.4 | %2.7 | %5.8 |
| Ertesi gün kalabalık (dCROWD_NEXT) | +0.039 | −0.018 | −0.034 | −0.077 | −0.086 |

dCROWD ve dCROWD_NEXT kalabalık oranının log değişimidir; artı = kalabalık kendi tarafını büyütüyor.

## Ana bulgu: aşırılıkta kalabalık, aleyhine giden harekete ekleyemiyor

Kalabalık normalde fiyata karşı işlem yapar: fiyat aleyhine gidince ekler, lehine gidince kâr alır. Aşırılık günlerinde bunun yalnız bir yarısı çalışıyor.

| fiyat hareketi | pasif günler (olağan) | aktif günler (aşırılık) |
|---|---|---|
| Kalabalığın lehine, tepki eğimi | 2.95 | 3.18 |
| Kalabalığın aleyhine, tepki eğimi | 2.21 | **−0.03** |
| Aleyhine büyük hareket (yaklaşık %7.5–8) günü dCROWD | +0.229 (n 162) | +0.078 (n 278) |
| Lehine büyük hareket (yaklaşık −%6) günü dCROWD | −0.277 (n 264) | −0.301 (n 278) |

Plandaki ölçüyle (olağan tepki doğrusundan artık): en iyi %10 grubunda dCROWD artığı −0.212, %90 aralık [−0.255, −0.173], üç dönemde de negatif (−0.308 / −0.129 / −0.138). Eğim ve eşleştirilmiş grup tablosu sonuçtan sonra eklendi (`raw/posthoc_all_coin_days.csv`), aynı yönü gösteriyor. Oranın kendi ortalamasına dönüşü farkın küçük kısmını açıklar (hareketsiz günlerde aktif −0.031, pasif −0.008).

Okuma: kâr alma tarafı olağan, ekleme tarafı kapalı. Zaten bir tarafa yüklenmiş kalabalık, fiyat aleyhine gidince olağan "dipten alım" tepkisini veremiyor.

## Önceden yazılan beklentilere göre

| hipotez | sonuç | dayanak (en iyi %10) |
|---|---|---|
| Zorla çıkış (kaskad) | **kısmen destekleniyor** | Kalabalık tarafı tasfiyesi olağanın 5.3 katı (medyan 2.8), karşı taraftan fark +3.85 [2.52, 5.36], ölçülebilen iki dönemde de pozitif. En iyi 4 saat getirinin %73'ü. Ama gün sonunda açık pozisyon düşmüyor (+%0.9, aralık [−%0.2, +%1.9]); artığı hafif negatif (−%1.1 [−%2.1, −%0.1], üç dönemde negatif) |
| Kalıp zarar etme | **yazıldığı haliyle desteklenmiyor** | Beklenen "olağandan fazla ekleme" yok (artık negatif), tasfiye ılımlı değil. Yine de kalabalık o gün küçülmüyor: oran +0.078, açık pozisyon +%0.9 |
| Karşıda büyük hesaplar | **desteklenmiyor** | Büyük hesaplar girişte bizim tarafta: %45.2 [%43.3, %47.2], yarının altında; dönemler tutarsız (%57 / %40 / %43). Kazanç ve kayıp grupları arasında fark yok (TOP0 farkı +0.06 [−0.24, +0.35]) |

Gerçekleşen, iki uç hipotezin arasında: kalabalığın bir kısmı zorla çıkarılıyor, kalanı pozisyonda duruyor ama ekleyemiyor.

## Gün içi sıra (en iyi %10, saatlik ortalama yol)

| saat | 0 | 4 | 8 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|---|---|
| F1 getirisi | 0 | +%1.3 | +%2.2 | +%3.0 | +%4.7 | +%6.5 | +%8.0 |
| Kalabalık oranı (kendi tarafına) | 0 | +0.002 | +0.004 | +0.023 | +0.052 | +0.071 | +0.078 |
| Açık pozisyon | 0 | — | +%0.8 | +%1.9 | +%2.7 | +%2.1 | +%0.9 |

İlk 8 saatte fiyat kalabalığın aleyhine %2.2 gidiyor, kalabalık oranı neredeyse hiç kıpırdamıyor. Açık pozisyon 16–18. saate kadar artıyor, son 6 saatte yaklaşık 1.8 puan geri veriyor. Kalabalığın geri çekilmesi ertesi güne kalıyor (−0.086; en kötü %10'dan farkı −0.124 [−0.155, −0.094], üç dönemde de negatif).

Kayıp günlerinde tablo tersine: fiyat kalabalığın lehine gidiyor, kalabalık hızla kâr alıyor (−0.301), tasfiye olan bizim taraf (3.1 kat), ertesi gün kalabalık yeniden ekliyor (+0.039).

## Bundan çıkan açıklama (hipotez, kanıtlanmadı)

F1'in "neden"i için tutarlı bir aday: perakendenin fiyata karşı alım-satımı piyasada bir tür yastık görevi görüyor. Kalabalık zaten bir tarafa dolmuşken bu yastık o yönde tükenmiş oluyor; fiyat aleyhine gidince destekleyecek yeni alım gelmiyor, bir kısmı tasfiye oluyor ve hareket uzuyor. Önceki bulgularla uyumlu: sinyal fiyatın açıklamadığı fazlalıkta, aşırılıkta girmek çözülmeyi beklemekten iyi, büyük günler kalabalığa karşı büyük hareketler.

Bu çalışma kalabalığın ne yaptığını gösterir, hareketi kalabalığın uzattığını göstermez. Sınanabilir bir sonucu var: günün ilk saatlerinde kalabalığın aleyhine başlayan hareket, aktif günlerde pasif günlere göre daha çok devam etmeli. Bu ayrı bir plan ister.

## Sınırlar
- Tüm dönem görülmüş veri; gruplar sonuca (R) göre kuruldu, yani bu "olduktan sonra" bakıştır, öngörü değildir.
- Olağan tepki doğrusu örneklem içi ve doğrusal; uçlarda eşleştirilmiş grup karşılaştırması daha güvenilir, o da sonuçtan sonra eklendi.
- Kalabalık oranı hesap sayısıdır, para değil. Tasfiye olan hesap sayımdan düşer, yeni açan girer; oran tek başına "aynı kişiler ekledi" demek değildir.
- Likidasyon verisi 16 ay; en iyi %10 grubunda 49, en kötü %10'da 60 coin-gün.
- Büyük hesap oranı Binance'in kendi "üst hesap" tanımıdır; karşı tarafın borsa dışı ya da piyasa yapıcı olması bu veride görünmez.
- En uç günlerin çoğu SOL ve 2022 (FTX haftası); grup ortalamaları eşit ağırlıklı coin-gündür, F1 portföy ağırlığı değildir.
