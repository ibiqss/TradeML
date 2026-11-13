# Kalabalığı zararıyla tanımlamak — sonuç (2026-11-13; betimleyici)

Plan: [PLAN_hl_cohorts.md](PLAN_hl_cohorts.md) (commit 18abc8a9, sonuçlardan önce). Araç `tools/hl_cohorts.py` (commit cf64ea67), testler `tests/test_hl_cohorts.py` (7 test), ham `raw/hl_cohorts.json`, `raw/coin_days.csv`, `raw/f1_days.csv`. 993 coin-gün, 509 F1 coin-günü, 327 ardışık gün geçişi; kaybeden / kazanan grupları 290 günde tanımlı (grup başına medyan 9 483 cüzdan). İşlem kuralı türetilmedi.

**Plandan sapma (sonuçlar görülmeden yapıldı):** kaybeden / kazanan grupları 20 geçiş gerektirdiği için boşluk öncesi dönemde tanımlanamadı. Bu testlerde alt dönem olarak boşluk sonrası dönemin iki yarısı kullanıldı (h1 / h2).

## Hüküm: sekiz beklentiden yalnız B1 destekleniyor; öngörü içeren yedi testin hiçbiri değil

| # | test | değer [%90] | alt dönemler | hüküm |
|---|---|---|---|---|
| A1 | Kalabalık zarardayken F1 ertesi gün daha iyi mi (ρ) | +0.01 [−0.11, +0.13] | +0.01 / +0.02 | belirsiz (etki yok) |
| A2 | Aynısı, momentum çıkarılmış | +0.02 [−0.09, +0.13] | +0.15 / +0.02 | belirsiz (etki yok) |
| B1 | F1 günlerinde kaybedenler kalabalığın tarafında | **+0.176 [+0.105, +0.246]** | +0.226 / +0.142 | **destekleniyor** |
| B1 | F1 günlerinde kazananlar karşı tarafta | **−0.122 [−0.198, −0.044]** | −0.130 / −0.122 | **destekleniyor** |
| B2 | Kaybedenlerin net pozisyonu ertesi gün getirisini ters yönde söylüyor mu (ρ) | −0.03 [−0.10, +0.06] | −0.03 / −0.00 | belirsiz |
| B3 | Aynısı, r72 ve r30 çıkarılmış | −0.05 [−0.13, +0.04] | −0.10 / +0.01 | belirsiz |
| B4 | Kaybeden kaybetmeye devam ediyor mu (cüzdanlar arası ρ, 10 tarih) | ortalama **−0.12**; 10 tarihin 4'ünde pozitif | −0.62 … +0.50 | **desteklenmiyor** |
| C1 | Fiyata yakın tasfiye yığılması ertesi gün hareketin büyüklüğünü söylüyor mu | +0.04 [−0.01, +0.08] | +0.01 / +0.02 | belirsiz |
| C2 | Yığılmanın yönü ertesi gün getirisinin yönünü söylüyor mu | +0.00 [−0.05, +0.06] | −0.26 / +0.02 | desteklenmiyor |

## Okuma

- **A — kalabalığın zararda olması F1'in sonucunu ayırmıyor.** Küçük hesapların kalabalık yönündeki pozisyonlarının ortalama %57'si zararda (long'larda ortalama gerçekleşmemiş getiri −%2.9), ama bunun günden güne değişimi F1'in ertesi günkü getirisiyle ilişkisiz. Üçte birlik gruplar tekdüze değil (−10 / +15 / −10 bps). "Kalabalık hem dolu hem zararda ise F1 daha iyi çalışır" beklentisi tutmadı.
- **B1 — kaybedenler kalabalığın, kazananlar bizim tarafımızda.** F1 günlerinde son 60 günün kaybeden cüzdanları net olarak kalabalığın yönünde (+0.18), kazananları karşı yönde (−0.12). BTC ve SOL'de net; ETH'de yok (−0.07 / +0.01). Bu bulgu kısmen tanımdan gelir: kaybedenler son dönemde ters tarafta kalanlardır (`NETL` ile son 30 gün getirisi arasında ρ = −0.70).
- **B4 — "sürekli kaybeden" diye bir grup yok.** Geçmiş 60 günün getirisi ile sonraki 30 günün getirisi arasındaki ilişki tarihten tarihe işaret değiştiriyor (−0.62 ile +0.50 arası; 10 tarihin 6'sında negatif). Yani bir cüzdanın "kaybeden" olması kalıcı bir beceri eksikliği değil, piyasa yönüne göre hangi tarafta durduğu. Yön dönünce kaybedenler kazanan oluyor. Kaybedenlerin tersine gitmek (B2, B3) bu yüzden bir şey vermiyor.
- **C — gerçek tasfiye haritası da ertesi günü söylemiyor.** Ortalamada long notionalın %6.8'inin tasfiyesi fiyatın %5 altında, short tarafında %4.7'si %5 üstünde. Ne toplam yığılma hareketin büyüklüğünü, ne de yığılmanın yönü hareketin yönünü ayırıyor. Fiyat geometrisinden çıkan önceki fikirlerle (likidite süpürme, tahmini tasfiye haritaları) aynı sonuç, bu kez gerçek veriyle.

## Açıklamaya katkısı

Önemli olan B4: F1'in "kalabalığı" sabit bir kötü-yatırımcı topluluğu değil. Aynı cüzdanlar bir dönem kaybeden, sonraki dönem kazanan oluyor. F1'in kazandığı şey belirli kişilerin beceriksizliği değil, perakendenin bir tarafa fazla yüklenmiş olma **durumu**. Bu, önceki bulgularla tutarlı: sinyal hesap oranının aşırılığında, kişilerde değil.

Elimizdeki hesap bazlı veriden (büyüklük, giriş fiyatı, geçmiş kâr-zarar, tasfiye fiyatı) F1'in sonucunu ya da ertesi günün getirisini öngören bir ölçü çıkmadı. Tek açık kalan, ileriye dönük sınanacak olan küçük hesap yükü gözlemidir (`hl_positions_20261113/PLAN_forward_small_load.md`).

## Sınırlar
- Kâr-zarar günlük görüntüden yaklaşık hesaplandı; gün içi alım-satım görünmüyor. Kalıcılık testi (B4) bu yüzden yalnız "gecelik taşınan pozisyonların" kârını ölçer; gün içi becerisi olan cüzdanlar yanlış sınıflanmış olabilir.
- 10 oluşturma tarihi; kalıcılık hükmü az sayıda gözleme dayanır.
- Başka borsa, 13–14 ay, cüzdan ≠ kişi.
- Sekiz test birlikte okunmalı; B1'in iki parçası tanım gereği kolay geçen testlerdir.
