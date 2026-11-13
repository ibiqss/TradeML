# Hyperliquid'de kim hangi tarafta? — sonuç (2026-11-13; betimleyici)

Plan: [PLAN_hl_positions.md](PLAN_hl_positions.md) (commit 915b7afd, tüm veri indirilmeden önce). Araç `tools/hl_positions.py` (commit 4085908b), testler `tests/test_hl_positions.py` (6 test), ham `raw/hl_positions.json`, `raw/daily.csv`, `raw/f1_days.csv`. Veri: `data/snapshots/hydromancer_20261113` (420 günlük görüntü, 473 günlük tasfiye dolumu, manifest sha256). İşlem kuralı türetilmedi.

## Kullanılan veri
- Örtüşen dönemde (2025-07-29 → 2026-10-14) **331 gün** kullanıldı. 60 dosya, görüntü gece yarısından 6 saatten fazla sonra alındığı için plan kuralıyla atlandı (2025-08-28'den başlayan bir dizi). Görüntü gecikmesi medyan 6.9 dk, en fazla 201 dk.
- F1'in aktif olduğu coin-gün: 509 (boşluk öncesi 53, sonrası 455). Boşluk öncesi dönem küçük.
- Günlük medyan hesap sayısı: BTC 28 188, ETH 14 299, SOL 10 038. En büyük 20 pozisyon brüt notionalın %32 (BTC), %48 (ETH), %45'i (SOL): piyasa yoğunlaşmış.

## S1 — Aynı kalabalık mı? **Düzeyde hayır, günlük değişimde kısmen.**

| | düzey korelasyonu [%90] | günlük değişim korelasyonu [%90] |
|---|---|---|
| BTC | +0.06 [−0.13, +0.27] | +0.39 [+0.29, +0.47] |
| ETH | +0.11 [−0.09, +0.30] | +0.12 [−0.00, +0.24] |
| SOL | **−0.34 [−0.48, −0.16]** | +0.21 [+0.12, +0.29] |

Beklenti (düzey ≥ 0.3) desteklenmedi. Hyperliquid'in hesap oranı Binance'inkiyle aynı günlerde aynı yöne kıpırdıyor, ama düzeyleri birlikte hareket etmiyor; SOL'de ters.

## S2 — Karşı taraf kim? **1 M USD üstü hesaplar.** (plan kuralıyla destekleniyor)

Dilimin net dolar pozisyonu, piyasanın toplam long notionalına oranla; F1 günlerinde kalabalığın yönüne göre işaretli (artı = kalabalığın tarafında):

| dilim (hesap değeri) | kalabalığın tarafında net pay [%90] | boşluk öncesi / sonrası | BTC / ETH / SOL |
|---|---|---|---|
| B1 < 1 bin | +0.004 [+0.003, +0.005] | +0.002 / +0.004 | +0.008 / +0.003 / +0.000 |
| B2 1–10 bin | +0.004 [+0.001, +0.007] | +0.011 / +0.003 | +0.010 / +0.003 / −0.002 |
| B3 10–100 bin | +0.008 [+0.002, +0.014] | +0.029 / +0.006 | +0.022 / +0.009 / −0.007 |
| B4 100 bin–1 M | **+0.018 [+0.009, +0.027]** | +0.010 / +0.019 | +0.022 / +0.013 / +0.017 |
| B5 ≥ 1 M | **−0.034 [−0.045, −0.022]** | −0.052 / −0.031 | −0.062 / −0.027 / −0.009 |

B5'in bizim (F1'in) tarafında olduğu coin-gün payı **%67.8 [%61.3, %73.8]**; iki alt dönemde de %68; BTC %75, ETH %72, SOL %57.

100 bin–1 M dilimi kalabalıkla aynı tarafta, hatta en belirgin olanı. `mechanism` çalışmasında Binance'in "üst hesap" oranının bizim tarafta çıkmaması (%45) bununla uyumlu: o tanım bu orta-büyük dilimi de içeriyor. Karşı taraf yalnız en üst dilim.

### Önemli ayrıntı (sonuçtan sonra bakıldı)
F1'in yönüne göre ayrılınca tablo simetrik değil:

| F1 günü | n | küçük (B1–B3) net | B4 net | B5 net | B5 bizim tarafta |
|---|---|---|---|---|---|
| F1 short (kalabalık olağandan long) | 210 | +0.065 | +0.018 | **−0.083** | **%88** |
| F1 long (kalabalık olağandan az long) | 299 | +0.019 | −0.018 | −0.001 | %54 |

Hyperliquid'de küçük hesaplar **her iki durumda da net long**. F1'in "kalabalık short" dediği günler mutlak anlamda short değil, olağandan az long olan günlerdir (Binance oranı o günlerde de 1'in üstünde). Yani resim şu: perakende yapısal olarak long, en büyük hesaplar yapısal olarak short; perakende olağandan fazla yüklendiğinde büyük hesapların short'u derinleşiyor, perakende gevşediğinde büyük hesaplar düze yaklaşıyor. "Karşı taraf büyük hesaplar" bulgusu kalabalık long iken çok net, diğer yönde yok.

## S3 — F1'in sonucuyla ilişki. **Tasfiyeye yakınlık beklentisi desteklenmedi.**

| ölçü | aynı gün ρ [%90] | bir önceki gün ρ [%90] | üçte birlik gruplarda ortalama R (önceki gün), bps |
|---|---|---|---|
| (c) küçük hesapların kalabalık yönünde, likidasyonu %10'dan yakın payı | +0.01 [−0.06, +0.08] | +0.01 [−0.07, +0.10] | −5 / −10 / +11 |
| (a) B5 bizim tarafta | −0.00 [−0.07, +0.07] | +0.05 [−0.05, +0.14] | −31 / +31 / −5 |
| (b) küçük hesapların kalabalık yönünde net payı | +0.06 [−0.03, +0.14] | **+0.11 [+0.01, +0.21]** | −38 / −1 / +35 |

Kalabalık yönündeki küçük hesap notionalının ortalama %38'inin likidasyonu fiyata %10'dan, %20'sinin %5'ten yakın; ama bu oranın günden güne değişimi F1'in sonucunu ayırmıyor. Tek sıfırdan ayrılan ilişki (b)'nin bir gün gecikmeli hali: küçük hesaplar dolar olarak kalabalık yönünde ne kadar yüklüyse F1'in ertesi günkü sonucu o kadar iyi (iki alt dönemde +0.08 / +0.12). Bunun için önceden beklenti yazılmamıştı ve sekiz ölçüden biri; gözlem olarak kayda geçer, kanıt değildir.

## S4 — Büyük günlerde kim çıkıyor?

En iyi %10 (51 coin-gün, ortalama R +%6.6) ve en kötü %10 (51, −%5.1):

| dilim | kalabalık yönü notional payı | **en iyi günler:** kalabalık yönü pozisyon değişimi | tasfiye oranı | tasfiye payı | **en kötü günler:** pozisyon değişimi | tasfiye oranı |
|---|---|---|---|---|---|---|
| B1 | %1.4 | +%3.6 | %26.5 | %3.9 | −%18.0 | %4.6 |
| B2 | %2.5 | +%5.9 | %31.7 | %8.4 | −%19.5 | %2.9 |
| B3 | %8.5 | +%0.4 | %16.2 | %14.8 | −%12.1 | %0.9 |
| B4 | %19.5 | +%3.4 | %11.2 | %23.3 | −%4.8 | %0.5 |
| B5 | %68.2 | −%3.0 | %3.8 | %27.4 | +%0.4 | %0.1 |

Tasfiye oranı = o 24 saatte kalabalık yönünde tasfiye edilen USD / günün başındaki kalabalık yönü notionalı. En iyi günlerde tasfiyenin %22'si, günün başında o coinde pozisyonu olmayan hesaplara ait (gün içinde girip tasfiye olanlar).

- **Beklenti kısmen tutmadı.** Dolar olarak tasfiye dilimlere yayılmış (küçükler toplam %27, B4 %23, B5 %27); "çoğu küçük hesaplarda" değil. Ama **oran olarak** küçük hesaplar çok daha ağır vuruluyor: pozisyonlarının %16–32'si bir günde tasfiye oluyor, en büyük hesaplarda %3.8.
- **Küçük hesaplar tasfiye olurken bile yerine yenisi geliyor.** En iyi günlerde B1–B2'nin kalabalık yönündeki toplam pozisyonu %4–6 artıyor: bir kısmı siliniyor, daha fazlası düşüşte giriyor.
- **Kazanırken hızlı çıkıyorlar.** En kötü günlerde (fiyat kalabalığın lehine) küçük hesaplar kalabalık yönündeki pozisyonlarını %12–20 azaltıyor; en büyük hesaplar yerinde. Binance verisinde görülen "kârı hızlı al, zarardakini tut / ekle" davranışının hesap düzeyinde karşılığı.
- En iyi günlerde B5 kalabalık yönündeki pozisyonunu %3 azaltıyor ve net payı bizim tarafa 0.026 daha kayıyor; "B5 net azaltmıyor" beklentisi tutmadı.

## Açıklamaya katkısı

| soru | önceki durum | şimdi |
|---|---|---|
| Karşı taraf kim | bilinmiyordu; Binance üst hesapları değil | Hyperliquid'de 1 M USD üstü hesaplar; 100 bin–1 M dilimi kalabalıkla aynı tarafta |
| Kalabalık zorla mı çıkıyor | tasfiye olağanın 5 katı, ama açık pozisyon düşmüyor | küçük hesapların %16–32'si siliniyor, yerine yenisi giriyor: yüksek devir, net azalma yok |
| Kalabalık kazanınca ne yapıyor | Binance oranı hızla düşüyor | küçük hesaplar pozisyonu %12–20 kesiyor, büyükler kesmiyor |
| Büyük hareketi ne tetikliyor | bilinmiyor | hâlâ bilinmiyor; tasfiyeye yakınlık günü ayırmıyor |

## Sınırlar
- Başka bir borsa. S1'e göre Hyperliquid'in hesap oranı düzeyde Binance'inkini izlemiyor; buradaki "kalabalık" tanımı Binance'ten (F1'in yönü) alındı, pozisyonlar Hyperliquid'den.
- 331 gün, 509 F1 coin-günü; boşluk öncesi dönem 53 coin-gün. En iyi / en kötü gruplar 51'er coin-gün.
- `account_value` o teminattaki marjdır, servet değil. Bir cüzdan bir kişi değildir; B5'te kasalar, piyasa yapıcılar ve spot karşılığında short tutan korunma hesapları bulunabilir. B5'in yapısal short'u bir "görüş" olmayabilir.
- F1'in yönüne göre ayrım ve S3 (b) gözlemi sonuçtan sonra yorumlandı.
- Bu dönemde F1'in kazancı neredeyse tamamen short tarafından geldi (short günler ortalama +35 bps, long günler +0.5 bps); bulgular o tarafa ağırlıklıdır.
