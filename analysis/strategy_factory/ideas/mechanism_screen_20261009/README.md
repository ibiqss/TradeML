# Yeni mekanizma taraması — güncel veri (2026-10-09)

Durum: **KEŞİF, kayıt değil.** Pencere 2023-09-01 → 2026-10-08, tamamı daha
önce görülmüş (eski kayıtlar ve P1). Araç: `tools/mechanism_screen_2023.py`
(hipotezler kodda önceden sabit). Tam tablo: [mechanism_screen_2023.md](mechanism_screen_2023.md).

Tasarım: 8 aile, 36 olay kümesi, her biri **iki yönlü** test (yön veriden
öğreniliyor, bedeli hata bütçesinde). Getiriye settle olmuş funding nakdi dahil,
maliyet 20 bps gidiş-dönüş, stop/boyut yok. Metrics satırı yalnız
`create_time + 5 dk` bar kapanışından önceyse kullanılır. q = BH/BY, tüm kümeler.

## Sonuç

FDR'dan geçen yok (en iyi q_BH 0.70). 36 testte şansla ~2 tane p<0.05 beklenir.

En güçlü ve tekrar eden tema — **zorunlu satış sonrası LONG tepki**:

| Sinyal | Pencere | n | Excess bps | t | Yarılar |
|---|---|---:|---:|---:|---|
| 24s fiyat ↓ ve OI ↓ (>1σ) → LONG, 72s | 2023-09 → 2026-10 | 266 | +90 | 2.03 | aynı yön |
| aynı, 24s | 2023-09 → 2026-10 | 311 | +43 | 1.89 | farklı |
| 3σ saatlik düşüş + 3x hacim → LONG, 6s | 2021 → 2023-08 (eski tarama) | 453 | +44 | 1.75 | — |

Diğer dikkat çekenler (zayıf): sıkışma sonrası aşağı kırılım SHORT 24s (t 1.90,
yarılar aynı); trend-LONG 168s (+114 bps excess, t 1.25; P1'den türetildiği için
yalnız betimsel). Funding, top-trader, taker akışı, premium ve BTC-lead
ailelerinde maliyet sonrası anlamlı bir şey yok.

Bu pencerede hiçbir aday doğrulanamaz; aday seçilirse test yalnız kayıt sonrası
gelen veride yapılır.

## Tarama 2 — bağlam verileri (2026-10-10)

`tools/mechanism_screen_2023_context.py`, 7 aile / 28 olay kümesi:
likidasyon (COIN-M vekili, 2023-06 → 2024-10), büyük işlem akışı (≥50k),
spot–perp taker ayrışması, emir defteri dengesizliği, BTC çeyreklik basis,
hafta sonu hareketi, çift göreli momentum. Tablo:
[mechanism_screen_2023_context.md](mechanism_screen_2023_context.md).

FDR'dan geçen yok: iki taramanın 64 testi birlikte en iyi q_BH 0.80.
Not edilenler (zayıf): short-likidasyon sıçramasından sonra LONG tutmak
(t −2.18 fade için, n=77, 16 ay); long-likidasyon sonrası 24s LONG (+59 bps,
t 1.49; 72s sıfır); hafta sonu düşüşü sonrası pazartesi LONG (t 1.56, n=52).

## P1 ledger'ında beta ayrıştırması (betimsel)

P1'in gerçekleşen pozisyonları saatlik fiyatla yeniden değerlendi (yalnız fiyat
PnL'i, maliyet/funding hariç); günlük PnL eşit ağırlıklı 3 coin piyasa getirisine
regres edildi (pencere 2023-12-08 → 2026-09-26, piyasa +%77.5):

| Bileşen | Fiyat PnL | Ortalama notional | Beta (USDT / 1.0 piyasa) | Alpha USDT/gün | t |
|---|---:|---:|---:|---:|---:|
| C1_LONG | 1.927 | 784 long | 641 | 1.20 | 1.54 |
| C1_SHORT | 15 | 467 short | −545 | 0.59 | 0.96 |
| C2_LONG | −93 | 47 long | 49 | −0.14 | −0.89 |
| C1 L+S | — | 1.251 brüt | 96 | 1.79 | 1.42 |

Aynı ortalama notional ile 3 coin al-tut 853 USDT yapardı; C1_LONG 1.927.
Trend zamanlaması iki tarafta da pozitif ama anlamsız alpha veriyor
(yıllara göre/gün: 2024 −0.18, 2025 +1.57, 2026 +3.08). Ham-getiri testi long
kitapta betayı ödüllendirir; sonraki hipotezlerin karar kuralı beta-ayarlı olmalı.

## Tarama 3 — trend varyantları, takvim, seans, OI birikimi (2026-10-10)

`tools/mechanism_screen_2023_calendar.py`, 8 aile / 16 olay kümesi. Tablo:
[mechanism_screen_2023_calendar.md](mechanism_screen_2023_calendar.md).
FDR'dan geçen yok; üç taramanın 80 testi birlikte en iyi q_BH 0.86.

- Göreli güçle doğrulanmış alt trendi (ETH/SOL), 72s: +55 bps excess, t 1.55,
  yarılar aynı, n=638, %48 long (piyasa-nötre yakın).
- Trend ensemble (7/30/90 gün aynı yön): +25…75 bps excess, t ≈ 1.0, yarılar aynı.
- Düz fiyatta OI birikimi sonrası 24s düşüş: t −2.07, n=58 (küçük).
- Opsiyon/CME vadesi, ay dönümü, haftanın günü, ABD açılışı: maliyet sonrası yok.

Üç taramanın ortak sonucu: trend takibi her varyantta pozitif ama tek başına
anlamsız (t ≈ 1–1.5); bunun dışında tekrar eden tek tema zorunlu satış tepkisi.

## Tarama 4 — günlük ölçekli klasikler (2026-10-10)

`tools/mechanism_screen_2023_daily.py`, 7 aile / 16 küme: Donchian 20g kırılım,
haftalık aşırı hareket fade, 90g zirveye uzaklık, hacimle onaylı trend,
funding'e göre trend, günlük momentum, hafta sonu aralığı kırılımı. Tablo:
[mechanism_screen_2023_daily.md](mechanism_screen_2023_daily.md).
FDR'dan geçen yok; dört taramanın 96 testi birlikte en iyi q_BH 0.90.
Trend varyantları yine pozitif excess (hacimle onaylı trend +234 bps t 1.58,
funding'e göre trendin iki yanı da +56 bps) ama hiçbiri tek başına anlamlı değil.
Pazartesi hafta sonu tepesini kırmak sonraki 72s'de geri dönüyor (t −1.83).

## Trend işlemlerinin giriş bağlamına göre ayrışması (2026-10-10)

`tools/trend_context_conditioning.py`: kayıtlı TREND_LIQ koşusunun 289 gerçek
TREND işlemi (2023-12-08 → 2026-10), koşmadan önce sabitlenmiş 8 ikili bölme,
iki yönlü Welch t, BH. Tablo: [trend_context_conditioning.md](trend_context_conditioning.md).

**Piyasa genişliği FDR'dan geçti:** üç coinin 30g trendi aynı yöndeyken giriş
+159.5 bps (n=213), değilken −194.1 bps (n=76); t 3.31, q 0.007. (Önceki tüm
taramalarla birlikte ~104 test sayılırsa q ≈ 0.1; bu yüzden hüküm yine forward.)

Sağlamlık (betimsel): her iki yarıda (+159.5 / +159.6 vs −297 / −91), her yılda,
her coinde ve iki yönde de "uyumlu" pozitif, "uyumsuz" negatif. USDT: uyumlu
+2.364, uyumsuz −836. Ekonomik okuma: piyasa çapında trend (kripto beta rejimi)
devam ediyor; tek coinin kendi "trendi" gürültü ve geri dönüyor.
Diğer bölmeler (BTC uyumu, zirveye yakınlık, funding, OI, vol, güç) anlamsız.
