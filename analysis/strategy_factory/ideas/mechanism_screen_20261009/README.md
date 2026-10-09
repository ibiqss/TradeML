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
