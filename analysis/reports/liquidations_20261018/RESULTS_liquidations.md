# Gerçek likidasyon verisiyle zorunlu akış testleri — sonuç (2026-10-18)

Plan: `PLAN_liquidations.md` (9e29640a; ek LQ1b 9bc84d83). Araç `tools/liquidations_edge.py`; ham `raw/liquidations_edge.json`.
Veri: cryptohftdata Binance USD-M likidasyonları 2025-06-28 → 2026-10-14 (33.990 saatlik dosya, 354 saat sitede yok); toplam tasfiye BTC long 6.19 G $ /
short 5.52 G $, ETH 6.33 / 5.49, SOL 1.55 / 1.13. KURMA 2025-06-28 → 2026-02-28, TEST 2026-03-01 → 2026-10-14. **Kabul: 0.**

| test | KURMA | TEST | sonuç |
|---|---|---|---|
| LQ1 kaskad dönüşü (log z ≥ 3 + 1.5σ) | 2 işlem | 0 işlem | yetersiz örnek (eşik fiilen ulaşılamaz; BTC en yüksek z 2.96) |
| **LQ1b** (tasfiye > 30 günlük %99 + 1.5σ), 24 s | 152 işlem, **−19.6 bps** (rastgele −9.1, p 0.66) | 173 işlem, **−29.9 bps** (rastgele −14.9, p 0.79) | red |
| LQ1b, 4 s (rapor) | 186, −28.0 bps (p 0.97) | 237, +5.7 bps (rastgele −12.5, p 0.003) | dönemler tutarsız |
| LQ2 CROWD-F1 likidasyon katmanı, Sharpe | 1.29 vs F1 1.00 | 1.89 vs F1 2.00 | red |
| LQ3 K2C4 en kötü günler (31 işlem, 98 pozisyon günü) | en kötü 5 günde kendi tarafımızdaki tasfiye z medyanı 1.64, diğer günler 1.43; z ≥ 3 hiç yok | | erken uyarı yok |

Okuma: gerçek likidasyon verisiyle de "kaskad sonrası dönüş" 2025–26'da çalışmıyor; 24 saatte aynı aydaki rastgele girişten kötü. Bu, daha önce OI düşüşüyle
tahmin edilen tasfiye sonrası dönüşün 2024'ten sonra sönmesiyle (money_flow OUT_FLUSH) tutarlı. 4 saatlik TEST'teki +5.7 bps (p 0.003) KURMA'da −28
olduğu için tek dönem gürültüsü sayıldı. CROWD'a likidasyon katmanı ve K2C4 için uyarı da değer katmıyor.

## Likidasyon × kalabalık × funding birleşimleri (plan `PLAN_liquidation_combos.md`, commit 0dcd72ea; araç `tools/liquidation_combos.py`, ham `raw/liquidation_combos.json`)
Olaylar (LQ1b tetikleyici, 16 ay): long tasfiye + düşüş BTC 88 / ETH 84 / SOL 95; short tasfiye + yükseliş 78 / 69 / 78. Tutma 24 s. **Kabul: 0 / 3.**

| kural | KURMA n / bps / rastgele | TEST n / bps / rastgele | birleşik t / şans p / Holm |
|---|---|---|---|
| C1 perakende yeniden yükleniyor → devam (kalabalığa karşı) | 66 / **+55.4** / +15.4 (isabet %64) | 91 / **+36.5** / +11.9 (%55) | 1.08 / 0.07 / 0.21 |
| C2 perakende teslim oldu → dönüş | 52 / +5.1 / +21.3 | 65 / +6.8 / +7.3 | 0.38 / 0.68 / 0.68 |
| C3 sıkışma yakıtı (funding) → devam | 93 / +25.6 / −11.2 | 100 / +2.6 / −15.8 | 0.33 / 0.09 / 0.21 |
Okuma: C1 iki dönemde de pozitif ve rastgeleyi ~+25–40 bps geçiyor — tek başına kaskad dönüşünün kaybetmesinin sebebi büyük ölçüde bu: tasfiyeden sonra
perakende aynı tarafa yeniden yüklenirse hareket sürüyor (CROWD mantığıyla aynı yön: kalabalığa karşı). Ama istatistik zayıf (t 1.08, Holm 0.21) →
kabul edilmedi. C2 (teslimiyet sonrası dönüş) çalışmıyor; C3 KURMA'da var, TEST'te ~0. C1'in CROWD ile örtüşmesi (aynı yön mantığı) ayrıca ölçülmedi.

## C1 kombinasyonları ve CROWD örtüşmesi (plan eki commit 380b654e; `tools/liquidation_combos.py --c1`, ham `raw/liquidation_c1_combos.json`). **Kabul: 0 / 3.**
| kural | KURMA n / bps / rastgele | TEST n / bps / rastgele | birleşik t / p / Holm |
|---|---|---|---|
| C1a |kalabalık z| ≥ 1 | 48 / **+52.1** / +21.0 | 64 / **+57.3** / +13.7 | 1.39 / 0.067 / 0.20 |
| C1b açık pozisyon teyidi | 38 / +62.1 / +11.8 | 54 / +3.5 / +14.7 | 0.55 / 0.36 / 0.48 |
| C1c trendle aynı yön | 53 / +15.3 / +23.8 | 68 / +71.6 / +27.3 | 0.81 / 0.24 / 0.48 |
CROWD örtüşmesi: C1'in 157 işleminin %55'i o anki CROWD-F1 pozisyonuyla aynı yönde, %44'ünde CROWD boşta, %1'i ters; günlük getiri korelasyonu 0.27.
CROWD ile aynı yönde olanlar +65.2 bps, CROWD boştayken +18.6 bps.
Okuma: C1a iki dönemde de en tutarlı (rastgeleyi +31 / +44 bps geçiyor) ama istatistik yine eşik altında. C1'in kazancının çoğu CROWD'un zaten aynı yönde olduğu
anlardan geliyor → büyük ölçüde CROWD'un saatlik yankısı; CROWD boştayken kalan bağımsız kısım zayıf (+18.6 bps). Bağımsız edge değil; en fazla CROWD
pozisyonu varken tasfiye anında ekleme yapmak için bir zamanlama fikri (ayrı test gerekir).

## Diğer bacaklara katkı (plan `PLAN_liquidation_sleeves.md`, commit d12b0673; araç `tools/liquidation_sleeves.py`, ham `raw/liquidation_sleeves.json`)
Tek başına Sharpe (KURMA / TEST): CROWD-F1 0.84 / 2.00, TREND_LONG 0.18 / 1.17, K2C4 2.43 / 2.08, **C1 1.26 / 1.18**, C1a 0.95 / 1.36.
KURMA korelasyonları: C1–CROWD-F1 0.45, C1–TREND_LONG −0.05, C1–K2C4 0.10.

| karşılaştırma (Sharpe KURMA / TEST) | temel | C1 eklenince | C1a eklenince | kabul (C1 / C1a) |
|---|---|---|---|---|
| TREND_LONG | 0.18 / 1.17 | **1.04 / 1.37** | 0.82 / 1.44 | **EVET / EVET** |
| K2C4 | 2.43 / 2.08 | 2.49 / 1.98 | 2.33 / 2.12 | hayır / hayır |
| CROWD-F1 + K2C4 + TREND_LONG | 1.73 / 2.12 | 1.92 / 2.02 | 1.80 / 2.05 | hayır / hayır |
| S2 TREND_LONG, son 24 s'te short sıkışması varsa × 1.5 | 0.18 / 1.17 | 0.30 / 1.24 | | **EVET** |
Okuma: kullanıcı haklı çıktı — C1 trend bacağıyla ilişkisiz (−0.05) ve trend bacağını iki dönemde de belirgin iyileştiriyor; trendin içinde sıkışma anında
büyütmek de küçük ama iki dönemde tutarlı iyileşme veriyor. Ama C1 CROWD ile örtüştüğü için (0.45) tam portföyde TEST'te katkı yok (2.12 → 2.02).
Uyarı: 16 aylık veri; TREND_LONG'un KURMA Sharpe'ı çok düşük (0.18) olduğundan pozitif getirili ilişkisiz her bacak onu iyileştirir. Paper adayı.

## Likidasyon doğrudan trend bacağında (plan eki d88a907a; `tools/liquidation_trend.py`, ham `raw/liquidation_trend.json`)
| TREND_LONG varyantı (risk eşitli Sharpe KURMA / TEST) | sonuç |
|---|---|
| temel 0.18 / 1.17 | — |
| S2 short sıkışmasında × 1.5 → 0.30 / 1.24 | kabul |
| T1 long tasfiyesinde × 0.5 → 0.41 / 0.96 | red (TEST düşüyor) |
| T2 ikisi birden → 0.52 / 1.07 | red |
| T3 72 s tasfiye dengesi → 0.31 / 1.00 | red |
Üçlü portföy (CROWD-F1 + K2C4 + trend): temel 1.73 / 2.12 → S2'li 1.79 / 2.13 (+0.06 / +0.01, küçük).
Okuma: trende likidasyonun tek işe yarayan kullanımı sıkışma anında büyütmek; long tasfiyesinde küçültmek ve 72 saatlik denge testte zarar veriyor.
Portföy düzeyinde etki çok küçük.

## CROWD'dan bağımsız likidasyon bacakları (plan eki 2, commit 258ac518; `tools/liquidation_indep.py`, ham `raw/liquidation_indep.json`). **Kabul: 0 / 2.**
| bacak | işlem | tek başına Sharpe KURMA / TEST | CROWD korelasyonu K / T | üçlüye eklenince (temel 1.73 / 2.12) |
|---|---|---|---|---|
| X1 C1, CROWD boştayken | 70 | 1.74 / **−1.38** | 0.04 / 0.07 | 2.31 / **1.46** |
| X2 C3 funding yakıtı | 193 | 0.70 / 0.14 | −0.09 / 0.23 | 1.89 / 1.90 |
X1–X2 korelasyonu 0.41. Okuma: CROWD'la örtüşmeyen kısım gerçekten ilişkisiz ama TEST'te kaybediyor (X1 −1.38); X2 TEST'te ~0. Likidasyon sinyallerinin değeri
CROWD'la aynı yöne düştüğü anlardan geliyor; bağımsız bir likidasyon bacağı bu veriyle bulunamadı.

## Dış eleştiri 1 + 5: kısa tutmalı kaskad dönüşü ve Senaryo A (plan `PLAN_cascade_short.md`, commit f708ded7; `tools/cascade_short.py`, ham `raw/cascade_short.json`). **Kabul: 0 / 4.**
| kural | KURMA n / bps / rastgele | TEST n / bps / rastgele | birleşik t / p |
|---|---|---|---|
| R1 1 saat tut | 208 / −11.8 / −10.7 | 284 / −8.7 / −11.2 | −0.95 / 0.31 |
| R2 2 saat tut | 199 / −8.3 / −10.8 | 259 / −9.8 / −11.4 | −0.45 / 0.30 |
| R3 kaskad öncesi fiyata dönüş hedefi, simetrik stop | 170 / −21.5 / −9.2 | 208 / +5.7 / −11.9 | 0.22 / 0.20 |
| R3A R3 + Senaryo A (OI sert düştü + kalabalık döndü) | 38 / **−57.2** / −3.8 | 60 / **−32.4** / −2.0 | **−2.01** / 0.99 |
Okuma: saatlik olay tespitiyle 1–2 saatlik dönüş de, kaskad öncesi fiyata dönüş hedefi de çalışmıyor (maliyet sonrası ~rastgele). Eleştirinin "gerçek dip" tanımı
(Senaryo A) ise tersine çalışıyor: OI temizlenip kalabalık short'a döndükten sonra long açmak iki dönemde de belirgin zararlı (t −2.0). Kalabalık pes ettiğinde
dip gelmiyor, düşüş sürüyor; C1 (kalabalığa karşı devam) ile tutarlı. Kalan boşluk: 5 dakikalık olay tespiti (saat içinde biten dönüşler) — test edilmedi.

## CROWD pozisyonu içinde likidasyonla yönetim (plan `PLAN_crowd_liq_manage.md`, commit 6a826547; `tools/crowd_liq_manage.py`, ham `raw/crowd_liq_manage.json`). **Kabul: 0 / 2.**
İlk koşu saat dilimi karşılaştırma hatasıyla düştü (sonuç üretmedi), düzeltilip yeniden koşuldu.
| | olay günü | Sharpe KURMA / TEST | ek getiri KURMA / TEST |
|---|---|---|---|
| CROWD-F1 | — | 0.84 / 2.00 | — |
| L-ADD inat → × 1.5 (risk eşitli) | 105 | 0.93 / 1.97 | +3.4 / +3.6 puan |
| L-EXIT teslimiyet → kâr al | 5 | 0.85 / 2.13 | +0.7 / +2.0 puan |
Okuma: ekleme ek getiri üretiyor ama risk eşitlenince Sharpe'a katkısı yok; kâr alma 16 ayda yalnız 5 kez tetiklendi (anlamlı ölçüm yok). Kayda değer fark yok.
