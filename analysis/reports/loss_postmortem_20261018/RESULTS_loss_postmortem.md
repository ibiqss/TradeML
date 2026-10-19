# Kayıp otopsisi: CROWD ve K2C4 nerede, neden kaybediyor (2026-10-18, betimleyici)

Araç `tools/loss_postmortem.py`; ham `raw/loss_postmortem.json`, işlem listeleri `raw/crowd_trades.csv`, `raw/k2c4_trades.csv`. Gerçek ücret profili
(USDT + BNB). Buradan çıkan her düzeltme post-hoc'tur; test için ayrıca ön kayıt gerekir.

## CROWD (611 işlem; coin başı 1/3, özsermaye cinsinden)
İsabet %39; ortalama kazanç +236 bps, ortalama kayıp −85 bps (pozitif çarpık: az ama büyük kazanç). Toplam kayıp −%318, toplam net +%247.

Kayıp türleri (kayıpların payı):
| tür | işlem | kayıp | pay | ortalama süre | tanım |
|---|---|---|---|---|---|
| testere / maliyet | 300 | −%196 | **%62** | 3.8 g | fiyat bize karşı < 1σ; sinyal açılıp kısa sürede sönüyor |
| trend aleyhe | 60 | −%97 | %30 | 2.1 g | fiyat ≥ 1σ bize karşı (kalabalık bu kez haklı) |
| şok | 12 | −%25 | %8 | 6.8 g | kaybın ≥ %60'ı tek günde, o gün ≥ 3σ |

Süreye göre: 1 gün −39 bps (151 işlem), 2–3 gün −26 (173), 4–7 gün +16 (144), 8–14 gün +105 (86), > 14 gün +419 (57; isabet %89).
→ Kâr uzun süren aşırılıklardan, kayıp kısa ömürlü sinyallerden geliyor (süre ancak sonradan bilinir).
Aşırılık büyüklüğü (girişte z): 0.5–0.75 → 305 işlem, +18 bps ortalama, kayıpların yarısı; 0.75–1 → +63; 1–1.5 → +76; > 1.5 → −5 (22 işlem).
200 günlük ortalamayla aynı yön (tam boyut) +65 bps, karşı yön (yarım boyut) +18 bps. Trend (TSMOM) aynı yönde +54, karşı −22 değil +22 bps.
Girişten 24 saat sonra kalabalık büyümeye devam etmiş: kazananlarda %62, kaybedenlerde %51. Yıllara göre ortalama: 2022 67, 2023 61, 2024 23, 2025 16, 2026 38 bps.
Daha önce test edilmiş düzeltmeler (eşik, pencere, histerezis, min tutma, inançla boyut, yön filtresi, ters oynaklık) önceden konan barı geçmemişti.

## K2C4 (110 işlem)
İsabet %47; ortalama kazanç +%9.1, kayıp −%2.5. Stop 52 işlem (ort. −%2.7), süre dolumu 58 (ort. +%8.1). Stopun ötesinde boşluk (gap) yok (model).
En kötü 8 işlemin 7'si short, 6'sı C4; 2022 ağırlıklı. Eşzamanlı pozisyon günlerin %82'sinde 0, %13'ünde 1, %5.5'inde ≥ 2; ama en kötü günler
çoğunlukla 3–4 aynı yönlü short'un birlikte stop olduğu günler: 2022-06-23/24 (BTC/ETH/SOL C4 short, −%4.8 / −%2.4), 2025-04-11/12 (4 short; −%3.6 / −%2.3).
"En kötü gün" 2022-11-10 (−%9.4) bir kayıp değil: tek açık pozisyon SOL K2 short'u FTX sonrası sıçramada geri verdi, işlem +%24.6 ile kapandı.

## Portföy düşüş dönemleri (CROWD + K2C4 eşit risk, %20 yıllık oynaklıkta)
| dönem | derinlik | sualtı | CROWD / K2C4 payı | BTC | okuma |
|---|---|---|---|---|---|
| 2022-11-09 → 12-21 | −%14.3 | 114 g | −3.1 / −11.7 | −%8.9 | FTX haftası; K2C4 kazanan short'unun dalgalanması + sonraki short'lar |
| 2025-11-21 → 2026-01-21 | −%10.9 | 75 g | −6.7 / −4.6 | +%2.1 | yatay, iki bacak birlikte |
| 2024-08-08 → 11-06 | −%9.9 | 206 g | −10.3 / 0.0 | +%25.9 | boğa koşusu; CROWD (SOL −6.1, ETH −3.9) |
| 2022-06-22 → 07-12 | −%9.4 | 139 g | −0.7 / −9.0 | −%3.7 | 3 eşzamanlı C4 short stop |
| 2024-02-28 → 04-10 | −%7.0 | 82 g | −3.4 / −3.8 | +%21.2 | boğa koşusu |
| 2025-03-03 → 04-13 | −%6.8 | 70 g | −2.3 / −4.6 | −%9.5 | Nisan 2025 gümrük çöküşü; 4 short stop |

## Özet nedenler
1. CROWD'un kayıplarının çoğu (%62) felaket değil, testere: zayıf aşırılıkta (z 0.5–0.75) açılıp 1–3 günde sönen sinyaller.
2. CROWD'un büyük düşüşleri güçlü boğa koşularında (2024 Mart, 2024 Ağustos–Kasım): karşıt short'lar yükselişe karşı kalıyor.
3. K2C4'ün büyük düşüşleri aynı yönde birden fazla coin'de eşzamanlı short (tek bir makro bahis) ve sert sıçramalar.
Yeni ve denenmemiş tek düzeltme adayı: K2C4'te aynı yönlü eşzamanlı pozisyonları sınırlamak / küçültmek (ön kayıt gerekir; olay sayısı az).

## Filtre testi (plan `PLAN_crowd_filters.md`, commit 3cd37b90; araç `tools/crowd_filters.py`, ham `raw/crowd_filters.json`)
Risk eşitli, gerçek ücret. Seçim dönemi filtre seçiminde kullanıldı (örneklem içi); son 11 ay bu filtreler için ilk kez açıldı.

| varyant | işlem | seçim Sharpe (yarılar) | son 11 ay Sharpe (toplam, DD) | son 3 ay | + K2C4 seçim / 11 ay | kabul |
|---|---|---|---|---|---|---|
| BASE (eşik 0.5) | 616 | 1.56 (2.15 / 0.81) | 1.55 (+%59.3, −17.0) | +%5.7 | 2.05 / 2.03 | — |
| **F1 eşik 0.75** | 579 | **1.85 (2.58 / 0.87)** | **1.64 (+%64.5, −21.9)** | +%9.1 | **2.21 / 2.09** | **EVET** |
| F2 trend karşıtı yok | 548 | 1.45 (2.04 / 0.65) | 1.63 (+%67.1, −17.4) | +%6.3 | 1.79 / 2.07 | hayır |
| F3 ikisi | 521 | 1.58 (2.23 / 0.67) | 1.77 (+%75.1, −20.6) | +%10.8 | 1.86 / 2.18 | hayır |
Yıllık Sharpe F1: 2022 2.22, 2023 3.12, 2024 1.48, 2025 0.72, 2026 1.35 (BASE 1.63, 2.86, 1.25, 0.61, 1.47).
Okuma: zayıf aşırılıkları (z 0.5–0.75) atmak kuralı geçti; ama seçimdeki +0.29 örneklem içi, gerçek kanıt son 11 aydaki +0.09 ve iki yarının ikisinde de
iyileşme. Son 11 ay DD'si daha derin (−21.9 vs −17.0) ve 2026 yılı BASE'in biraz altında. Daha önceki CONV (boyut ∝ |z|) ile aynı yönde bulgu.
Trend filtresi (F2) seçimde zarar veriyor. Karar: F1 forward/paper adayı (BASE ile paralel izlenmeli); canlı kural değişikliği kullanıcının kararı.

Ek (betimleyici, `raw/crowd_trades.csv`): trend (TSMOM) karşıtı 170 CROWD işlemi toplam +%37.6. Girişten sonraki 14 günde trend bizim yöne dönenler
(95): isabet %49, ortalama +66 bps, toplam +%62.9 (en büyükleri dip dönüşleri: SOL 2022-12-30 +%17.3, BTC/ETH 2025-04 gümrük dibi, 2022 Haziran–Temmuz
dipleri). Dönmeyenler (75): isabet %21, −34 bps, toplam −%25.3. Dönüşü önceden bilmek mümkün olmadığı için F2 filtresi dönüş noktalarının büyük
kazançlarını da atıyor → seçimde zarar. Trend karşıtı CROWD long'ları fiilen yeni boğa trendine erken giriş.

Ek 2 (betimleyici, yalnız seçim dönemi): trend karşıtı 143 işlemin 38'inde trend işlem sürerken bizim yöne döndü (toplam +%91.7; dönüş günü
1–7. günlerde 30, 10–25. günlerde 8), 105'inde dönmedi (toplam −%46.6, ortalama süre 3.6 gün; ortalama kayıp daha 1. günün sonunda −23 bps, sonrası
küçük). "X gün içinde dönmezse çık" kuralının vazgeçeceği getiri (o günden sonraki net): 2. gün +%29.5, 3. gün +%26.3, 5. gün +%14.0, 7. gün +%1.7 —
hepsi pozitif, yani kural kayıptan çok kazanç kesiyor. Dönmeyenler zaten kalabalık sönünce kendiliğinden hızlı çıkıyor ve kaybı ilk günde yaşıyor.
Seçimde başarısız olduğu için son 11 ay açılmadı; kural önerilmiyor.

## Daha sert eşikler ve K2C4 eşzamanlılık sınırı (plan `PLAN_f1_aggr_k2c4_cap.md`, commit 62551d85; araç `tools/f1_aggr_k2c4_cap.py`, ham `raw/f1_aggr_k2c4_cap.json`)
| CROWD varyantı | seçim (yarılar) | son 11 ay (toplam, DD) | son 3 ay | BASE'e göre kabul |
|---|---|---|---|---|
| BASE 0.5 | 1.56 (2.15 / 0.81) | 1.55 (+%59.3, −17.0) | +%5.7 | — |
| F1 0.75 | **1.85 (2.58 / 0.87)** | **1.64** (+%64.5, −21.9) | +%9.1 | EVET (önceki test) |
| T100 eşik 1.0 | 1.49 (2.42 / 0.38) | 1.43 | +%3.4 | hayır |
| T125 eşik 1.25 | 1.35 (1.90 / 0.59) | 1.97 (+%92.8, −12.0) | −%2.8 | hayır |
| F1B 0.75 + güçlüde ×1.5 | 1.82 (2.67 / 0.74) | 1.62 | +%7.8 | hayır |
| K2C4 varyantı | işlem | seçim (yarılar), DD | son 11 ay | kabul |
| K2C4 | 110 | 1.46 (1.77 / 1.07), −12.0 | 1.84 | — |
| KC1 aynı yönde en çok 1 | 84 | 1.21 (1.36 / 1.09), −19.0 | 1.51 | hayır |
| KC2 en çok 2 | 108 | 1.54 (1.89 / 1.09), −12.4 | 1.74 | hayır |
| KS boyut 1/(1+açık) | 110 | 1.46 (1.70 / 1.19), −14.0 | 1.83 | hayır |
Portföy (eşit risk, BASE'in seçim riskinde): BASE + K2C4 2.05 / 2.03; **F1 + K2C4 2.21 / 2.09** (DD −20.8 / −15.0); F1 + KC2 2.25 / 2.04; F1B + K2C4 2.24 / 2.06.
Okuma: eşiği 0.75'in üstüne çekmek iyi günleri de atıyor (z 0.75–1.5 en kârlı bölge); T125'in son 11 ayı tek dönem gürültüsü (seçim 1.35). K2C4'te aynı
yönlü eşzamanlı short'lar en kötü günleri yaratıyor ama aynı kümelenme çöküşlerde en iyi günleri de yaratıyor; sınır ikisini birden kesiyor, risk eşitli
DD'yi azaltmıyor. Sonuç: F1 (0.75) tek kabul; K2C4 olduğu gibi kalır.

## CROWD-F1 risk katmanı (plan `PLAN_crowd_risk_layer.md`, commit 7134a025; araç `tools/crowd_risk_layer.py`, ham `raw/crowd_risk_layer.json`). **Kabul: 0 / 3.**
| varyant (risk eşitli) | seçim Sharpe (yarılar) / DD | son 11 ay Sharpe (toplam) / DD | en kötü gün | + K2C4 seçim / 11 ay |
|---|---|---|---|---|
| F1 | 1.85 (2.58 / 0.87) / −22.1 | 1.64 (+%58.5) / −20.2 | −6.74 | 2.21 / 2.09 |
| R1 üçü aynı yöndeyse × 0.6 | 1.74 (2.41 / 0.82) / −21.2 | 1.27 (+%36.6) / −21.4 | −8.68 | 2.11 / 1.86 |
| **R2 günlük 2σ stop** | 1.84 (2.47 / 1.00) / **−19.6** | **1.69** (+%60.5) / **−18.5** | **−5.93** | 2.21 / 2.12 |
| R3 günlük 2σ kâr al | 1.82 (2.46 / 1.04) / −22.2 | 1.39 (+%45.4) / −22.4 | −7.53 | 2.27 / 1.86 |
Okuma: korelasyon tavanı ve kâr al zararlı. Oynaklık-ölçekli günlük stop (R2) Sharpe'ı korurken (−0.01 / +0.05) DD'yi iki dönemde de sığlaştırıyor (−2.5 / −1.7 puan)
ve en kötü günü küçültüyor; ön kayıtlı Sharpe kuralı (+0.05 her iki dönem, yarılar) sağlanmadı (ilk yarı 2.58 → 2.47). Sabit % stoplar DD'yi artırmıştı; σ-ölçekli
ve günlük sıfırlanan stop bu sorunu taşımıyor. Kaldıraçlı kullanımda DD sigortası olarak paper adayı.
