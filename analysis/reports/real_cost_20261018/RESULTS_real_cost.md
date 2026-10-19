# Gerçek Binance ücretleriyle yeniden ölçüm (2026-10-18)

Kaynak: binance.com/en/fee/futureFee (2026-10-18 okundu). Normal kullanıcı USDT pariteleri maker %0.020 / taker %0.050; BNB ile %0.018 / %0.045;
USDC pariteleri kampanya maker %0.000 / taker %0.040 (BNB ile %0.036). Kayma: emir defterinde ±%0.2 içinde BTC ~38 M $, ETH ~20 M $, SOL ~4.3 M $
(her taraf, `orderbook_context`); ~300 $ emirde maliyet ≈ ücret + yarım spread (SOL ~0.5 bps, BTC/ETH ~0).
Araç `tools/real_cost_reeval.py`; ham `raw/real_cost_reeval.json`. Araştırma modüllerindeki varsayılanlar değiştirilmedi (eski sonuçlar yeniden üretilebilir).

| profil | CROWD seçim / 11 ay | K2C4 seçim / 11 ay | TREND_LONG | CROWD + K2C4 seçim / 11 ay | üçlü seçim / 11 ay / 3 ay |
|---|---|---|---|---|---|
| eski (maker 2, yedek 6, K2C4 20 bps gidiş-dönüş) | 1.56 / 1.55 | 1.42 / 1.75 | 1.32 / 0.60 | 2.01 / 1.99 | 2.16 / 1.78 / +%16.2 |
| gerçek USDT (2 / 5.5 / 11) | 1.56 / 1.55 | 1.46 / 1.83 | 1.32 / 0.60 | 2.04 / 2.03 | 2.18 / 1.80 / +%16.3 |
| gerçek USDT + BNB (1.8 / 5.0 / 10) | 1.56 / 1.55 | 1.46 / 1.84 | 1.32 / 0.60 | 2.05 / 2.03 | 2.19 / 1.81 / +%16.3 |
| USDC kampanya + BNB (0 / 4.1 / 8.2; yalnız maliyet etkisi) | 1.60 / 1.59 | 1.47 / 1.85 | 1.34 / 0.63 | 2.08 / 2.07 | 2.22 / 1.85 / +%16.8 |

Okuma: taker maliyetini ~2 kat fazla varsayıyorduk ama bizim stratejilerimiz az işlem yaptığı için etkisi küçük (üçlü seçim +0.03, K2C4 +0.04).
CROWD zaten gerçeğe yakın limit emir modeliyle ölçülüyordu. USDC sıfır maker ücreti CROWD'a +0.04 Sharpe ekler (USDC fiyat / funding farkı ayrıca ölçülmeli).
Yüksek frekanslı kurallarda (1h MA vb.) fark büyük: SOL MA7/MA25 4.5 yılda eski maliyetle +%16, gerçek taker'la ~+%180 (kural grafikten seçildi; kanıt değil).

## USDC pariteleri vs USDT pariteleri (2024-01-04 → 2026-10-14)
Veri `data/snapshots/usdc_perps_20261018` (`tools/fetch_usdc_perps.py`), karşılaştırma `tools/usdc_vs_usdt.py`, ham `raw/usdc_vs_usdt.json`.

| | BTC | ETH | SOL |
|---|---|---|---|
| funding yıllık % (USDC / USDT), 8 saatlik korelasyon | 6.92 / 6.85, 0.85 | 6.48 / 6.87, 0.82 | 5.11 / 4.64, 0.89 |
| iki parite arası fiyat farkı bps: medyan, %5–%95, son 12 ay medyan | −0.3, −10…+7, −2.8 | −0.3, −10…+7, −2.8 | −0.2, −10…+8, −3.0 |
| günlük getiri korelasyonu / günlük takip hatası | 0.9999 / 3.4 bps | 1.0000 / 3.2 bps | 1.0000 / 3.9 bps |
| medyan günlük hacim M $ (USDC / USDT) | 1662 / 14286 | 1157 / 9524 | 254 / 2714 |
| ±%0.2 derinlik M $ her taraf, son 30 gün (USDC / USDT) | 20.7 / 50.4 | 10.4 / 25.1 | 1.36 / 4.72 |
| CROWD temel kitap yıllık % (USDC / USDT), fark | 11.66 / 11.76, −0.11 | 16.59 / 16.64, −0.05 | 9.06 / 8.79, +0.27 |

Okuma: USDC pariteleri ekonomik olarak USDT ile aynı (getiri korelasyonu ~1, funding farkı yılda ±0.5 puan, CROWD kitabında fark ±0.3 puan/yıl).
Hacim ~8–10 kat düşük ama ±%0.2 derinlik (SOL 1.3 M $) ~300 $ emir için fazlasıyla yeterli. Kazanç yalnız ücrette: maker %0 (kampanya) → CROWD
seçim Sharpe ~+0.04. Operasyonel not: USDC pariteleri USDC teminat ya da Multi-Asset modu ister; kampanyanın bitiş tarihi bilinmiyor.
Canlı yürütücüyü USDC'ye geçirmek kullanıcının kararıdır (kod değişikliği + sembol + teminat).

## Risk seviyesi ölçeklemesi (açıklayıcı, `tools/risk_scaling.py`, ham `raw/risk_scaling.json`; gerçek ücret profili USDT + BNB)
Eşit riskli portföyün doğal yıllık oynaklığı: CROWD + K2C4 %13.6, üçlü %9.3. Hedef oynaklığa ölçekli, günlük yeniden dengeli, 2022-03 → 2026-10:

| hedef yıllık oynaklık | CROWD + K2C4: yıllık getiri / maks. DD / en kötü gün / en kötü ay | son 11 ay | üçlü: yıllık getiri / maks. DD / en kötü gün |
|---|---|---|---|
| %10 | %21.8 / −7.2 / −5.1 / −2.6 | %20.6 | %22.6 / −6.3 / −3.8 |
| %15 | %34.0 / −10.7 / −7.6 / −3.9 | %32.0 | %35.3 / −9.3 / −5.7 |
| %20 | %47.0 / −14.2 / −10.2 / −5.2 | %44.2 | %48.9 / −12.2 / −7.6 |
| %30 | %75.7 / −20.9 / −15.3 / −7.7 | %70.9 | %79.1 / −17.8 / −11.3 |
| %40 | %108.2 / −27.4 / −20.4 / −10.2 | %100.8 | %113.5 / −23.1 / −15.1 |
| %60 | %184.8 / −39.8 / −30.5 / −15.1 | %170.4 | %195.2 / −33.4 / −22.7 |
En uzun sualtı süresi her seviyede ~190–206 gün; kayıplı ay oranı %32–38. Kelly'nin önerdiği oynaklık ~%200+ (normal dağılım ve bilinen Sharpe varsayar;
anlamsız derecede agresif). Kuyruk: en kötü gün 2022-11-10 (FTX sonrası sıçrama; K2C4 short'ları −%9.4) = −9.8σ; −4σ ötesi 4.6 yılda 1 gün (normal
dağılımda ~0.05 beklenir). Uyarı: geçmiş Sharpe (~2) forward'da düşük çıkarsa aynı ölçekte DD orantısız büyür; risk seçimi kötümser Sharpe ile yapılmalı.

## Portföy düzeyinde oynaklık hedefleme, %40 riskte (plan `PLAN_portfolio_dvt.md`, commit 7e949bbc; araç `tools/portfolio_dvt.py`, ham `raw/portfolio_dvt.json`)
Düzeltme (sonuçtan önce fark edildi, ilk koşu atıldı): çarpan hedef %40'a göre hesaplandığı için %100'e yakın 2.0 tavanındaydı (fiilen statik); serinin kendi
seçim oynaklığına göre düzeltildi (çarpan medyanı P1 1.21, P2 1.18; tavanda P1 %8, P2 %17 gün).
| | seçim: yıllık / maks. DD / en kötü gün / Sharpe | son 11 ay: yıllık / maks. DD / en kötü gün / Sharpe | kabul |
|---|---|---|---|
| P0 statik | %134 / −21.9 / −15.1 / 2.32 | %88 / −18.0 / −7.3 / 1.86 | — |
| P1 portföy DVT | %132 / **−23.8** / **−8.3** / 2.29 | %123 / **−14.9** / −7.2 / **2.19** | hayır |
| P2 bacak + portföy DVT | %122 / −26.2 / −8.0 / 2.19 | %114 / −14.4 / −9.6 / 2.25 | hayır |
Okuma: DVT en kötü günü yarıya indiriyor (seçimde −15.1 → −8.3; kaldıraçta likidasyon riski için önemli) ve son 11 ayda hem DD'yi hem Sharpe'ı iyileştiriyor,
ama seçim döneminde maks. DD'yi derinleştiriyor (−21.9 → −23.8) → ön kayıtlı kural sağlanmadı. Düşüşler ani tek günlerden değil, haftalara yayılan dönemlerden
geliyor; DVT ani şokları küçültüyor, yavaş düşüşleri değil.
