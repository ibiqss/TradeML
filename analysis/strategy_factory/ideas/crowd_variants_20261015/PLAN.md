# CROWD_MA200 varyantlarının ekonomik karşılaştırması — ön kayıt (2026-10-15, sonuçlar hesaplanmadan)

Amaç: CROWD_MA200'ün daha önce ayrı araçlarda, farklı ayarlarla denenmiş varyantlarını tek motorda, aynı maliyet ve aynı dönemlerle,
**eşit risk** üzerinden karşılaştırıp ekonomik getiriye göre forward'a eklenecek varyantı seçmek. Ana kural (BASE) forward'da değişmez;
seçilen varyant ayrı bir forward kaydı olur. Bütün dönemler daha önce görülmüş → keşif düzeyi; ~10 varyant arasından seçim yanlılığı var.
Araç `tools/crowd_variants.py`. Veri: refresh_20261014 (Binance, 2026-10-14'e kadar), crowd_xex_bybit_20261013 (Bybit hesap oranı).

## Motor
`tools/crowd_basket.daily_book`: her gün 00:00 UTC karar, coin başına ağırlık × 1/3 özsermaye, 24 saat tutma, 10 bps/taraf ağırlık değişiminde,
gerçek funding. Ağırlık birimi: BASE'te tam = 1, yarım = 0.5.

## Varyantlar (hepsi BASE'in z24 / 200g SMA tanımıyla)
- BASE: CROWD_MA200 (SMA tersine yarım boyut).
- P1: SMA filtresi yok (tam boyut her iki yönde).
- Q0: SMA tersine 0 (yalnız trendle aynı yönde kalabalığa karşı).
- INVVOL: BASE × clip(son 365 günün 30g günlük oynaklık medyanı / son 30g oynaklık, 0.5, 2) (crowd_risk tanımı).
- CONV: BASE × clip(|z24|, 0.5, 1.5) (crowd_strategy_opt X3 cap 1.5).
- XF: Binance ve Bybit z24 aynı yönde aşırıysa işlem (agent_crowd_xex XF).
- XC: Binance + Bybit z ortalamasının 24s ortalaması ile aynı kural.
- Q0_INVVOL, Q0_CONV, XF_INVVOL: iki değişikliğin birleşimi.

## Risk eşitleme ve dönemler
Seçim 2022-03-01 → 2025-11-01; test 2025-11-01 → 2026-10-14 (defalarca incelendi; temiz değil); son 3 ay 2026-07-14 → 2026-10-14.
Her varyantın günlük getirisi, seçim döneminde BASE ile aynı günlük oynaklığa gelecek sabit bir katsayıyla ölçeklenir (katsayı yalnız seçimden).
Raporlanan (ham ve risk eşitli): toplam getiri, yıllık getiri, Sharpe, maks düşüş, Calmar, yıl kırılımı, ortalama brüt maruziyet, yıllık
maliyet+funding; ayrıca en iyi 5 gün çıkarılınca getiri (kazancın birkaç güne bağımlılığı).

## Seçim kuralı (yalnız seçim dönemi)
Seçilen = seçim döneminde risk eşitli Calmar'ı (yıllık getiri / |maks düşüş|) en yüksek varyant; eşitlikte Sharpe. Seçilen BASE'ten farklıysa
ve seçim Calmar'ı BASE'ten en az %10 yüksekse forward'a ayrı kayıt olarak eklenir; aksi halde yalnız BASE devam eder.
Test ve son 3 ay yalnız betimleyicidir (seçimi değiştirmez); testte BASE'ten belirgin kötüyse bu açıkça yazılır.
