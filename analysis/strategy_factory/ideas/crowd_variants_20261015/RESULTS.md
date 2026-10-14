# CROWD_MA200 varyantlarının ekonomik karşılaştırması — sonuçlar (2026-10-15; görülmüş tarih, betimleyici)

Plan: PLAN.md (commit ec24be41). Araç `tools/crowd_variants.py`; ham `crowd_variants.json`. Veri 2026-10-14'e kadar.
Motor kontrolü: BASE defteri `crowd_basket.daily_book` ile aynı (maks fark 1e-17). Hepsi risk eşitli (seçim dönemi günlük oynaklığı = BASE).

| varyant | ölçek | seçim yıllık % / Sharpe / maks DD / Calmar | test toplam % / Sharpe / maks DD | test, en iyi 5 gün hariç | son 3 ay |
|---|---|---|---|---|---|
| BASE | 1.00 | 51.8 / 1.42 / −25.3 / 2.05 | 52.1 / 1.42 / −17.8 | +0.8 | +4.4 |
| P1 (SMA yok) | 0.75 | 41.1 / 1.20 / −25.9 / 1.59 | 34.8 / 1.17 / −18.3 | −2.3 | +2.7 |
| Q0 (SMA tersine 0) | 1.12 | 50.1 / 1.38 / −25.1 / 2.00 | 63.5 / 1.55 / −15.0 | +3.3 | +5.8 |
| INVVOL | 0.91 | 48.9 / 1.36 / −25.1 / 1.94 | 79.5 / 1.86 / −18.4 | +11.5 | +6.5 |
| **CONV** | 0.88 | **56.4 / 1.51 / −25.8 / 2.19** | 60.1 / 1.52 / −18.9 | +1.0 | +3.3 |
| XF (Bybit onayı) | 1.15 | 38.2 / 1.13 / −23.5 / 1.63 | 78.4 / 1.84 / −15.4 | +13.2 | +11.8 |
| XC (Binance+Bybit z) | 0.99 | 49.1 / 1.36 / −23.5 / 2.09 | 54.3 / 1.47 / −16.6 | +0.3 | +6.9 |
| Q0_INVVOL | 1.02 | 46.9 / 1.32 / −27.0 / 1.74 | 90.6 / 1.93 / −17.3 | +12.2 | +5.6 |
| Q0_CONV | 1.00 | 52.7 / 1.44 / −26.6 / 1.98 | 81.6 / 1.80 / −13.5 | +9.1 | +6.2 |
| XF_INVVOL | 1.05 | 37.3 / 1.12 / −27.3 / 1.37 | 112.9 / 2.24 / −18.1 | +27.0 | +14.2 |

## Önceden yazılı karar
Seçim Calmar sırası: CONV 2.19, XC 2.09, BASE 2.05, Q0 2.00, … En iyi CONV, ama BASE'ten yalnız %7 yüksek (eşik %10) → **forward'a yeni varyant
eklenmez; yalnız BASE devam eder.**

## Okuma
- Seçim döneminde varyantlar arasında risk eşitlenince fark küçük (Calmar 1.4–2.2); en zayıflar P1 ve Bybit onaylı (XF) olanlar.
- Testte sıralama tersine dönüyor: seçimde en kötü olan XF_INVVOL testte en iyi (+113%, Sharpe 2.24). Bu, son 11 aya göre seçilirse geçmişe
  uydurma riski taşır: XF'in seçim yılları 2022 +33 / 2025 −8 (BASE +63 / −2). Hangi varyantın daha iyi olduğunu ancak forward gösterir.
- Kazanç birkaç güne bağlı: testte BASE en iyi 5 gün çıkarılınca +0.8%; oynaklığa göre boyutlandırma ve Bybit onayı bu bağımlılığı azaltıyor
  (+11 … +27%) — tek yapısal fark bu.
- Maliyet yılda ~5–8% (10 bps/taraf), funding ~0; Q0 maruziyeti ~%30 düşürüyor.
