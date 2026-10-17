# CROWD sıkışma anatomisi — olay çalışması (2026-10-17, betimleyici)

Araç `tools/crowd_anatomy.py`; JSON + grafik `anatomy/`. Olay: z24 ±0.5'i geçti (aynı yönde son olaydan ≥ 72 s sonra); 666 olay (kalabalık long 345,
kalabalık short 321), BTC/ETH/SOL 2022-03 → 2026-10. Yollar BİZİM yönümüzde işaretli (pozitif = karşıt işlem için iyi).

## Ortalama yol
| saat | −24 | −12 | 0 | +8 | +24 | +48 | +72 |
|---|---|---|---|---|---|---|---|
| getiri (bps, olay anına göre) | −335 | −153 | 0 | +5 | +12 | +28 | +30 |
| kalabalık z (kalabalık yönünde) | −0.04 | 0.52 | 0.98 | 0.90 | 0.74 | 0.60 | 0.52 |
| OI değişimi (bps) | −131 | −98 | 0 | +20 | ≈ −30 | −56 | ≈ −35 |
−24 saatteki −335 bps: fiyat olaydan ÖNCEKİ 24 saatte bizim yönümüzde %3.4 hareket etmiş (kalabalık long olayından önce fiyat düşmüş). Medyan getiri
olaydan sonra ~0; ortalama pozitif ve çarpık (birkaç büyük kazanç).

## Mekanizma okuması
1. Sert bir hareket (24 saatte ~%3.4) ve kaldıraç temizliği (OI −%1.3).
2. Perakende harekete karşı pozisyon açar (düşüşü alır / yükselişi shortlar): kalabalık z ~1'e çıkar, ilk ~8 saatte OI yeniden +%0.2 artar.
3. Sonraki ~8–30 saatte bu yeni pozisyonlar çözülür (OI −%0.5), fiyat ilk yönde biraz daha gider; tepe kazanç medyan ~19–20. saatte.
→ CROWD, perakendenin trende karşı koyduğu anlarda trendle gitmek demek (bu yüzden 24 saat tutma ve trend filtresi önemli).

## Kırılımlar (24 s / 48 s ortalama getiri, bps)
- Kalabalık long (biz short): +25 / +67, isabet %52. Kalabalık short (biz long): −3 / −14.
- Olay saati (UTC): 20–23 **+108 / +115**; 04–07 +16 / +26; 16–19 +18 / +14; 12–15 0 / +25; 00–03 −29 / +7; 08–11 −36 / −15.
- İlk 6 saatte OI artıyor: +17 / +61; azalıyor: +6 / −10 (ileriye bakar — işlem kuralı değil).
- Olaydan sonra z uzamaya devam ediyor (ileriye bakar): çok uzarsa +130 / +196, durursa −136 / −169 (eşzamanlı ilişki: perakende düşüşü almaya devam
  ettikçe fiyat düşmeye devam ediyor).
- Coin: SOL +44 / +74, BTC −2 / +13, ETH −5 / 0.

## Kitap bacakları (P3 limit emirli, tüm dönem)
- Yalnız LONG (kalabalık short'u söndür): seçim +%260 / Sharpe 1.50, son 11 ay +%3.6 / 0.31; yıllık 2022 −0.19, 2023 3.16, 2024 1.62, 2025 0.65, 2026 0.51.
- Yalnız SHORT (kalabalık long'u söndür): seçim +%47 / 0.53, son 11 ay +%53 / 1.55; yıllık 2022 1.84, 2023 −0.07, 2024 −0.15, 2025 0.21, 2026 1.37.
İki bacak rejime göre birbirini tamamlıyor: boğa yıllarında long bacağı, ayı yıllarında short bacağı kazandırıyor.

## Ek: oluşum aşamasında giriş (`anatomy/crowd_formation.json`, `tools/crowd_formation.py`)
Olay = z24 kalabalık yönünde ±k0'ı geçti (0.5'e ulaşacağı bilinmeden). k0 = 0.25: 698 olay, %70'i 24 saatte 0.5'e ulaşıyor; olaydan önceki 24 saatte fiyat
zaten karşıt yönde +313 bps gitmiş. Karşıt yönde ortalama yol 24 s +3 / 48 s +25 bps; 0.5'e ulaşanlar +66 / +105, ulaşmayanlar −148 / −166 (eşzamanlı:
kalabalık biriktikçe fiyat ilk yönde devam ediyor). İşlem (oluşum anında gir, 24 s tut, maker): karşıt erken seçim 0.05 / 11 ay −0.47; kalabalıkla seçim
−0.39 / −0.11. k0 = 0.0: karşıt erken 0.56 / −0.88; kalabalıkla −0.97 / 0.38. Oluşum anında girmek hiçbir yönde çalışmıyor; edge, aşırılık yerleştikten
sonra 00:00 kararlarında.
