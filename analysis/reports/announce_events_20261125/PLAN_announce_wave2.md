# Duyuru olayları dalga 2 — KRW fade funding kuralı, delist short kuyruk sınırı — ön kayıt (2026-11-25, varyant sonuçlarından önce)

Önceki: [RESULTS_announce_events.md](RESULTS_announce_events.md) (0 / 3, commit 6aca2989). **Veri görüldü:** olay listeleri ve temel kuralların
sonucu biliniyor. Bu yüzden bu çalışmanın en iyi sonucu yalnız **PAPER-İZLEME, sıfır ağırlık**; ağırlık kararı ileri veriyle verilir. Defter
kayıtları `posthoc=True`, bayrak `DATA_SEEN`. Eşikler aşağıda sabit; sonuç görüldükten sonra değiştirilmez, ek varyant eklenmez.

Olaylar, giriş, BTC hedge, maliyet kovaları, gerçek funding, rastgele kontrol (girişten 7–45 gün önce / sonra, 200 çekiliş) ve dönem
ilk çalışmayla aynı (`tools/announce_events.py`, aynı tohum). Funding oranı her zaman **saatlik eşdeğer** olarak okunur: oran / önceki
ödemeden bu yana geçen saat (Binance aralığı 1, 4 ya da 8 saat).

## A. KRW_LIST_FADE (72 saat) — funding yükü
Mekanizma: pompadan sonra short kalabalığı büyüyünce funding short'a çok pahalıya geliyor. Beklenen dönüş 72 saatte yüzde birkaç; short'un
saatte %0.1'den fazla ödemesi (günde %2.4) bu getiriyi taşıma maliyetiyle siler. Eşik bu taşıma hesabından, tek değer.
| varyant | kural |
|---|---|
| K1 GİRİŞ_ATLA | girişten önceki son ödenen funding (saatlik eşdeğer) ≤ −%0.1 ise olay atlanır |
| K2 FUNDING_ÇIKIŞ | pozisyon açıkken bir ödemenin saatlik eşdeğeri ≤ −%0.1 olursa o ödemeden sonraki ilk saat açılışında çıkılır (o ödeme dahil ödenir) |
| K3 ikisi | K1 + K2 |
Not: K1 girişte çoğu zaman yalnız 0–1 ödeme görür; etkisinin küçük olması beklenir. Asıl test K2.

## B. DELIST_SHORT (≤ 7 gün) — kuyruk sınırı
Mekanizma: spot kalkınca perp'te kalan short kalabalığı sıkışabiliyor (ALPACA 20×). Delist short'u ancak kaybı sınırlıysa işlenebilir.
| varyant | kural |
|---|---|
| D_STOP30 / D_STOP50 / D_STOP100 | coin fiyatı girişin %30 / %50 / %100 üstüne çıkınca stop |
Stop dolumu **1m veriyle**: eşiği ilk aşan 1m mumunun kapanışı ile eşik fiyatından kötü olanı, üstüne ek %0.5 kayma (delist öncesi ince defter).
Fiyat stop'u eşiğin üstünde açılırsa (boşluk) açılış fiyatından dolar. Funding stop anına kadar sayılır. 1m: Binance Vision aylık 1m USD-M klines,
yalnız delist olaylarının giriş → çıkış ayları → `data/snapshots/announce_wave2_20261125`.
Üç stop seviyesi **plato** olarak okunur: tek seviyenin iyi olması yetmez.

## Kapılar
Her varyant için ilk çalışmadaki 6 kapı (n ≥ 30, haftalık kümeli p ≤ 0.10, BH q ≤ 0.20 bu 6 varyant üzerinde, rastgele kontrol p ≤ 0.10 —
kontrol aynı kuralı rastgele saatlere uygular —, 2× maliyet ve en iyi 5 hariç > 0, 2024+ ortalama > 0) ve ayrıca:
- **A:** varyant, temel KRW_LIST_FADE'den olay başına ortalamada iyi (eşleştirilmiş fark > 0) ve F1 + varyant (eşit risk) test Sharpe'ı
  F1 yalnızdan düşük değil.
- **B:** üç stop seviyesinin üçü de 6 kapıyı geçerse PAPER-İZLEME (birincil D_STOP50, ortadaki). Biri ya da ikisi geçerse RED (plato yok).
  En kötü olay kaybı ≥ −(stop + %15) olmalı (dolum modeli kontrolü).
Betimleyici: yıl kırılımı, stop tetiklenme sayısı ve ortalama kayma, K2'de ortalama tutma süresi, sepete küçük ağırlıkla katkı.

## Araç ve çıktı
`tools/announce_wave2.py` (ilk araçtaki olay, `trade`, kontrol ve istatistik fonksiyonlarını içe aktarır; kopyalamaz) + `tests/test_announce_wave2.py`.
`RESULTS_announce_wave2.md`, `raw/announce_wave2.json`, `raw/wave2_events.csv`. Defter: `ANN2_K1_SKIP`, `ANN2_K2_FEXIT`, `ANN2_K3_BOTH`,
`ANN2_D_STOP30`, `ANN2_D_STOP50`, `ANN2_D_STOP100` (posthoc, DATA_SEEN).

## Geçerse sonraki adım (ayrı onay)
Duyuru takibi + sıfır ağırlıklı paper kaydedici (Upbit ve Binance duyuru API'leri saatlik okunur, giriş T + 1 saat). Canlı yok.
