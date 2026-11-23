# XSM_STOP50 ve XSM_CHAND_4S — dakikalık stop dolumuyla yeniden ölçüm — ön kayıt (2026-11-23)

Kaynak: `smart_stops_20261123` (plan, araç ve sonuç commit'lenmemiş; DATA_SEEN). Orada stoplar günlük mumla tetiklenip **seviyeden + 5 bps**
doluyor. `gaps_20261123` / `nl_stops_20261123`'te gerçek stop kaymasının alt coinlerde çok daha büyük olduğu görüldü. Bu çalışma kuralları
değiştirmez; yalnız dolum fiyatını dakikalık veriden yeniden hesaplar.

## Kurallar (değişmez, `tools/smart_stops_study.py` fonksiyonlarıyla)
- `XSM_NOSTOP`, `XSM_STOP50` (giriş ±%50 sabit stop), `XSM_CHAND_4S` (4 × σ30 Chandelier iz süren stop, en çok %50; seviye yalnız gün kapanışından
  sonra güncellenir). Haftalık 7 günlük bacaklar, taker 5 bps, gerçek funding, delist cezası aynı.

## Dolum modeli (tek değişiklik)
Tetik günü t'de, 1 dakikalık son fiyat mumlarında stop seviyesini ilk geçen dakika:
- long bacak: `a = min(seviye, dakika açılışı)`, `dolum = a − 0.5 × max(0, a − dakika düşüğü)`; short bacak simetrik.
  Gün açılışında boşluk (i > 0) bu modelde ilk dakikanın açılışı olarak yer alır.
- 5 bps `STOP_SLIP` kaldırılır (kayma modelde); taker 5 bps çıkış ücreti kalır.
- Sınır (karara girmez): dolum = dakikanın düşüğü / yükseği.
- Dakikalık veri yoksa o tetik günlük modelle kalır ve sayılır.

## Veri
Tetik günleri iki geçişte bulunur: (1) günlük modelle STOP50 ve CHAND_4S'in tetiklendiği (coin, gün) çiftleri → (2) bu günlerin 1m son fiyatı
(Vision günlük arşivi, doğrudan `data.binance.vision`) → `data/snapshots/xsm_stops_20261123/` (sha256 manifest). Dakikalık dolum bir stopun
tetik gününü değiştirmez (aynı günün düşüğü / yükseği), yalnız fiyatı.

## Karar (önceden yazılı)
- **XSM_STOP50 paper risk kuralı olur**, eğer dakikalık orta dolumda: Sharpe ≥ NOSTOP Sharpe − 0.05 **ve** en kötü gün NOSTOP'a göre en az 10 puan
  daha iyi. (CROWD'daki 4σ felaket stopu mantığı: ucuz kuyruk sigortası.)
- **XSM_CHAND_4S paper'da gölge olarak izlenir**, eğer dakikalık orta dolumda STOP50'ye (dakikalık) göre eşleştirilmiş Sharpe kazancı > 0 ve
  P(kazanç ≤ 0) ≤ 0.20; değilse bırakılır. Resmi statü her durumda RED / posthoc kalır (kaynak çalışma kapıyı geçmedi).
- Betimleyici: tetik sayısı, tetik başı ek kayma (bps), en kötü gün / ay, DD, yıllık Sharpe, son 3 ay, G + 0.5 × XSM etkisi.

## Araç ve çıktı
`tools/xsm_stops_minute.py` (+ `tests/test_xsm_stops_minute.py`); `RESULTS_xsm_stops.md`, `raw/xsm_stops.json`, `raw/xsm_stops_daily.csv`.
Defter: `XSM_STOP50_M1`, `XSM_CHAND_4S_M1` (`posthoc: true`, `REMEASURE_FILLS`).
