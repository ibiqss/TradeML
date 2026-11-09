# Plan — büyük hareketler, kalabalık verisiyle yeni ayaklar (2026-11-09; sonuçlardan önce yazıldı)

**Soru.** Kalabalık ve büyük hesap verisi eklenince F1'in dışında yeni bir ayak çıkıyor mu?

**Görülen.** `PLAN_big_move.md` sonuçları görüldü (COIL_BREAK PAPER-İZLEME; diğer üç kural RED; koşul taraması). COIL_BREAK kuralı değiştirilmez. Aşağıdaki kurallar o sonuçlar görüldükten sonra yazıldı, en iyi sonuç PAPER-İZLEME olabilir. Son 11 ay bağımsız değildir.

Tanımlar (σ, 72 s ufuk, BÜYÜK, P(x), boyut, tek pozisyon) ve dönemler `PLAN_big_move.md` ile aynıdır. Araç `tools/big_move_crowd.py`, testler `tests/test_big_move_crowd.py`. Parametre aramak yok.

**Girdiler.** z = `z24` (F1'in kullandığı global oran z'si). top = `toptrader_z`'nin 24 s ortalaması. Büyük hesap verisi 2023-01-14'te başlar ve yüzdelik için 120 gün ister; eksik gün sinyal üretmez. Bu yüzden TOP_VS_RETAIL'in half1'i kısadır.

## Aşama 1 — koşul taraması
Dört özellik: z, top, ayrışma (top − z), 72 s kalabalık değişimi (z − 72 s önceki z). Her biri P ≤ 0.20 ve P ≥ 0.80; 8 koşul. Hareket ve yön ölçümü, bootstrap, BH ve yön kapısı `PLAN_big_move.md` ile aynı. Kapıyı geçen koşul POST-HOC olarak aynı işlem kuralına girer.

## Aşama 2 — önceden sabit 4 kural

| kural | mekanizma | koşul | yön |
|---|---|---|---|
| BREAK_AGAINST | kalabalığın ters tarafına kırılım tasfiyeyle beslenir | COIL_BREAK sinyali ve \|z\| ≥ 0.5 ve kalabalık kırılımın tersinde | kırılım yönü |
| IDLE_BREAK | kalabalık taraf seçmemişken gelen kırılım yeni bilgi içerir; F1 bu günlerde boştadır | kapanış önceki 20 günün dışında ve \|z\| < 0.75 | kırılım yönü |
| TOP_VS_RETAIL | büyük hesaplar küçük hesaplardan ayrışınca büyük hesap haklıdır | P(top − z) ≥ 0.80 long, ≤ 0.20 short | büyük hesap tarafı |
| CROWD_COIL | sakin piyasada yığılmış taraf oynaklık gelince sıkışır | P(`rv7_rv90`) ≤ 0.20 ve \|z\| ≥ 0.75 | −işaret(z) |

Betimleyici (karar yok): COIL_BREAK işlemleri kalabalık durumuna göre ayrılır: karşı (\|z\| ≥ 0.5 ve kırılımın tersinde), aynı (\|z\| ≥ 0.5 ve kırılım yönünde), boşta (\|z\| < 0.5).

## Karar
`PLAN_big_move.md` beş ölçütü, dört kuralın ailesinde BH. Ek olarak:

**F1 kopyası:** seçim döneminde F1 ile korelasyon ≥ 0.60 olan aday yeni ayak sayılmaz, PAPER-İZLEME alamaz (F1 varyantı olarak ayrıca değerlendirilir).

Her aday için `research_core.contribution`. Geçen aday ayrı paper bacağı olarak önerilir; sunucu değişikliği kullanıcı onayı ister.
