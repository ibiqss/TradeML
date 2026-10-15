# CROWD kararları bağlama göre — sonuçlar (2026-10-15; görülmüş tarih, betimleyici)

Plan: PLAN.md (1666efc4) + altcoin eki (9a1726a1). Araçlar `tools/crowd_context.py` (P3, 15 değişken), `tools/crowd_context_all.py`
(U1 P3 kendi sinyali, U2 13 altcoin kendi sinyali, U3 13 altcoin BTC sinyali; coin + kesit bağlamı). Ham `crowd_context.json`, `crowd_context_all.json`.

**Önceden yazılı ölçütü (GA sıfırı dışlar + iki yarı aynı + coin tutarlılığı + BH q ≤ 0.10) geçen bağlam yok** — üç kümenin hiçbirinde.
BH q'lar 0.27–0.96; tek tek testlerin gücü yetmiyor.

Ama üç bağımsıza yakın kümede aynı yönde çıkan iki aile var (üst − alt üçte birlik, karar başı net bps; birim: tam ağırlık):
| bağlam | U1 P3 | U2 altcoin kendi | U3 altcoin BTC sinyali |
|---|---|---|---|
| volume_z (24s hacim z, yüksek = hacim patlaması) | **+29.8 [3, 54]**, yarılar +45/+14, 3/3 coin | +13.6 [−0, 26], +4/+23, %69 | **+28.9 [5, 52]**, +33/+25, %85 |
| abs_z24 (kalabalığın aşırılığı) | +19.2 [−2, 41], +29/+10, 3/3 | **+17.8 [5, 30]**, +35/+1, %69 | +3.2, karışık |
| breadth_crowd (diğer coinlerde de kalabalık aynı yönde aşırı) | +20.1 [−4, 43], +6/+23, 3/3 | **+21.3 [1, 41]**, +37/+0, %85 | +19.0 [−7, 45], −10/+33, %92 |
| others_z (diğer coinlerin ortalama kalabalık z'si) | +16.4, +11/+8, 3/3 | **+26.5 [4, 50]**, +39/+5, %85 | +24.4 [−3, 51], −13/+31, %85 |
| oi_72h_z (OI 72s artışı) | +16.0, +27/+5, 3/3 | −0.5 | +20.6 [0, 40], +3/+40, %69 |
Funding, top trader, taker akışı, trend, son 72s getiri, piyasa geneli funding: tutarlı bir şey yok.

Okuma: kalabalığa karşı işlem (a) hacim patlaması olan günlerde ve (b) kalabalık yalnız o coinde değil piyasa genelinde aşırıyken daha çok
kazandırıyor — tasfiye zinciri mekanizmasıyla uyumlu. Bunlar tek başına kanıt değil (çoklu test sonrası anlamsız); sonraki adım bu iki ailenin
nedensel (geçmiş yüzdelikli) boyut kuralı olarak ayrı ön kayıtla test edilmesi.
