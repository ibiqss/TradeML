# ETF akışı F1 katmanı olarak — sonuç (2026-11-20)

Plan `PLAN_f1_etf.md` (commit a328296b, sonuçlardan önce). Araç `tools/f1_etf.py`, testler `tests/test_f1_etf.py`. Ham `raw/f1_etf.json`,
`raw/f1_etf_daily.csv`. Pencere 2024-01-12 → 2026-10-10 (A: → 2025-10-31, B: 2025-11 →). Deneme defteri F1_ETF_P / F1_ETF_S1 (posthoc).
Plandan küçük sapma: S1'in arındırma regresyonu raporlanan ETF günleri yerine karar günleri üzerinde (önceki 120 gün, en az 60) kuruldu.

**Hüküm: 2 / 2 RED.**

| | toplam | DD | Sharpe | kazanç | P(≤0) | A / B | brüt oranı | eşit brütte Sharpe |
|---|---|---|---|---|---|---|---|---|
| F1 | +127.9 % | −22.1 % | 1.22 | — | — | — | 1 | — |
| **P: ETF kalabalık tarafında → ×0.5** | +123.7 % | −21.4 % | 1.23 | +0.006 | 0.46 | −0.004 / +0.018 | 0.95 | 1.23 |
| S1: fiyattan arındırılmış ETF | +123.3 % | −19.8 % | 1.31 | +0.084 | 0.18 | +0.107 / +0.073 | 0.91 | 1.31 |
| fiyat ikizi (7 g getiri kalabalığa hak vermiş → ×0.5) | +115.2 % | −23.3 % | 1.17 | −0.059 | 0.88 | −0.111 / +0.006 | 0.95 | 1.17 |
BH q: P 0.46, S1 0.37.

## Durumlara göre F1 (ortalama günlük bps)
| | ETF kalabalık tarafında (pay) | F1 bu günlerde | diğer günler |
|---|---|---|---|
| P BTC | %13 (511 gün) | +4.4 | +4.0 |
| P ETH | %29 (408) | +1.0 | +5.9 |
| S1 BTC | %32 (493) | +5.8 | +3.4 |
| S1 ETH | %31 (376) | −1.5 | +7.9 |

ETF z ile son 7 günlük getiri arasında Spearman BTC 0.52, ETH 0.45: ETF akışının yarısı fiyatı takip ediyor.
G boyutlamasıyla (betimleyici): G +244 % / DD −26.4 % / 1.50; G+P +241 % / −24.7 % / 1.52; G+S1 +232 % / −22.1 % / 1.56.

## Okuma
- Ham ETF akışı F1'e bir şey katmıyor (+0.006). Akışın yarısı fiyatın arkasından gidiyor; kalabalık da fiyata tepki verdiği için ETF çoğu gün
  (BTC %87) zaten kalabalığın karşısında görünüyor.
- Fiyattan arındırılmış ETF (S1) doğru yönde ve iki alt dönemde de pozitif (+0.11 / +0.07), düşüşü azaltıyor (−22 → −20 %) ve fiyat ikizini
  geçiyor; ama şans sınırının dışına çıkmıyor (P 0.18) ve etki **yalnız ETH'de**: ETH'de ETF kalabalık tarafındayken F1 −1.5 bps (diğer
  günler +7.9), BTC'de tersine daha iyi (+5.8 / +3.4). İki coinde zıt işaret mekanizma değil, gürültü görüntüsü.
- "Kalabalığın yanında gerçek para" ailesinin dört ölçüsü de (Coinbase primi, spot−vadeli akış, ham ETF, arındırılmış ETF) F1'e kanıtlanabilir bir
  katkı yapmıyor. Aile kapandı.
