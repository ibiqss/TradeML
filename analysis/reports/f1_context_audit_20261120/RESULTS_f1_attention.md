# Wikipedia ilgi patlaması F1 katmanı olarak — sonuç (2026-11-20)

Plan `PLAN_f1_attention.md` (commit 71c5e677, sonuçlardan önce). Araç `tools/f1_attention.py`. Ham `raw/f1_attention.json`, `raw/f1_attention_daily.csv`.

**Hüküm: 2 / 2 RED.** Beklenen yönün tersi.

| | toplam | DD | Sharpe | kazanç | P(≤0) | half1 / half2 / test |
|---|---|---|---|---|---|---|
| F1 | +951.8 % | −22.1 % | 1.80 | — | — | — |
| P: ilgi patlamasında F1 short yok | +652.9 % | −22.0 % | 1.75 | −0.045 | 0.67 | +0.08 / −0.09 / −0.06 |
| S1: ilgi patlamasında işlem yok | +349.0 % | −30.8 % | 1.40 | −0.40 | 0.99 | −0.30 / −0.63 / −0.08 |
| fiyat ikizi (büyük 7 g hareket, F1 short yok) | +946.9 % | −17.9 % | 1.91 | +0.12 | 0.16 | 0.00 / +0.56 / −0.45 |
Gecikme +1: −0.074, −1: −0.024. Coin çıkarma: kazanç her durumda ≤ +0.02.

İlgi patlaması günlerinde F1 (bps): BTC short −7.3 (diğer +5.7), long +26.4 (+6.3); ETH short +10.9 (+3.3), long +16.1 (+8.3);
SOL short +53.9 (+7.4), long +32.4 (+11.7). İlgi patlaması F1'in **iyi** günlerine denk geliyor (büyük hareket + tasfiye günleri); yeni perakende
gelişi kalabalığı haklı çıkarmıyor. Bu ters ilişki sonradan görüldü; kural yapılmaz.
