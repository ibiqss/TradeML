# Büyük pozisyonlar kalabalık tarafına geçince F1 — sonuç (2026-11-20)

Plan `PLAN_f1_size_side.md` (commit 9a63c721, sonuçlardan önce). Araç `tools/f1_size_side.py`, testler `tests/test_f1_size_side.py`.
Ham `raw/f1_size_side.json`, `raw/f1_size_side_daily.csv`. 2022-03-01 → 2026-10-14. Deneme defteri F1_SIZE_SIDE_P / _S1 (posthoc).

**Hüküm (plan kuralı): P ve S1 PAPER-İZLEME** — posthoc (gözlem `crowd_counterparty_20261111` S1'den, test dönemi dahil görülmüştü) ve
aşağıdaki gecikme kırılganlığıyla. KABUL değil.

| | toplam | DD | Sharpe | kazanç | P(≤0) | half1 / half2 / test kazancı | brüt | eşit brüt |
|---|---|---|---|---|---|---|---|---|
| F1 | +951.8 % | −22.1 % | 1.80 | — | — | (2.56 / 0.87 / 1.64) | 1 | — |
| **P: büyük pozisyon kalabalık tarafında → işlem yok** | **+1043.2 %** | **−20.8 %** | **1.87** | +0.078 | 0.083 | +0.011 / +0.101 / +0.163 | 0.95 | 1.87 |
| S1: aynı günlerde ×0.5 | +997.7 % | −20.5 % | 1.84 | +0.043 | 0.058 | +0.007 / +0.056 / +0.086 | 0.98 | 1.84 |
| fiyat ikizi (72 s getiri kalabalığa hak vermiş, alt %8 → ×0) | +855.3 % | −23.5 % | 1.74 | −0.054 | 0.86 | −0.047 / −0.061 / −0.085 | 0.96 | 1.74 |
BH q (P, S1) 0.083.

G boyutlamasıyla (betimleyici): G +1526 % / DD −26.4 % / 1.93 → G+P **+1704 % / −21.4 % / 2.02**; G+S1 +1615 % / −22.6 % / 1.98; G+ikiz +1360 % / −27.2 % / 1.88.

## Durumlar (F1 günlük ortalama, bps)
| coin | "büyük pozisyon kalabalıkta" günleri (pay) | F1 o günlerde | diğer günler | F1 long / short o günlerde |
|---|---|---|---|---|
| BTC | 25 (%3.3) | +1.7 | +6.6 | +6.3 / −8.2 |
| ETH | 89 (%12.0) | +0.2 | +6.5 | +6.1 / −4.2 |
| SOL | 53 (%7.5) | −13.1 | +10.9 | −7.4 / −21.0 |
Üç coinde de aynı yön. Ölçünün geçmiş 72 saat getirisiyle ilişkisi zayıf (Spearman 0.17–0.31), fiyat ikiziyle örtüşme %11–24: fiyatın gölgesi değil.

## Kırılganlık (planda yoktu; bakış hatası kontrolü)
| bilgi gecikmesi | kazanç | P |
|---|---|---|
| 0 (plan) | +0.078 | 0.083 |
| 1 gün eski | −0.066 | 0.76 |
| 2 gün eski | −0.099 | 0.82 |
| −1 (geleceği bilen, kontrol) | +0.575 | 0.000 |
Ölçü bir gün bayatlayınca etki tersine dönüyor; bilgi karar anındaki son saatlerde. Değer 00:00'da biliniyor (5 dk metrik + 5 dk), bakış hatası
yok; ama etkinin bu kadar kısa ömürlü olması gürültü riskini artırıyor. Canlıda veri Binance'in açık uç noktalarından anlık alınabilir
(üst trader hesap ve pozisyon oranı, 5 dk).

## Okuma
Kalabalığın karşısında duran büyük pozisyonlar kalabalık tarafına geçtiğinde (günlerin %3–12'si) F1 o coin-günde para kaybetmiyor ama
kazanmıyor da; bu günleri atlamak üç coinde ve üç dönemde de F1'i küçük ama tutarlı biçimde iyileştiriyor (+0.08 Sharpe, DD −22 → −21 %).
F1 mantığıyla uyumlu: karşı taraf yoksa kalabalık haklı çıkabiliyor. Posthoc ve tek günlük ömür nedeniyle doğru adım paper'da ileri kayıt.
