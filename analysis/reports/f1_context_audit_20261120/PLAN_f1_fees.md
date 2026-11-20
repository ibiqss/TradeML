# BTC zincir üstü ücret çarpanı F1 / G üstünde (DXG) (PLAN, 2026-11-20)

Sonuçlardan önce yazıldı ve commit edildi. Araç `tools/f1_fees.py`, testler `tests/test_f1_fees.py`; çıktı `raw/f1_fees.json` + `RESULTS_f1_fees.md`.

## Önceki çalışmalar
OC_FEES yalnız CROWD_MA200 (eşik 0.5, limit emir) boyutu olarak denendi (`crowd_risk_20261015/RESULTS_newdata2_sizing.md`): 15 varyanttan tek kabul,
Sharpe 1.56 → 1.76, 2023–24 katkı yok, dairesel kaydırma p 0.017. F1 (eşik 0.75) ve G (F1 × DVT) üstünde hiç ölçülmedi. Paper D bacağı (A × ücret)
37 günde A'nın +5 puan önünde, farkın +4.1 puanı tek gün (2026-11-14). Veri aynı dönem görülmüş → en iyi hüküm PAPER-İZLEME.

## Kural (OC_FEES ile aynı, yeni ayar yok)
- BTC `transaction_fees_usd` günlük, D günü D+1 00:00'da kullanılabilir; z = 90 gözlem (en az 60); 365 günlük yüzdelik (en az 120).
- Çarpan: yüzdelik ≤ 1/3 → 0.5, ≥ 2/3 → 1.5, arası 1. Üç coin'e aynı çarpan.
- **FEE:** F1 ağırlığı × çarpan. **DXG:** FEE × DVT (G'nin boyutlaması, `f1_size_side` ile aynı yaklaşık).

## Kıyaslar
- **Hacim ikizi:** aynı kural BTC günlük hacmiyle (ücretlerle 0.25–0.32 ilişkili; ücret yalnız hacim mi taşıyor?).
- **Dairesel kaydırma:** ücret çarpan serisi 300 kez rastgele kaydırılır (en az 60 gün); kazancın ≥ gerçeğin payı = p_shift.

## Pencere, istatistik, karar
2022-03-01 → 2026-10-14; half1 / half2 / test. `research_eval.overlay_paired_gain` (F1 → FEE). **PAPER-İZLEME:** P(kazanç ≤ 0) ≤ 0.10,
üç dönemde kazanç ≥ 0, kazanç > hacim ikizi, p_shift ≤ 0.10. Aksi RED. Tek aday → BH gerekmez.
Önceden kayıtlı betimleyiciler: G ve DXG ham getiri / DD / Sharpe; yıllık Sharpe farkı; çarpan dilimlerine göre F1 günlük getirisi; brüt pozisyon
(üç coin toplam |ağırlık|) ortalaması, en büyüğü ve > 1 olan gün payı (canlıda kaldıraç yok); 2026-11-14 benzeri tek gün etkisi için en iyi 5 günü
çıkarınca kazanç.
