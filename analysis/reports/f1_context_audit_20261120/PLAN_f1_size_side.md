# Büyük pozisyonlar kalabalık tarafına geçince F1 (PLAN, 2026-11-20)

Sonuçlardan önce yazıldı ve commit edildi. Araç `tools/f1_size_side.py`, testler `tests/test_f1_size_side.py`; çıktı `raw/f1_size_side.json` +
`RESULTS_f1_size_side.md`. Bağlam: `NOTE_f1_gaps.md`, boşluk 4 ("kişi sayıyor, para saymıyor").

## Kaynak ve dürüstlük
`crowd_counterparty_20261111` S1 (betimleyici, tüm dönem dahil test): büyük hesaplarda (Binance üst %20) ortalama pozisyon büyüklüğü günlerin
%92'sinde F1 tarafında; kalabalık tarafına geçtiği %8'de F1 −27 bps (üç dönemde aynı işaret, q 0.25). Orada "kural değil, ayrı plan ister" denmişti.
Bu çalışma o gözlemi kural olarak sınar; gözlem görüldüğü için **posthoc**, en iyi hüküm PAPER-İZLEME. Kritik 2026-11-09 TOP varyantı (büyük
hesapların para z'si aynı yönde) farklı bir ölçüdür.

## Mekanizma
Kalabalık sayıca bir tarafta; F1'in kâr kaynağı karşı taraftaki daha az sayıda ama büyük pozisyonların kalabalığı zorlaması. Büyük pozisyonlar da
kalabalık tarafına geçtiyse karşı taraf yok, kalabalık haklı çıkabilir (boşluk 1 ile aynı soru, gerçek para yerine büyük para).

## Ölçü (`tools/crowd_counterparty.load` ile aynı)
size = ln(üst trader para oranı) − ln(üst trader hesap oranı) (büyük hesaplarda ortalama long / ortalama short pozisyon), saatlik, 90 günlük z
(`combo_context_study.z`), 24 saat ortalaması; karar D 00:00'da bilinen değer. Hizalı = F1 yönü × size_z; **< 0 → büyük pozisyonlar kalabalık tarafında.**

## Kurallar (taban F1, eşik 0.75, `f1_fund_oi.book`)
- **P:** hizalı < 0 olan coin-günde F1 işlem yapmaz (×0).
- **S1:** aynı günlerde ×0.5.
- **Fiyat ikizi (kıyas, sayılmaz):** aynı sıklıkta, son 72 saatlik getirinin F1 yönündeki değeri kendi geçmişinin (genişleyen, en az 180 gün) alt %8'inde
  olan coin-günlerde ×0 — kalabalığa fiyatın hak verdiği günler.

## Pencere, istatistik, karar
2022-03-01 → 2026-10-14; seçim / yarılar (2024-01) / test protokoldeki gibi. `research_eval.overlay_paired_gain` tüm pencerede; Sharpe kazancı
half1, half2, test ayrı. **PAPER-İZLEME:** P(kazanç ≤ 0) ≤ 0.10, half1 / half2 / test kazançları ≥ 0, kazanç > fiyat ikizi, BH q (P, S1) ≤ 0.20.
Aksi RED. Betimleyici: durum sıklığı ve F1 ortalama getirisi (coin ve yön başına), hizalı ölçünün geçmiş 72 saat getirisiyle ilişkisi, G boyutlamasıyla
ham getiri / DD, brüt oranı ve eşit brütte Sharpe.
