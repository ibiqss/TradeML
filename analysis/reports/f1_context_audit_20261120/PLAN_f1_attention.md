# Yeni perakende ilgisi (Wikipedia) F1 katmanı olarak (PLAN, 2026-11-20)

Sonuçlardan önce yazıldı ve commit edildi. Araç `tools/f1_attention.py`, testler `tests/test_f1_attention.py`; çıktı `raw/f1_attention.json` +
`RESULTS_f1_attention.md`.

## Önceki çalışmalar (tarandı)
Kore primi ve Bitfinex balinaları CROWD katmanı / filtresi olarak (`crowd_risk_20261015/RESULTS_newdata3.md`, 0/4 ve 0/6), Fear & Greed "duygu ve
konumlanma uyumu" olarak (`strategy_factory/ideas/agent_fng_20261013`) denendi. Wikipedia ilgisi yalnız tek başına karşıt sinyal olarak
(`RESULTS_macro_rates.md`, A1 ATTN) denendi; F1 katmanı olarak hiç sorulmadı. Wikipedia sonucu (tek başına boş) görülmüştü; bu katman
sorusu yeni ama veri aynı dönem → en iyi hüküm PAPER-İZLEME.

## Mekanizma
F1'in kanıtlı halkası: kalabalık doluyken aleyhine harekette ekleyemiyor. Dışarıdan yeni perakende geliyorsa kalabalık besleniyor, yakıt tükenmiyor,
kalabalık haklı kalabiliyor. Yeni perakende ağırlıkla long açar → etki en çok **kalabalık long (F1 short)** iken beklenir.

## Ölçü
- Coin makalesi (Bitcoin / Ethereum / Solana) günlük görüntüleme, `data/snapshots/macro_attention_20261016/wiki_*.parquet`, D günü D+2 00:00'da bilinir.
- att = log(son 7 bilinen günün ortalaması / son 90 bilinen günün ortalaması), karar D 00:00'da bilinenlerle.
- Seyrek durum: att, coin'in kendi geçmişinin (genişleyen, en az 180 gün, satır hariç) **üst %10'unda** → "ilgi patlaması".

## Kurallar (taban F1 eşik 0.75, `f1_fund_oi.book`)
- **P:** ilgi patlaması ve F1 short (kalabalık long) → o coin-gün işlem yok.
- **S1:** ilgi patlamasında her iki yönde işlem yok.
- **Fiyat ikizi (kıyas):** aynı coin ve yönde, aynı atlama payında, |7 günlük getiri| kendi geçmişinin üst diliminde (büyük hareket ilgiyi getirir).

## Pencere, istatistik, karar
2022-03-01 → 2026-10-14; half1 / half2 / test. `research_eval.overlay_paired_gain`. **PAPER-İZLEME:** P(kazanç ≤ 0) ≤ 0.10, üç dönemde kazanç ≥ 0,
kazanç > fiyat ikizi, BH q (P, S1) ≤ 0.20. Aksi RED.
Önceden kayıtlı betimleyiciler: durum sıklığı ve F1 getirisi (coin ve yön başına); bilgi gecikmesi +1 / −1 gün; coin çıkarma; G boyutlamasıyla ham getiri,
DD ve brüt oranı.
