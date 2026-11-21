# F1'in büyük günlerini önceden seçen boyut çarpanları (PLAN, 2026-11-21)

Sonuçlardan önce yazıldı ve commit edildi. Araç `tools/f1_bigday.py`, testler `tests/test_f1_bigday.py`; çıktı `raw/f1_bigday.json` + `RESULTS_f1_bigday.md`.

## Neden
F1'in kârının tamamı en hareketli %20 günden geliyor (en iyi %1 gün kârın yarısı, çarpıklık +3.1; 2026-11-21 betimleyici). Ücret çarpanı (DXG)
bu günleri kısmen önceden seçiyordu. Soru: karar anında bilinen başka ne büyük günleri seçiyor?

## Önceki çalışmalar (tarandı)
- `big_move_20261109`: koşulsuz büyük hareket öncüleri — son 24 s şok (q 0.000), funding yüksek (q 0.085), hacim yüksek (q 0.10); F1 üstünde
  boyut olarak denenmedi. Kalabalık koşulları hareketin zamanını söylemiyor.
- `crowd_sizing_20261015`: hacim patlaması boyutu (S_VOL) CROWD_MA200 (eşik 0.5) üstünde eski kuralla geçti; F1 / G'de yok.
- `agent_macro_20261013`: FOMC / CPI günleri fiyatı oynatıyor; CROWD'u o gün kapatmak (H4) denendi, büyütmek denenmedi.
- `f1_fund_oi_confirm_20261119`: funding / OI F1 teyit filtresi olarak RED (giriş kapısı, boyut değil).
- `f1_fees`: ücret çarpanı RED sınırda (P 0.139); burada yalnız kıyas ve yığın için.
Veriler aynı dönem görülmüş → en iyi hüküm PAPER-İZLEME.

## Adaylar (hepsi "yüksek → büyüt"; coin başına, karar 00:00'da bilinen)
- **VOL:** coin `volume_z` son 24 saat ortalaması.
- **IMPULSE:** |ln(P_t / P_{t−24 s})| / σ60 (60 günlük günlük getiri std'si).
- **FUND:** kalabalığın ödediği funding = −F1 yönü × `funding_z` (kalabalık long iken pozitif funding → yüksek).
- **MACRO:** tutulan gün (karar → +24 s) içinde FOMC ya da CPI açıklaması (`data/snapshots/macro_events_20261013/events.csv`, takvim önceden
  bilinir) → 1.5, değilse 1.
Çarpan VOL / IMPULSE / FUND için OC_FEES ile aynı: 365 günlük yüzdelik (en az 120), ≤ 1/3 → 0.5, ≥ 2/3 → 1.5, arası 1.

## Aşama 1 (betimleyici)
F1 aktif coin-günlerde, en hareketli %20 gün payı ve F1 getirisi, çarpan dilimine göre (ücret dahil). Yeni ayar yok.

## Aşama 2 (karar)
Her aday F1'e uygulanır (`f1_fund_oi.book`). `research_eval.overlay_paired_gain` (F1 → aday). **PAPER-İZLEME:** P(kazanç ≤ 0) ≤ 0.10, üç dönemde
(half1 / half2 / test) kazanç ≥ 0, dairesel kaydırma p ≤ 0.10 (300), BH q (4 aday) ≤ 0.20. Aksi RED.
Önceden kayıtlı betimleyiciler: G × aday ve H (G × ücret) × aday ham getiri / DD / Sharpe; brüt pozisyon ortalaması ve > 1 gün payı; ücretle korelasyon;
en iyi 5 gün çıkarılınca kazanç.
Pencere 2022-03-01 → 2026-10-14.
