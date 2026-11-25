# Kilit açılımı short'u — kuyruk riskini mekanizmayla biçimlendirme — ön kayıt (2026-11-25, varyant sonuçlarından önce)

Kaynak: [RESULTS_unlocks_wave2.md](RESULTS_unlocks_wave2.md). `P1_PRE` (T−7 → T−1, BTC beta hedge, 71 coin / 453 olay) olay etkisi güçlü:
ortalama +108, medyan +233 bps, aynı-ay rastgeleye karşı p 0.0000. İki sorun var: (1) tek olayda −%118.6 short squeeze, portföy DD −%45;
(2) 2025–26'da kalabalık short yüzünden funding maliyeti −8 → −70 bps. −%15 stop ise oynak coinlerde erken vuruyor (RED).
Bu çalışma olay seçimini ve sinyali değiştirmez. Yalnız **olay başı boyutu ve kalabalık-short filtresini** mekanizmaya göre belirler.
Aynı 453 olay görülmüştür → hepsi **posthoc**; nihai hakem ileri kayıt.

## Varyantlar (parametreler sonuçlardan önce sabit, başka değer denenmez)
- **V0 = P1_PRE** (referans, olay başı aynı boyut).
- **V1 VOLRISK:** olay başı boyut × min(1, 0.05 / σ30). σ30 = girişten önceki 30 günlük günlük getiri std'si (giriş gününden önceki kapanışlar).
  Mantık: squeeze'ler yüksek oynaklı coinlerde. Stop yerine her olaya eşit risk; erken vurma sorunu yok.
- **V2 CROWDSKIP:** girişten önceki 3 günün coin funding toplamı ≤ −%0.3 ise (günde ortalama ≤ −10 bps, normalin tersi yönde ~3 katı)
  olay atlanır. Mantık: short zaten kalabalıksa hem squeeze riski hem funding maliyeti yüksek.
- **V3 = V1 + V2.**

## Ölçüm
- Olay düzeyi: ortalama / medyan, isabet, en kötü olay, haftalık kümeli t, yıl kırılımı, 2025–26.
- Günlük MTM portföy: mevcut kuralla aynı (eşzamanlı olay başı min(0.25, 1/n), varyant ölçeği çarpan); Sharpe, DD; `rc.contribution` ile
  F1'e eşit riskte ekleme (seçim / test).
- V0'a göre eşleştirilmiş Sharpe kazancı (`overlay_paired_gain`, MTM).

## Karar (önceden)
Bir varyant paper'da V0'ın yerine **birincil** kayıt olur, eğer: MTM DD V0'dan en az 10 puan daha sığ **ve** MTM Sharpe ≥ V0 **ve**
F1 + varyant test Sharpe'ı ≥ F1 + V0. Birden fazlası geçerse en sığ DD'li olan. Hiçbiri geçmezse V0 birincil kalır. Bütün varyantlar her durumda
paper'da yan yana, sıfır ağırlıkla kaydedilir. Resmi statü posthoc / PAPER-İZLEME adayı. Gerçek ağırlık yalnız ileri veriyle.

## Araç
`tools/unlocks_shape.py` (+ `tests/test_unlocks_shape.py`; V0 MTM, `unlocks_wave2_study.build_daily_mtm_from_events` ile birebir eşleşmeli).
Çıktı `RESULTS_unlocks_shape.md`, `raw/unlocks_shape.json`. Defter: `UNLOCK_SHAPE_V1/V2/V3` (posthoc).
