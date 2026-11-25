# Kilit açılımı short'u — oynaklık boyutu ve kalabalık-short filtresi — sonuç (2026-11-25, posthoc)

Plan: [PLAN_unlocks_shape.md](PLAN_unlocks_shape.md) (commit 8718f94e, varyant sonuçlarından önce). Araç `tools/unlocks_shape.py`,
testler `tests/test_unlocks_shape.py` (2/2). Ham `raw/unlocks_shape.json`, `raw/unlocks_shape_mtm.csv`. 453 `P1_PRE` olayı (71 coin, BTC hedge).
V0 günlük MTM, `unlocks_wave2_study.build_daily_mtm_from_events` ile birebir aynı (en büyük fark 0.0). Defter: `UNLOCK_SHAPE_*` (posthoc).

## Hüküm: 0 / 3 — hiçbir varyant karar kuralını geçmedi; V0 birincil kalır

| | olay | ort. / medyan bps | en kötü olay | funding bps | MTM Sharpe | MTM DD | F1 + kural (seçim / test) | V0'a kazanç (P) |
|---|---|---|---|---|---|---|---|---|
| **V0 = P1_PRE** | 453 | +108 / +233 | **−%118.6** | −48 | 0.64 | −45.2 | 1.80 / 1.49 | — |
| V1 VOLRISK (× min(1, 0.05/σ30)) | 453 | +87 / +209 | **−%39.6** | −26 | 0.65 | −42.2 | 1.70 / **2.04** | +0.01 (0.49) |
| V2 CROWDSKIP (3 g funding ≤ −%0.3 → atla; 59 olay) | 394 | +113 / +232 | −%72.4 | **−18** | 0.63 | −41.3 | 1.75 / 1.69 | −0.01 (0.54) |
| V3 ikisi | 394 | +87 / +210 | −%39.6 | −12 | 0.62 | **−39.5** | 1.70 / 1.97 | −0.02 (0.55) |
(F1 tek başına 1.84 / 1.64.)

Kural: DD en az 10 puan sığ (≤ −35.2) **ve** Sharpe ≥ V0 **ve** F1 + varyant test ≥ F1 + V0. Hiçbiri DD şartını sağlamadı (en iyi −39.5).

## Okuma
- **Tek olay kuyruğu çözüldü:** oynaklıkla boyutlamada en kötü olay −%118.6'dan −%39.6'ya iniyor. Stop gibi erken vurmadan, isabet aynı (%59).
  Kalabalık-short filtresi funding maliyetini −48'den −18 bps'e çekiyor; atlanan 59 olayda ortalama zaten kötüydü.
- **Portföy DD'si tek olaydan değil, kötü yıllardan geliyor:** 2022 ve 2023'te her varyantta olay başı −145 … −188 bps. DD bu iki yılın
  toplamı; boyutlama onu yalnız 3–6 puan sığlaştırıyor.
- **Test döneminde V1 belirgin iyi** (F1 + V1 test 2.04, V0 ile 1.49), seçimde ise kötü (1.70 / 1.80). Dönemler arası çelişki ve P 0.49 →
  ayırt edilemiyor.

## Karar
- Kayıt için birincil kural V0 (P1_PRE). V1, V2 ve V3 paper'da yan yana, sıfır ağırlıkla izlenir. Kuyruk riski açısından canlıya geçilecekse
  V1'in boyut kuralı en makul aday, ama bu karar ileri veriyle verilir.
- Asıl açık soru boyut değil, **rejim**: etki 2024'ten önce yok. Mekanizmayla açıklanabilir bir rejim koşulu yoksa bunu veride aramak
  aşırı uyum olur; ileri kayıt cevaplar.
