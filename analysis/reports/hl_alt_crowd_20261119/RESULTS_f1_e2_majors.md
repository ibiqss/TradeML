# F1 + E2 ölçüsü BTC / ETH / SOL'de — sonuç (2026-11-20)

Plan `PLAN_f1_e2_majors.md` (commit 11a78be9, sonuçlardan önce). Araç `tools/f1_e2_majors.py`, testler `tests/test_f1_e2_majors.py`.
Ham `raw/f1_e2_majors.json`, `raw/f1_e2_majors_daily.csv`. Pencere 2025-09-01 → 2026-10-14 (ileri test penceresine dokunulmadı), yarılar 2026-03-24.
Hyperliquid görüntüsü D−2 (canlıda bilinebilen). Deneme defteri: F1_E2_C1..C3 (posthoc, S3(b)'ye ikinci bakış).

**Hüküm: 3 / 3 RED.**

| | toplam getiri | fark | maks. düşüş | Sharpe | Sharpe kazancı | P(≤0) | yarılar | ort. brüt |
|---|---|---|---|---|---|---|---|---|
| F1 | +48.6 % | — | −20.2 % | 1.29 | — | — | — | — |
| C1 kapı (çelişkide işlem yok) | +47.1 % | −1.4 pp | −16.0 % | 1.35 | +0.06 | 0.43 | +0.15 / −0.12 | 0.34 |
| C2 boy (uyum ×1.5, çelişki ×0.5) | +57.9 % | +9.3 pp | −25.0 % | 1.28 | −0.01 | 0.52 | −0.23 / +0.08 | 0.46 |
| **C3 üstüne (F1 + E2 bölümleri majörlerde)** | **+81.3 %** | **+32.7 pp** | −23.6 % | 1.55 | +0.26 | 0.18 | −0.03 / +0.37 | 0.58 |

BH q üçü için 0.52.

## Durumlara göre F1 (betimleyici, ortalama günlük bps)
| coin | uyum (gün / bps) | çelişki | nötr |
|---|---|---|---|
| BTC | 132 / +2.2 | 13 / −16.5 | 263 / +1.7 |
| ETH | 113 / +2.5 | 15 / −38.2 | 280 / +5.6 |
| SOL | 93 / +14.6 | 26 / **+38.0** | 289 / +1.3 |

Çelişki günleri seyrek (13–26): Hyperliquid küçükleri çoğu zaman Binance kalabalığıyla aynı yönde ya da nötr. BTC / ETH'te çelişkide F1 kötü,
SOL'de tersine en iyi; tutarlı bir etki yok.

## Okuma
- Kapı ve boy F1'i iyileştirmiyor; Hyperliquid ölçüsü F1'in kendi bilgisini büyük ölçüde tekrar ediyor.
- C3 ham getiriyi artırıyor (+33 puan) ama bunun büyük kısmı daha fazla pozisyondan (ort. brüt 0.34 → 0.58): düşüş de derinleşiyor
  (−20 → −24 %), risk başına kazanç (+0.26 Sharpe) şans sınırında (P 0.18) ve ilk yarıda sıfır.
- Majörlerde F1 + Hyperliquid kalabalığı birleşimi bu pencerede kanıt üretmiyor. Altcoinlerde E2 ayrı ve ilişkisiz kalmaya devam ediyor.

## Ek (2026-11-20, kullanıcı sorusu; planda yoktu, betimleyici): G boyutlamasıyla
Aynı günlük defterler G'nin DVT çarpanıyla (ortalama 1.18) ölçeklendi; eşli bootstrap `overlay_paired_gain`.
| | toplam | maks. düşüş | Sharpe | yarılar | Sharpe kazancı (P) | ham fark (%90) |
|---|---|---|---|---|---|---|
| G | +106.0 % | −14.8 % | 1.89 | 1.06 / 2.72 | — | — |
| G + kapı | +98.5 % | −15.2 % | 1.89 | 1.14 / 2.65 | +0.01 (0.49) | −4.6 pp [−19, +9] |
| G + boy | +145.1 % | −19.7 % | 1.90 | 0.86 / 2.79 | +0.01 (0.47) | +21.8 pp [−6, +54] |
| G + E2 üstüne | +196.4 % | −15.8 % | 2.15 | 1.03 / 3.08 | +0.27 (0.15) | +42.5 pp [+6, +83] |
Majörlerdeki E2 bacağı tek başına: Sharpe 1.30, yarılar 0.20 / 2.54, F1 ile ρ 0.33, toplam +24 %. Ham getiri artışının aralığı sıfırı dışlıyor
ama bu ek pozisyondan beklenen bir şey; risk başına kazanç şans sınırında ve ilk yarıda yok. Hüküm değişmez (RED); ileri kayıt adayı.
