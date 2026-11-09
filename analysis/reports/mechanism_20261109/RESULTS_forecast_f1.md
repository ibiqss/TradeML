# Kalabalık tahmini F1 içinde, dengeli gruplarla — sonuç (2026-11-09; görülmüş veri)

Plan: [PLAN_forecast_f1.md](PLAN_forecast_f1.md) (commit c896c5d0). Araç `tools/crowd_forecast_f1.py`, test `tests/test_crowd_forecast_f1.py`, ham `raw/crowd_forecast_f1.json`.

Kontra yönde sonraki 24 s, brüt bps, F1 günleri (tahmin 2023'ten başlar; 2022 `missing`, +51.5 bps, n 779).

| sinyal | grup | tüm dönem (n, t) | half1 | half2 | test |
|---|---|---|---|---|---|
| S24 | düşük | +24.3 (679, 1.57) | +82.3 | +2.1 | +48.6 |
| S24 | orta | +29.3 (591, 1.96) | +31.5 | +28.7 | +28.7 |
| S24 | yüksek | +20.7 (731, 1.45) | +42.7 | +16.5 | +12.1 |
| S72 | düşük | +23.5 (652, 1.39) | +77.2 | −5.3 | +57.6 |
| S72 | orta | +23.0 (670, 1.65) | +61.6 | +16.6 | −4.6 |
| S72 | yüksek | +26.7 (679, 1.85) | +15.2 | +32.7 | +23.7 |
| INC24 | düşük | +31.9 (690, 2.10) | +65.9 | +26.9 | +24.5 |
| INC24 | orta | +10.3 (678, 0.78) | 0.0 | −7.5 | +42.4 |
| INC24 | yüksek | +31.5 (633, 1.85) | +68.9 | +18.8 | +13.6 |

| DROP_HIGH | Sharpe | half1 / half2 / test | yıllık | DD | taker 40 bps | F1'e kazanç | P(≤0) | geçti |
|---|---|---|---|---|---|---|---|---|
| F1 | 1.80 | 2.56 / 0.87 / 1.64 | %66.3 | −%22.1 | 1.46 | — | — | — |
| S24 | 1.79 | 2.43 / 0.85 / 1.80 | %56.7 | −%19.7 | 1.51 | −0.005 | 0.50 | hayır |
| S72 | 1.67 | 2.57 / 0.37 / 1.50 | %52.8 | −%20.4 | 1.39 | −0.124 | 0.79 | hayır |
| INC24 | 1.67 | 2.19 / 0.77 / 2.08 | %49.1 | −%19.7 | 1.39 | −0.130 | 0.74 | hayır |

**Hüküm:** 0 / 3. Sıralı bir ilişki yok; önceki `high` kötü görünümü (496 / 1424) dengesiz bölünmeye bağlıydı. Plan gereği bu sinyal kapanır; başka eşik veya tercil denenmedi.
