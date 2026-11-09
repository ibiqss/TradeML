# 200 $ ile CROWD: stop ve evren — sonuç (2026-11-09; görülmüş tarih)

Plan: [PLAN_small_capital.md](PLAN_small_capital.md) (commit 4ff64aa6, sonuçlardan önce). Araç `tools/small_capital.py`, ham `raw/small_capital.json`. Kontrol: stopsuz üç coin Sharpe 1.82 (önceki lot simülasyonuyla aynı).

| ayar (200 $) | Sharpe | seçim / test | yıllık | en derin düşüş | en kötü gün | stop sayısı |
|---|---|---|---|---|---|---|
| **F1, 4σ, üç coin (varsayılan)** | **1.81** | 1.85 / 1.66 | %66.9 | −%22.2 | −%6.3 | 8 |
| F1, stop yok, üç coin | 1.82 | 1.87 / 1.63 | %67.5 | −%22.8 | −%7.2 | 0 |
| F1, 6σ, üç coin | 1.79 | 1.84 / 1.63 | %66.4 | −%22.8 | −%7.2 | 2 |
| F1, 4σ, ETH + SOL | 1.70 | 1.68 / 1.81 | %47.5 | −%22.2 | −%5.9 | 4 |
| A, 4σ, üç coin | 1.58 | 1.58 / 1.59 | %61.1 | −%23.1 | −%7.5 | 9 |
| A, stop yok, üç coin | 1.60 | 1.61 / 1.56 | %62.0 | −%23.9 | −%7.5 | 0 |

**Hüküm (plan kuralı):** varsayılan kalır. Hiçbir ayar kabul şartını sağlamadı (en iyisi stopsuz F1: +0.013 Sharpe, P(kazanç ≤ 0) 0.36, testte −0.029).
4σ felaket stopu Sharpe'ta 0.01 maliyetli (≤ 0.10), en kötü günü −7.2'den −6.3'e indiriyor; kalır.

Sonuç en fazla kuru hesap ayarıdır. Sınırlar: sabit lot dolar değerleri (bugünkü fiyat), bileşik yok, stop son fiyatla (yürütücü mark fiyat), geçmiş veri.
