# Portföy kolları — sonuçlar (2026-10-12, keşif, kanıt değil)

Hipotezler: HYPOTHESES.md (commit 2603f605, sonuçtan önce). Araç: `tools/portfolio_sleeves_study.py`. Ham: portfolio_sleeves.json.

## P1 — Trend-long + stablecoin likidite kapısı: KALDI (4 şartın 4'ü)
| | tam Sharpe | W0 | W1 | W2 | maks DD % |
|---|---:|---:|---:|---:|---:|
| kapısız | 1.08 | -0.62 | 1.89 | 0.49 | -7.1 |
| kapılı | 0.86 | 0.06 | 1.56 | 0.01 | -7.7 |
| kapılı, 7 g gecikmeli | 0.68 | -0.38 | 1.32 | 0.01 | -7.9 |
Random kapı (aynı %31.5 kapalı gün, 30 g bloklar, 1000 çekiliş): medyan 0.90, p90 1.23; kapılı 0.86 medyanın bile altında.
Likidite bilgisi zaten trend skorunun içinde; kapı yalnız iyi günleri kesiyor.

## P2 — Carry eşik + histerezis: GEÇTİ
| | toplam % | W2 % | Sharpe | maks DD % |
|---|---:|---:|---:|---:|
| temel (7 g > 0) | 19.7 | -0.4 | 4.9 | -2.3 |
| aç ≥ %5/yıl, kapat < 0 | 23.6 | +2.5 | 6.6 | -0.7 |
Kazanç esas olarak gereksiz aç-kapa maliyetinin kesilmesinden.

## P3 — %50 trend-long (kapısız) + %50 carry (histerezis), 2022-03 → 2026-10
| | yıllık % | Sharpe | maks DD % | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| karışım | 6.1 | 1.74 | -3.2 | -0.9 | 14.9 | 11.5 | 2.2 | 1.7 |
| trend-long tek | 7.5 | 1.08 | -7.1 | -2.4 | 24.1 | 9.8 | 2.2 | 2.9 |
| al-tut 1x | 31.5 | 0.48 | -77.7 | -72.6 | 294.7 | 90.1 | -14.3 | -10.0 |
Kol korelasyonu -0.09. Uyarılar: carry getirisi notional üzerinden (gerçekte spot nakit + perp teminatı gerekir,
sermaye başı getiri daha düşük); carry spot bacağı yüzünden bizim perp motorundan geçmedi; günlük kapanış modeli.
