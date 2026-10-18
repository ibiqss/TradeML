# Haftalık kesitsel funding carry ve kaldıraç birikimi — sonuç (2026-10-18)

Plan: `PLAN_weekly_xs.md` (commit 944687a6). Araç `tools/weekly_xs.py`; ham `raw/weekly_xs.json`, haftalık seriler `raw/*_weekly.csv`.
23 coin (haftada medyan 23), dolar-nötr, alt / üst üçte bir, 7 bps/taraf. **Kabul: 0 / 2.**

| test | seçim Sharpe (yarılar) | fiyat / funding / maliyet (%/yıl, seçim) | son 11 ay Sharpe (toplam) | son 3 ay | şans p / Holm | DD seçim |
|---|---|---|---|---|---|---|
| X1 funding carry | 0.24 (0.01 / 0.42) | −0.3 / **+7.3** / −2.6 | 1.50 (+%26.6; fiyat +26.5 %/yıl) | +%0.4 | 0.20 / 0.40 | −27.0 |
| X2 kaldıraç birikimi | −0.13 (−0.48 / 0.18) | +4.5 / −1.7 / −5.3 | −0.09 (−%5.3) | +%0.6 | 0.39 / 0.40 | −34.1 |

Yıllık Sharpe X1: 2022 0.10, 2023 −0.08, 2024 0.51, 2025 0.34, 2026 1.67. X2: 0.27, −0.94, 1.32, −1.26, 0.14.

Okuma:
- X1'de funding bacağı gerçek ve istikrarlı: kalabalık tarafın ödediği funding'i toplamak yılda ~%7 getiriyor (her iki yarıda da +7). Ama "kalabalık taraf
  fiyatta da geride kalır" kısmı seçimde yok (fiyat −0.3 %/yıl), fiyat oynaklığı (DD −%27) primi boğuyor. Son 11 aydaki güçlü sonuç fiyattan geliyor
  (+26.5 %/yıl) — seçimde görülmeyen bir etki, tek döneme dayanıyor.
- X2: kaldıraç birikimi kesitte bilgi taşımıyor; maliyet (yılda 5 puan) üstüne kayıp.
REJECTED. Not: X1'in funding primi, fiyat riskini nötrleyen bir yapıyla (spot-perp carry) toplanabilir; bu daha önce test edilmiş ve 2025–26'da ~0 bulunmuştu.
