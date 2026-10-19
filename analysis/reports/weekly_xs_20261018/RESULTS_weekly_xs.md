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

# Günlük kesitsel "temizlenmiş long / şişkin short" sepeti — sonuç (2026-10-19)
Plan: `PLAN_daily_xs_flush.md` (commit 5c8c7ed6). Araç `tools/daily_xs_flush.py`; ham `raw/daily_xs_flush.json`. 23 coin, günlük, 7 bps/taraf. **Kabul: 0 / 2.**
| sepet | seçim Sharpe (yarılar) | son 11 ay Sharpe (toplam, DD) | yıllık 2022 / 23 / 24 / 25 / 26 | şans p (rastgele sepet medyanı) | CROWD / K2C4 / trend korelasyonu | üçlüye eklenince (2.32 / 1.86) |
|---|---|---|---|---|---|---|
| XS1 OI temizliği + fiyat düşüşü + kalabalık hafif | −0.38 (−0.31 / −0.44) | **−4.42** (−%55, −58) | 0.47 / −1.08 / 0.74 / −2.77 / −3.85 | 0.00 (−2.07) | −0.05 / −0.01 / 0.00 | 1.91 / −0.34 |
| XS2 yalnız OI + kalabalık | 0.28 (0.04 / 0.49) | **−3.03** (−%38, −42) | 0.35 / −0.23 / 1.95 / −2.24 / −2.38 | 0.00 (−2.06) | 0.03 / 0.04 / −0.03 | 2.17 / 0.37 |
Okuma: günlük yeniden dengelemenin maliyeti rastgele sepeti bile Sharpe −2'ye çekiyor; skor rastgeleden iyi (p 0.00) ama maliyeti karşılamıyor. Son 11 ayda
iki sepet de çok sert kaybediyor: 2025–26'da kesitte temizlenen coin'ler düşmeye, şişkin olanlar yükselmeye devam etmiş (dönüş değil devam). Bu, likidasyon
testlerindeki desenle aynı (Senaryo A ters çalıştı). REJECTED. Ters yön (momentum) sonuç görüldükten sonra akla geldiği için kanıt sayılmaz.
