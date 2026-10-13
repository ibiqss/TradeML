# Farklı kaynaklı sepet — sonuçlar (2026-10-13, keşif, kanıt değil)

Plan: PLAN.md (commit 6474c515). Araç `tools/crowd_basket.py`; ham crowd_basket.json. Seçim 2023-03 → 2025-10 (top-trader verisi
2023'ten; bu pencerede A'nın getirisi 2022'siz), test 2025-11 → 2026-10, son 3 ay 2026-07-11'den.

Korelasyon (seçim / test): A–B 0.00 / 0.34, A–C 0.44 / 0.31, B–C 0.43 / 0.21.

| | seçim toplam / Sharpe / DD | test toplam / Sharpe / DD | son 3 ay |
|---|---|---|---|
| A CROWD_MA200 | +114% / 1.15 / −25.3% | +51.4% / 1.41 / −17.8% | +2.7% |
| B TOP_FOLLOW (sonradan önerilen kol) | +20.5% / 0.41 / −21.2% | +23.5% / 0.94 / −23.6% | +16.6% |
| C TREND_LONG | +32.1% / 1.43 / −7.1% | +2.8% / 0.49 / −4.7% | +4.0% |
| **ERC(A+B+C) (ana)**, ağırlık A .19 / B .23 / C .58 | +45.5% / 1.35 / −8.2% | +16.9% / 1.40 / −6.8% | +6.6% |
| EW(A+B+C) | +56.0% / 1.26 / −10.1% | +26.5% / 1.46 / −9.5% | +7.7% |
| ERC(A+C) (yalnız önceden belirli kollar), A .21 / C .79 | +48.2% / 1.52 / −7.6% | +12.4% / 1.28 / −4.9% | +3.8% |

Aynı risk seviyesinde (sepet, seçim döneminde A'nın oynaklığına ölçeklenince; çarpan yalnız seçimden):
| | seçim | test | son 3 ay |
|---|---|---|---|
| A tek başına | +114% / 1.15 / −25.3% | +51.4% / 1.41 / −17.8% | +2.7% |
| EW × 2.02 | +133% / 1.26 / −19.6% | +55.7% / 1.46 / −18.8% | +15.4% |
| ERC × 2.60 | +148% / 1.35 / −20.6% | +45.8% / 1.40 / −17.4% | +17.0% |
Okuma: aynı risk seviyesinde sepet seçimde daha fazla getiri ve daha az düşüş veriyor, testte benzer, son 3 ayda (A'nın düz kaldığı yükselişte)
çok daha iyi. Ölçekli sepet ~2–2.6x brüt maruziyet gerektirir. B kolu testi gördükten sonra önerildiği için B'li sepetler kısmen sonradan bakılmıştır.
