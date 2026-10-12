# CVD × OI ailesi — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit a016d041, sonuçtan önce). Araç `tools/cvd_oi_wf.py` (protokol `tools/playbook2_wf.run`); ham cvd_oi.json.
**Geçen: 1 / 4 (C4).**

| playbook | seçilen | eğitim n / bps | test n / bps / t | q | ızgara test medyanı (pozitif payı) | zamanlama null | sonuç |
|---|---|---|---|---:|---:|---:|---|
| C1 tuzağa düşen agresörler | uygun nokta yok | | | | −161 | | kaldı |
| C2 diverjans + kaldıraç azalması | uygun nokta yok | | | | +36 | | kaldı |
| C3 spot–perp CVD ayrışması | (1, fiyat ters, 72, 48) | 109 / +17 | 87 / +42 / 1.29 | 0.099 | +2 | 0.122 | kaldı (null) |
| **C4 trende karşı agresörler** | (r_z 1.5, cvd_z 0.5, oi_z 0, H 72) | 33 / +116 | **33 / +191 / 1.92** | **0.055** | **+78 (%100)** | **0.014** | **GEÇTİ** |

## C4 tanıları (sonradan)
- Yön: eğitim SHORT 21 işlem +107, LONG 12 +131; test SHORT 26 +154, LONG 7 +327 bps.
- Test yılları: 2024 7 işlem −35, 2025 18 +265, 2026 8 +223 bps (K2'nin zayıf yılı 2025'te güçlü).
- K2 ile örtüşme: 66 C4 işleminin 27'si aynı coinde ±48 saat içinde bir K2 işlemiyle çakışıyor.
- Bizim motor (%2 mark stop, 72 saat): A (2023-09 → 2026-10) LONG 17 işlem +198 bps PF 2.6, SHORT 24 işlem +69 bps PF 1.5;
  B (2022-01 → 2023-09, mark vekili) SHORT 14 işlem −116 bps (2023'te birkaç büyük stop). İşlemlerin %60–70'i %2 stopla kapanıyor;
  yapısal stop (24h uç) motor desteği olmadan motor sonucu kural sonucunu temsil etmiyor.
