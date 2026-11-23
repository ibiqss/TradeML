# XSM aile ortalaması + oynaklık ölçekleme — sonuç (2026-11-23)

Plan `PLAN_xsm_volscale.md` (commit c7ce3b8a, sonuçlardan önce). Kod `tools/xsm_volscale.py` + `tests/test_xsm_volscale.py` (2/2), commit 1109588d.
Ham `raw/xsm_volscale.json`, `raw/xsm_volscale_daily.csv`. Defter `XSM_ENS_VOLSCALE` (DATA_SEEN, POSTHOC_FIX).

**Hüküm: RED. XSM araştırması kapanır (plan kuralı).**

| kapı | sonuç | gerekli |
|---|---|---|
| Sharpe kazancı (E 1.19 → S 1.10) | **−0.10**, P(≤0) 0.80, %90 GA −0.30 … +0.09 | > 0, P ≤ 0.10 |
| dönem kazançları half1 / half2 / test | +0.03 / **−0.02** / +0.01 | hepsi ≥ 0 |
| 2× ek maliyet kazancı | −0.10 | > 0 |

## Betimleyici
- Ölçek ortalaması 1.01, %10–%90 aralığı 0.66–1.37; sınıra (2) hiç değmedi.
- Aynı oynaklıkta: E +%550 / DD −%44.6 / en kötü ay −%21.8; S +%441 / DD **−%54.9** / −%20.8.
- Yıllık Sharpe E → S: 2022 −0.86 → −0.85, 2023 0.05 → 0.00, 2024 1.62 → 1.74, 2025 2.50 → 2.49, 2026 1.64 → 1.71. 2022–2023 sorunu değişmiyor.
- Çöküş kovaları (aynı oynaklık, bps): düşüş sonrası yükseliş günü E −44.8 / S −46.1 (120 gün); yükseliş sonrası düşüş günü E −32.6 / S −36.5 (66 gün).
- H yığını (yalnız rapor): H 2.15 / −%18.0; H + 0.5 × E 2.41 / −%21.2; H + 0.5 × S 2.37 / −%21.9.

## Okuma
Oynaklık ölçekleme hisse momentumunda çöküşleri azaltır, çünkü orada çöküşler yüksek oynaklık dönemlerinin içinde gelir. Kripto altcoin
momentumunda öyle değil: XSM'in kayıp günleri, stratejinin kendi geçmiş oynaklığının yüksek olduğu dönemlere toplanmıyor. Ölçek yanlış
zamanlarda küçülüp büyüyor ve çöküş günlerindeki kayıp aynı kalıyor. Kenarın 2022–2023'te olmaması da ölçekle ilgili değil.
