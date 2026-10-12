# Playbook parametre walk-forward — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit 7335115a, sonuçtan önce). Araç `tools/playbook_param_wf.py`; ham playbook_params.json.
Seçim 2022-03 → 2024-07 (plato skoru), test 2024-07 → 2026-10 dokunulmadan.

| playbook | seçilen (p1, p2, p3, H) | eğitim n / bps / t | test n / bps / t | q (tek yönlü) | ızgara test medyanı | sonuç |
|---|---|---|---|---:|---:|---|
| K1 | (−0.5, −1, 6, 24) | 39 / 26 / 0.44 | 55 / −58 / −1.46 | 0.93 | −46 | kaldı |
| **K2** | (0.5, 0.5, 12, 72) | 33 / 259 / 1.28 | **35 / 195 / 2.11** | **0.07** | 93 | **GEÇTİ** |
| K3 | uygun nokta yok (eğitimde < 30 işlem) | | | | 527 | kaldı |
| K4 | (0, 0.5, 20 g, 72) | 43 / 316 / 2.64 | 43 / 106 / 0.80 | 0.42 | 61 | kaldı |
| K5, K6, K8 | uygun nokta yok | | | | | kaldı |
| K7 | (1.5, −0.5%, 4, 48) | 41 / 96 / 0.82 | 26 / −27 / −0.32 | 0.83 | −21 | kaldı |

## K2 tanıları (önkayıtsız, sonradan)
- Yalnız bağlam (TSMOM ≤ −0.5 olan her saatte aynı stop/süreyle short): eğitim +4.4 bps (844 işlem), test −0.9 bps (901).
  Rastgele zamanlama null'u (aynı sayıda bağlam işlemi, 2000 çekiliş): test p 0.0025, eğitim p 0.004 → getiri zamanlamadan, betadan değil.
- Test yoğunlaşması: 2024 3 işlem +563, 2025 24 işlem +48, 2026 8 işlem +496 bps. BTC 11 / ETH 12 / SOL 12. Stop payı %46.

## K2 bizim motorda (run_economic_engine, idea_engine_screen.run_set; P1 profili + SCREEN_PROFILE, %2 mark stop, 72 saat, funding, 5+5 bps)
| pencere | işlem | net bps/işlem | t | PF | net USDT (10k, 2 000 notional) | maks DD | stop payı | yıllar |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A 2023-09 → 2026-10 (gerçek mark) | 31 | 146 | 1.44 | 2.00 | +903 | 3.7% | 58% | 2023 0 · 2024 +951 · 2025 −29 · 2026 +395 |
| B 2022-01 → 2023-09 (mark vekili) | 27 | 211 | 1.24 | 2.68 | +1 137 | 6.2% | 59% | 2022 +244 · 2023 −211 |
Not: motor yapısal stop (24h zirve) yerine profilin %2 mark stopunu kullanıyor. Frekans düşük: yılda ~12 işlem.
