# 15 dakikalık kırılım + TP %2 / SL %1.2 — sonuç (2026-10-19)

Plan: `PLAN_breakout15m.md` (commit 0472446d). Araç `tools/breakout15m.py`; ham `raw/breakout15m.json`. BTC/ETH/SOL, gerçek ücret. **Kabul: 0 / 2.**
Rastgele girişte braketin teorik TP oranı (driftsiz): 1.2 / (2 + 1.2) = %37.5.

| kural | dönem | işlem (günde) | TP oranı | net bps / işlem (t) | rastgele giriş (aynı braket) |
|---|---|---|---|---|---|
| B1 hızlı | seçim | 10 488 (7.8) | %38.2 | **−5.3** (−5.4) | −7.5 bps (p 0.70) |
| | yarılar | | %37.6 / %38.7 | −6.6 / −4.0 | |
| | son 11 ay | 2 255 (6.5) | %36.2 | **−10.9** (−2.7) | |
| B2 dengeli | seçim | 5 178 (3.9) | %37.0 | **−9.0** (−10.9) | −5.2 bps (p 0.66) |
| | yarılar | | %35.7 / %38.2 | −13.0 / −5.5 | |
| | son 11 ay | 1 207 (3.5) | %37.4 | **−5.9** (−5.3) | |

Okuma: TP oranı tam rastgele yürüyüş beklentisinde (%36–39 ≈ %37.5): kırılım girişi bilgi taşımıyor, kayıp = maliyet. Ekrandaki "%50 isabet" bu coin'lerde ve
4.5 yılda görülmüyor. 10x kaldıraçta işlem başı −5…−11 bps, özsermayede −%0.5…−%1.1 demek; günde ~4–8 işlemle sermaye hızla erir. Platform ekranındaki
sonuç büyük olasılıkla 109 stratejiden haftalık en şanslının seçilmesi + kısa geçmiş (ekranda iki ayda −%36 düşüş görünüyor).
