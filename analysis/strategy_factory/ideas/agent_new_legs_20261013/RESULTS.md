# New basket legs — results (2026-10-13, exploration, not evidence)

Plan: PLAN.md (written before outcomes). Tools: `tools/agent_new_legs_study.py` (pre-registered; raw `new_legs.json`, daily series
`leg_series.parquet`), `tools/agent_new_legs_posthoc.py` (POST-HOC; `new_legs_posthoc.json`).
Selection 2023-03-01 → 2025-10-31, test 2025-11-01 → 2026-10-11, last 3 months from 2026-07-11. Current basket EW(A+B+C) selection Sharpe 1.26.

## All candidates (selection Sharpe, corr with EW(A+B+C), EW-4 / ERC-4 selection Sharpe; test shown for transparency)
| config | sel % / Sharpe / DD | corr | EW4 / ERC4 Sh | eligible | test % / Sharpe / DD | last 3m % |
|---|---|---:|---|---|---|---:|
| CARRY_open5 (delta-neutral, open ≥5%/yr, close <0) | +21.3 / 10.3 / −0.4 | −0.07 | 1.44 / 6.74 | yes | +0.7 / 2.0 / −0.6 | +0.7 |
| CARRY_open10 | +19.5 / 9.7 / −0.4 | −0.07 | 1.43 / 6.47 | yes | +0.3 / 2.2 / −0.3 | 0.0 |
| VRP_FADE_72h (VRP<0 → fade 72h move) | +12.4 / 0.31 / −27.4 | −0.21 | 1.39 / 1.43 | yes | +37.0 / 1.32 / −12.1 | +23.6 |
| VRP_FADE_7d | −18.7 / −0.25 / −30.0 | −0.19 | 1.09 / 1.09 | no | +12.9 / 0.63 / −20.2 | +16.3 |
| LIQ_REV k1.5 H1 / k1.5 H3 / k2 H1 | +18.6 / +24.3 / +15.1 (Sh 0.67/0.59/0.61) | ≈0 / −0.13 / 0.01 | 1.39–1.45 / 1.48–1.51 | yes | +1.6 / −4.0 / −2.3 | −0.6 / −7.3 / −0.9 |
| LIQ_REV k2 H3 (ret_24h_z ≤ −2 & OI falling → long 3d; mirror short) | +38.1 / 0.96 / −12.3 | −0.13 | 1.56 / 1.72 | yes | −3.8 / −0.41 / −6.6 | −3.3 |
| WKND_REV_mon | −59.5 / −1.37 | −0.16 | | no | +0.8 | +3.1 |
| XS mom/rev 7d/28d (BTC/ETH/SOL dollar-neutral) | best +19.1 / 0.42 (mom 28d) | 0.22–0.29 | ≤1.21 | no (EW worse) | all negative (−4…−13) | |
| ARCH_TREND / MEAN_REV / BREAKOUT | 0.57 / −1.09 / 0.25 | 0.66 / −0.54 / 0.64 | | no | +18.7 / −10.5 / +8.9 | |
| ARCH_CARRY (library, on while 7d funding > 0) | +18.6 / 7.9 / −0.9 | −0.07 | 1.42 / 5.50 | yes | −0.7 / −1.42 / −2.0 | +0.7 |
Library screen (182 streams): 11 eligible, 1 admissible after the t > 3.6 multiple-testing bar (ARCH_CARRY, t 13.0). The best non-carry
eligible library stream, IND_VWAP_MR_1d_LONG (sel Sharpe 1.26, corr −0.18), made −37% in test — the bar did its job.

## Pre-registered admission (mechanical)
Family winners: CARRY_open5, VRP_FADE_72h, LIQ_REV_k2.0_H3, ARCH_CARRY (ARCH and LIB_SCREEN). Greedy by EW gain, cap 3:
LIQ_REV_k2.0_H3 (EW 1.56) → CARRY_open5 (1.73) → ARCH_CARRY (1.88). VRP_FADE_72h ranked 4th and was cut by the cap.
**Plan flaw (noted, not repaired in the primary):** CARRY_open5 and ARCH_CARRY are the same mechanism (selection corr 0.72); the
"one leg per family" rule did not stop carry entering twice through the ARCH family.

| basket | selection % / Sharpe / DD | test % / Sharpe / DD | last 3m % / Sharpe / DD |
|---|---|---|---|
| EW(A+B+C) current | +56.0 / 1.26 / −10.1 | +26.5 / 1.46 / −9.5 | +7.7 / 1.85 / −4.0 |
| EW(new, 6 legs) unscaled | +41.5 / 1.88 / −5.1 | +12.3 / 1.46 / −4.1 | +3.6 / 1.79 / −2.0 |
| **EW(new) × 1.98 (= current basket's selection vol) [primary]** | +96.4 / 1.88 / −10.0 | **+24.9 / 1.46 / −8.1** | +7.0 / 1.79 / −3.9 |
| ERC(new) unscaled (carry ≈ 90% weight) | +22.6 / 7.37 / −0.6 | +1.1 / 1.33 / −1.1 | +1.0 |
| ERC(new) × 13.5 to base vol | meaningless (carry levered 13x) | +15.8 / 1.33 / −13.4 | +13.8 |
| EW(A+B+C) × 2.02 (A risk) | +132.8 / 1.26 / −19.6 | +55.7 / 1.46 / −18.8 | +15.4 / 1.85 / −8.1 |
| EW(new) × 4.0 (A risk) | +270.6 / 1.88 / −19.8 | +52.5 / 1.46 / −16.2 | +13.9 / 1.79 / −8.0 |
Test correlations with EW(A+B+C): LIQ_REV −0.37, CARRY_open5 +0.01, ARCH_CARRY +0.01. Test quarters (base vs new scaled): nearly identical.
**Verdict:** the admitted legs raised the selection Sharpe (1.26 → 1.88) but not the test Sharpe (1.46 → 1.46); at equal risk the test
return is slightly lower (+24.9% vs +26.5%) with a smaller drawdown (−8.1% vs −9.5%). Carry earned ~0 in the test (funding was low in
2025-26) and LIQ_REV lost money. The selection Sharpe gain came mostly from carry's 2024 funding regime and does not transfer.

## POST-HOC (after seeing test; not selectable)
| basket, scaled to EW(A+B+C) selection vol | selection | test | last 3m |
|---|---|---|---|
| + CARRY_open5 (1/4) | +66.5 / 1.44 / −10.0 | +26.8 / 1.47 / −9.5 | +8.0 |
| + LIQ_REV_k2.0_H3 (1/4) | +74.0 / 1.56 / −10.9 | +24.9 / 1.46 / −7.9 | +6.5 |
| + VRP_FADE_72h (1/4) | +63.3 / 1.39 / −14.1 | +40.7 / 2.02 / −6.2 | +15.3 |
| + LIQ_REV + CARRY_open5 (carry de-duplicated) | +85.6 / 1.73 / −10.5 | +25.2 / 1.48 / −7.9 | +6.7 |
| + LIQ_REV + CARRY_open5 + VRP_FADE_72h | +88.5 / 1.77 / −14.4 | +37.6 / 2.06 / −5.8 | +13.7 |
VRP_FADE_72h was eligible under the pre-registered rule and would have been the 3rd leg had carry not been double-counted, but this is
the same leg an earlier agent found by looking at the test window (agent_vol_20261013 POST-HOC); its selection record is weak
(Sharpe 0.31, 2023 −14.5%, DD −27%) and almost all of its gain is 2026 (+36.6%). Treat as a hypothesis for the forward log, not a result.
