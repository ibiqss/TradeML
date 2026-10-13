# Sideways carry / funding / basis legs: results (2026-10-13; exploration, not evidence)

Plan: `PLAN.md`, written before any outcome was computed and not changed afterwards. Tool: `tools/agent_side_carry_study.py`
(pre-registered; outputs `side_carry.json` and the daily series `leg_series.parquet`). POST-HOC diagnostics: `tools/agent_side_carry_posthoc.py`
(`side_carry_posthoc.json`).
Selection runs 2022-03-01 → 2025-10-31. Test runs 2025-11-01 → 2026-10-11. Last 3 months start 2026-07-11. Costs are 10 bps per side per
leg, plus actual Binance funding. Returns are on **capital**: delta-neutral legs are divided by 1.5 (spot fully funded plus 50% perp
margin); perp-only legs are already on equity.
SIDEWAYS means ER14 < 0.25 at the 00:00 UTC close. About 50–53% of coin-days are sideways. For the basket split, a day counts as
sideways when at least 2 of the 3 coins are sideways.

## All 31 configs (capital basis; sw/nsw = PnL summed on sideways / non-sideways coin-days)
| family | best-looking configs (selection % / Sharpe / DD; sw / nsw) | test % / Sharpe | note |
|---|---|---|---|
| F1 carry, ungated, long-carry | t5 +15.0 / 7.8 / −0.5 (sw +7.2 / nsw +6.7); t10 +13.1 / 7.9; t20 +9.3 / 6.7 | t5 +0.5 / 2.0; t10 +0.2; t20 0 | earns the same in both states |
| F1 carry, **sideways-gated** | t5 −12.2; t10 −2.9; t20 +0.9 / 1.2 | −2.2 / 0 / 0 | ER14 flips → 228 entries × 40 bps round trip |
| F1 two-sided (reverse carry, 10%/yr borrow) | +21…+25 / ~1.1–1.2 / DD −3 | −0.2…−0.8 | reverse leg is noisy (2022 dislocations) |
| F2 funding-extreme MR (perp, sideways entry) | all negative (−10…−26) | +4…+16 | **selection failure**; test gains are not selectable |
| F3 premium-extreme MR (perp, sideways entry) | k1.0 H3 +64.3 / 0.66 / −27.6; others −20…+20 | k1.0 H3 −5.3 / −0.23 | isolated peak, all 2022 |
| F4 basis convergence, delta-neutral | −0.8…−5.1 | −0.3…−3.0 | basis moves smaller than 40 bps round trip |
| F5 Bybit-vs-Binance funding spread | −0.9…−12.5 | ≈0…−0.8 | spread too small after 4 × 10 bps |

## Pre-registered admission (family winners by plateau of selection Sharpe)
| family winner | sel>0 | sideways>0 | corr<0.3 | EW Sharpe up | admitted |
|---|---|---|---|---|---|
| CARRY_LONG_CARRY_NONE_t5 | yes | yes (+7.2) | −0.10 | 1.44 → 1.52 | **yes** |
| PREM_MR_k1.0_H3 | yes | yes (+25.7) | −0.03 | 1.44 → 1.59 | **yes** |
| FUND_MR_k1.0_H3 | no | no | −0.29 | 1.33 | no |
| BASIS_DN_k2.5 | no | no | 0.00 | 1.43 | no |
| XEX_NONE_t10 | no | no | 0.02 | 1.43 | no |
The equal-risk (inverse-vol) check agreed for every winner. For carry, equal risk puts roughly 90% of the weight on carry
(Sharpe 4.7), which is meaningless leverage.

### Rules of the admitted legs
- **CARRY_t5:** each day at 00:00 UTC, per coin (1/3 of the book), take spot long and perp short at equal notional. Open when the Binance
  7-day funding sum × 365/7 ≥ 5%. Close when it falls below 0. No sideways gate. Hold hourly with continuous rebalance.
- **PREM_MR_k1.0_H3:** this rule is perp-only. On a SIDEWAYS coin-day, if premium_z ≥ 1, short the perp; if premium_z ≤ −1, go long.
  premium_z is the 90-day z-score of the 24h mean Binance premium index. Hold 3 days from the latest trigger. Size is 1/3 of equity per coin.

### Leg results (capital basis)
| leg | period | total % | Sharpe | max DD % | trades | sideways / non-sw PnL % | corr with EW(A+B+C) |
|---|---|---:|---:|---:|---:|---|---:|
| CARRY_t5 | selection | +15.0 (notional +23.3; margin 1.0: +11.0) | 7.77 | −0.5 | 36 | +7.2 / +6.7 | −0.10 |
| | test 11m | +0.5 | 2.04 | −0.4 | 14 | +0.2 / +0.2 | +0.01 |
| | last 3m | +0.4 | 7.66 | ≈0 | | | +0.02 |
| PREM_MR | selection | +64.3 | 0.66 | −27.6 | 168 | +25.7 / +35.1 | −0.03 |
| | test 11m | −5.3 | −0.23 | −14.6 | 67 | −3.4 / −0.5 | −0.20 |
| | last 3m | +2.7 | 0.68 | | | | +0.05 |
By year, CARRY_t5 made 2022 +0.3, 2023 +4.1, 2024 +8.6, 2025 +1.6 and 2026 +0.3%. PREM_MR made 2022 **+75.1**, 2023 −15.4, 2024 +12.3, 2025 −3.0
and 2026 −3.5%.

### Basket with / without (sideways / non-sideways = sum of daily returns on market-sideways days / other days)
| basket | selection % / Sh / DD (sw / nsw) | test 11m % / Sh / DD (sw / nsw) | last 3m % / Sh / DD |
|---|---|---|---|
| EW(A+B+C) | +109.5 / 1.44 / −10.1 (+32.0 / +46.0) | +26.5 / 1.46 / −9.5 (+10.6 / +14.5) | +7.7 / 1.85 / −4.0 |
| + CARRY_t5 (EW 1/4) | +81.7 / 1.52 / −7.6 | +19.7 / 1.47 / −7.1 | +5.9 / 1.89 / −3.0 |
| + CARRY_t5, scaled to base vol | +119.7 / 1.52 / −10.0 (+34.5 / +48.3) | +26.7 / 1.47 / −9.5 (+10.6 / +14.6) | +7.9 / 1.89 / −4.0 |
| + PREM_MR (EW 1/4) | +103.0 / 1.59 / −7.8 | +18.5 / 1.40 / −6.6 | +6.6 / 1.95 / −3.0 |
| + PREM_MR, scaled | +128.4 / 1.59 / −9.1 | +21.8 / 1.40 / −7.8 (+8.9 / +12.1) | +7.7 / 1.95 / −3.5 |
| + both (EW 1/5), scaled | +138.1 / 1.67 / −8.7 | +22.0 / 1.41 / −7.7 | +7.9 / 1.98 / −3.5 |
On this market-day definition the base basket already made money on sideways days in both windows. The "lost on sideways days"
finding applies to leg A in the last 3 months (sideways days −4.8%, others +8.1%).

## POST-HOC (diagnostics after seeing the test)
Annualised Binance 7-day funding, mean (selection → test):
| coin | selection | test |
|---|---:|---:|
| BTC | 7.5% | 3.4% |
| ETH | 7.0% | 2.5% |
| SOL | −6.3% | −0.7% |

Funding is **not** higher on sideways days. For example, ETH in the test averaged 1.6% on sideways days and 3.4% on other days. In this
data, sideways markets do not carry a funding premium to harvest. The carry return in 2025–26 is about 0.5%/yr on capital, below
any funding-free cash yield.

## Verdict
Both legs pass the mechanical rule. Neither improves the test.
- Carry is a real but now tiny premium. It is uncorrelated and harmless, and it raises Sharpe only by diluting the basket. On capital it
  made about 3.8%/yr in selection and 0.5%/yr in test.
- PREM_MR is a 2022 artefact: an isolated grid peak whose neighbours are near zero or negative. It lost in test and on test sideways
  days, and the basket's test Sharpe falls from 1.46 to 1.40.
- Gating carry on sideways destroys it through churn. Funding mean reversion, basis convergence and the Bybit/Binance spread all fail
  on selection. FUND_MR made +13…16% in test, but it was negative in every selection config, so it is not selectable.
- Caveats: one test window; 31 configs and no multiple-testing correction; the Bybit price leg is not modelled; spot borrow at 10%/yr is
  assumed; hourly-close simulation; decision-day sideways labels are ex-ante (ER14 at 00:00).
