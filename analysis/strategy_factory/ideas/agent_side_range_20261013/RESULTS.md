# Sideways range-edge reversal — results (2026-10-13)

Status: EXPLORATION_ONLY_NOT_EVIDENCE. Plan: `PLAN.md` (written before the run, unchanged). Tool: `tools/agent_side_range_study.py`.
Raw: `agent_side_range.json`, `selection_grid.csv`. Post-hoc: `tools/agent_side_range_posthoc.py` (labelled POST-HOC).

## Verdict: no candidate admitted.
- 60-config grid: 54/60 negative selection Sharpe. E1 (zone) and E3 (ATR band) negative in all 40 configs; only E2 (reclaim, N=10) ever positive.
- Per-family winners (selection Sharpe): E1_N20_CC_T48 −0.19, **E2_N10_CO_T96 +0.33**, E3_N20_CC_T96 −0.86.
- E2_N10_CO_T96 (closest): selection +17.7% / Sh 0.33 / DD −30% / 296 trades; SIDEWAYS coin-days +33.5% (+1.6 bps/coin-day), non-sideways −11.1%;
  corr with EW basket −0.25 (sel), −0.24 (test); basket (A+B+C)/3 sel Sharpe 1.264 -> with it /4 1.249 => fails rule 3. Plateau: N=20 neighbours −0.84/−0.97,
  T=48 −0.29 => isolated peak. Test +0.2% / Sh 0.09 / DD −11.6% / 75 trades (sideways +0.09%, non-sideways +1.25%); last 3m +5.9% / Sh 2.24 / 20 trades.
- Basket EW(A+B+C): sel (2023-03+) +56.0% / 1.26 / −10.1%; test +26.5% / 1.46 / −9.5%; last 3m +7.7% / 1.85 / −4.0%.
  With E2_N10_CO_T96: sel +38.8% / 1.25 / −9.8%; test +20.1% / 1.53 / −5.2%; last 3m +7.4% / 2.27 / −2.9%.

## POST-HOC: the SIDEWAYS label does not persist
P(next-14-day ER14 < 0.25 | today's ER14 < 0.25) = 0.53 / 0.49 / 0.48 (BTC/ETH/SOL) vs 0.53 / 0.50 / 0.54 when not sideways today.
Next-day |return| is only ~10-15% smaller. A strategy gated on today's ER14 is gated on a label with ~no forecasting power for the next two weeks.
