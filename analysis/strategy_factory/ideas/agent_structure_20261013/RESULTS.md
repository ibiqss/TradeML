# Cross-asset / market-structure study — RESULTS (2026-10-13, exploration, not evidence)

Plan: `PLAN.md` (written before outcomes). Tool: `tools/agent_structure_study.py`; raw: `out/results.json`, daily equity curves `out/curve_*.parquet`.
Costs 10 bps/side + actual funding. SELECTION 2022-03-01 → 2025-10-31, TEST 2025-11-01 → 2026-10-11, LAST3 2026-07-11 → 2026-10-11.
Engine sanity check: equal-weight 1/3 long from 2025-11-01 → −34.9% (benchmark price-only −33.6%; difference = costs + funding).

Benchmark (equal-weight buy-and-hold): SELECTION +91.2% (DD −77%), TEST **−33.6%** (DD −58%), LAST3 +36.2%.

## Pre-registered picks (selection = best SELECTION Sharpe per family, ≥30 trades; F5 ≥20)

| family | winner | SEL ret / Sh / DD | TEST ret / Sh / DD / trades / win% | LAST3 ret | live position (notional/equity) |
|---|---|---|---|---|---|
| F3 xs+trend (**overall pick**) | L28 both | +344% / 1.17 / −46% | **−8.2% / −0.17 / −27% / 78 / 33%** | −0.9% | long SOL 0.50, short ETH 0.51 |
| F2 xs momentum LS | L14 daily | +202% / 1.03 / −35% | −17.2% / −1.20 / −24% / 118 / 52% | +0.2% | long BTC 0.51, short SOL 0.50 |
| F4 xs + regime | L14 high dispersion | +142% / 0.98 / −33% | +2.4% / 0.27 / −7% / 54 / 50% | −0.1% | long BTC 0.50, short SOL 0.50 |
| F5 weekly breakout 1% risk | N4 M2 no filter | +49% / 0.83 / −20% | +3.2% / 0.39 / −7% / 23 / 35% | +0.6% | small longs BTC/ETH/SOL (0.05–0.09) |
| F1 ratio trend | SOL/BTC SMA20 | +114% / 0.74 / −37% | +5.1% / 0.37 / −12% / 68 / 47% | +5.0% | long BTC 0.49, short SOL 0.46 |
| F6 lead–lag | k1 h24 Z2 | −24% / 0.04 / −68% | −44.7% / −1.51 / −59% | +14.0% | flat |

Post-hoc (not in plan): equal-weight daily blend of F1–F5 winners: SEL +171% (Sh 1.18, DD −20%), TEST −2.7% (DD −11%), LAST3 +0.9%.

## Findings
- 14-day cross-sectional momentum (F2 L14 D): yearly +61% (2022), +100% (2023), −9% (2024), −6% (2025), −7% (2026 YTD). Confirms the
  earlier finding: it died after 2023; TEST −17%. All F2 cells negative in TEST except L56 weekly (+2%, selection Sharpe −0.87).
- The overall pick (F3 L28 both) beat buy-and-hold by ~25 points but still lost money (−8%); 2024 −26%, 2026 YTD −18%.
- F3 L56 both shows TEST +39% / LAST3 +16%, but its SELECTION Sharpe was 0.26 (2024 −17%, 2025 −5%) — post-hoc, not claimable.
- Ratio trend: only SOL/BTC SMA20 kept a small positive edge (TEST +5%, 2024 +6%, 2025 −7%, 2026 +5.5%); ETH/BTC SMA10 −40% in TEST.
- Weekly structure (F5): only short lookback N4 positive in TEST (+3 to +7%, tiny because 1% risk sizing → ~5–10% notional); N8/N13 negative.
- Lead–lag: no BTC → alt catch-up. Selection OLS: controlling for its own move, BTC's past 1–24h return predicts SOL's next 1–24h
  return NEGATIVELY (t −2.7 to −4.0), ETH insignificant. Every F6 cell lost money in SELECTION (−24% to −88%).

## Current read (data end 2026-10-11 11:00 UTC)
- Returns 7d/14d/28d/56d/90d/365d: BTC −2.1/−1.7/+7.4/+31.6/+30.1/−26.4; ETH −6.9/−7.2/−1.0/+32.8/+38.4/−34.6; SOL −8.6/−10.0/+7.4/+45.1/+42.2/−41.8.
- ETH/BTC 0.03013: below SMA10/20/50 (−3.2/−4.5/−4.7%), ~SMA100, above SMA200 (+2%); 30d −5.4%, 90d +6.4%, 1y −11%; 365d pct-rank 45.
- SOL/BTC 0.001317: below SMA10/20/50 (−4.7/−5.6/−1.8%), above SMA100/200 (+4/+10%); 30d +2.2%, 90d +9.2%, 1y −21%; pct-rank 61.
- Weekly (last completed week, close 2026-10-04): BTC 86,483 and ETH 2,726 closed at new 13-week closing highs; SOL 121.54 just under (121.94).
  The current (incomplete) week has given that back: BTC 82,959 (−4%), ETH 2,500 (−8%), SOL 109.3 (−10%), ETH and SOL below their
  2-week lows (2,626 / 110.59), BTC above (80,819).
- Dispersion of 14d returns: 65th pct of last year (filter on); mean 30d correlation 0.89 (62nd pct, high). 30d beta to BTC: ETH 1.12, SOL 1.35.
- Short-horizon cross-asset signals agree: long BTC / short SOL (F1, F2, F4). F3 (28d) says long SOL / short ETH. Weekly F5 holds small longs.
