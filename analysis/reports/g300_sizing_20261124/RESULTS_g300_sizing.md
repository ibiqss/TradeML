# G / H at 300 USD: gross cap, leverage, lots — results (2026-11-24)

Plan: [PLAN_g300_sizing.md](PLAN_g300_sizing.md) (commit 7642ecb0, before results). Code `tools/g300_sizing.py`. Raw: `raw/`.
Window 2022-03-01 .. 2026-10-14, scale 1.5. Book matches research_core F1 exactly (check True). Ledger: G_300, H_300 (MEASURED).

| Leg | Variant | Sharpe | Total | MaxDD | Worst day | Longest underwater | half1 / half2 / test |
|---|---|---:|---:|---:|---:|---:|---|
| G | IDEAL | 1.93 | +5217 % | -38.0 % | -11.9 % | 341 d | 2.62 / 0.87 / 2.36 |
| G | L300_CAP1 (1x) | 1.72 | +1383 % | -35.9 % | -8.7 % | 345 d | 2.50 / 0.66 / 2.03 |
| G | L300_CAP2 (2x) | 1.92 | +4857 % | -35.5 % | -11.9 % | 338 d | 2.62 / 0.93 / 2.25 |
| G | SOL_L300 | 1.49 | +538 % | -27.6 % | -9.3 % | 742 d | 2.23 / 0.02 / 2.36 |
| H | IDEAL | 2.14 | +16257 % | -26.3 % | -11.3 % | 123 d | 2.67 / 1.33 / 2.46 |
| H | L300_CAP1 (1x) | 1.79 | +1658 % | -26.3 % | -10.0 % | 272 d | 2.50 / 0.94 / 1.66 |
| H | L300_CAP2 (2x) | 2.08 | +9282 % | -26.3 % | -8.4 % | 123 d | 2.65 / 1.29 / 2.22 |
| H | SOL_L300 | 1.58 | +788 % | -27.8 % | -9.0 % | 540 d | 2.03 / 0.44 / 2.36 |

Cap anatomy (IDEAL): the 1x cap binds on 24 % of days (G and H; 2x: 1.7 % G, 5.0 % H), mean factor 0.75 (G) / 0.68 (H).
Those days average +99 bps (G) / +132 bps (H) against +5 bps on other active days and carry 89 % (G) / 92 % (H) of all net.
The 1x cap cuts exactly the days the strategy earns on.

## Decisions (plan rules)
1. Leverage: **2x + cap chosen for both legs.** 2x vs 1x paired Sharpe gain G +0.20 (p 0.026), H +0.29 (p 0.005); MaxDD not deeper;
   worst day -11.9 / -8.4 % (> -15 %).
2. H vs G (in L300_CAP2): Sharpe gain +0.16, p 0.128, period gains +0.03 / +0.35 / -0.02 -> **H does not replace G**; G stays, H paper-watch.
3. 1x cap cost (IDEAL -> L300_CAP1): G 0.21 (under 0.30), H 0.35 (over 0.30, flagged).
4. SOL-only at 300 USD: Sharpe 1.49 / 1.58 and longest underwater 742 / 540 days; half2 (2024-25) near zero for G.

Not modelled: 4-sigma disaster stop, market fallback on limit miss, intraday liquidation (2x isolated ~50 % adverse move; the
4-sigma stop sits at ~10-13 %). DD figures at scale 1.5 are 1.5x the scale-1 research figures.
