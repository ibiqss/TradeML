# New basket legs — pre-registered plan (2026-10-13, written before any outcome was computed)

Goal: find 1–3 legs with positive expected return and low correlation to the current basket
EW(A+B+C) (A = CROWD_MA200, B = TOP_FOLLOW, C = ARCH_TREND_LONG; rebuilt exactly as in `tools/crowd_basket.py`).
Exploration only, not evidence. Tool: `tools/agent_new_legs_study.py` (raw `new_legs.json` here).

## Windows (fixed)
- Selection: 2023-03-01 → 2025-10-31 (all choices made here only).
- Test (untouched): 2025-11-01 → 2026-10-11. Last 3 months: 2026-07-11 → 2026-10-11.
- BTC, ETH, SOL only; no data before 2022-01-01 (warm-up uses 2022 only for rolling stats).

## Book conventions (same as daily_book in tools/crowd_basket.py)
Hourly causal feature frames from `tools/combo_context_study.build()` (indexed by known time). Decision once a day at the
00:00 UTC known-time row, held 24 h from the next hour; weight per coin ±1/3 of equity (gross ≤ 1, no vol targeting);
10 bps × |Δw| per side, actual hourly funding paid/received on perp positions; daily P&L = sum of hourly P&L by UTC day.
Delta-neutral carry pays 10 bps on BOTH legs (spot + perp) per change; P&L = w × (spot ret − perp ret + funding).
Spot = Binance spot 1h close (known 1 h after bar open, as-of with 2 h staleness limit; stale hour → zero return).

## Candidate families and grids (17 configs + library screen)
1. CARRY (delta-neutral long spot / short perp, per coin 1/3 notional). F7 = trailing 7-day funding sum known at decision.
   Open when F7 × 365/7 ≥ θ, close when F7 < 0, otherwise keep state (hysteresis). θ ∈ {5%, 10%}.
2. VRP_FADE (volatility-risk-premium fade). IV = Deribit DVOL/100 (BTC for BTC, ETH for ETH; SOL proxy = BTC DVOL × SOL rv90 / BTC rv90,
   as in tools/agent_vol_study.py); VRP = IV − realised vol 30 d (hourly, annualised). If VRP < 0: w = −sign(return over L) / 3, else 0.
   L ∈ {72 h, 7 d}.
3. LIQ_REV (reversal after liquidation-like moves: big move while open interest falls = forced closing). At decision:
   long if ret_24h_z ≤ −k and oi_24h_z ≤ −1; short if ret_24h_z ≥ +k and oi_24h_z ≤ −1; hold H days (signal kept for H decisions,
   newest event wins). k ∈ {1.5, 2.0} × H ∈ {1, 3}.
4. WKND_REV (weekend reversal: thin-liquidity weekend moves revert when weekday flow returns). Monday 00:00 UTC:
   w = −sign(48 h return) / 3, held 24 h, flat otherwise. 1 config.
5. XS (cross-sectional among BTC/ETH/SOL, dollar-neutral): rank by L-day return; +1/3 best, −1/3 worst (momentum) or the reverse
   (reversal). L ∈ {7, 28} × {momentum, reversal}.
6. ARCH (existing library archetype streams, used as is): ARCH_TREND (two-sided TSMOM), ARCH_MEAN_REV, ARCH_BREAKOUT, ARCH_CARRY.
7. LIB_SCREEN (informational, guards against data-mining): all 182 library streams; a stream from this screen may be admitted only if it
   passes the admission rule AND its selection Sharpe t-stat (Sharpe × √years) > 3.6 (≈ Bonferroni 5% over 182).

## Admission rule (selection period only)
A config is eligible if all hold on selection:
(a) Sharpe > 0; (b) ≥ 30 days with a non-zero position (library streams: ≥ 30 non-zero return days);
(c) correlation of daily returns with EW(A+B+C) < 0.3;
(d) EW(A+B+C+L) (1/4 each) Sharpe > EW(A+B+C) Sharpe; (e) ERC(A+B+C+L) Sharpe > ERC(A+B+C) Sharpe (ERC weights fitted on selection,
same erc() as tools/crowd_basket.py).
Family winner = eligible config with the highest selection Sharpe (at most one leg per family).
Combining: rank family winners by the EW Sharpe gain in (d); add greedily, keeping a leg only if the joint EW basket's selection Sharpe
rises and the joint ERC basket's selection Sharpe rises; at most 3 legs.

## Reporting (after admission is frozen)
For each admitted leg and for the new basket vs the current EW(A+B+C) (and ERC versions):
selection / test / last-3-month total, Sharpe, max DD; correlations (selection and test);
both unscaled and scaled to the current EW(A+B+C) selection volatility (multiplier from selection only).
Also reported for every config (so failures are visible). Anything computed after seeing test results is labelled POST-HOC.
Primary comparison: EW(new) scaled to EW(A+B+C) selection vol vs EW(A+B+C).
