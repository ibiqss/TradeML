# DeepDive Trader Plan (SOL -> ETH)

## Goal
Build a robust pipeline->backtest->live loop that produces explainable, stable, and deployable strategies for high-volatility SOL first, then ETH.

---

## Phase 1 — Observability First (P0)
**Objective:** Always know *why* we got/no-got signals and trades.

### Tasks
1. Signal health telemetry (done, v1)
   - checks/generated/none/skew warnings
2. Add block-reason telemetry for entry path (start now)
   - spread_block
   - funding_block
   - loss_streak_block
   - rsi_guard_block
   - combo_filter_block
   - risk_guard_block
3. Add periodic log summary every N checks
4. Add daily no-trade diagnosis report

### Exit Criteria
- For every skipped trade, at least one reason counter increases.
- We can answer: "no trade because what?" with hard numbers.

---

## Phase 2 — Pipeline Integrity (P0)
**Objective:** Reduce lookahead/overfit risk.

### Tasks
1. Dev/Holdout split in pipeline (done, v1)
2. Holdout-only final promotion (done, v1)
3. Robustness fix for negative/invalid train score (done, v1)
4. Add fold stability gates
   - min trades per fold
   - score std threshold
5. Promotion/rejection reason trace in pipeline report

### Exit Criteria
- Promoted strategy includes explicit gate pass report.
- No strategy promoted when train<=0 robustness condition occurs.

---

## Phase 3 — Live/Backtest Parity (P0/P1)
**Objective:** Keep live behavior aligned with backtest assumptions.

### Tasks
1. CVD parity guard (done, v1)
2. Raw klines success/failure telemetry (done, v1)
3. Closed-candle skew focus and threshold tuning
4. Compare live slippage vs backtest slippage assumptions
5. Add parity health section in runtime status

### Exit Criteria
- CVD-based live signals only run on acceptable taker_buy_volume quality.
- Skew and raw klines health visible in one place.

---

## Phase 4 — SOL Stabilization -> ETH Expansion (P1)
**Objective:** Stabilize SOL then onboard ETH with shared risk controls.

### Tasks
1. SOL canary period (low risk, strict monitoring)
2. ETH pipeline run with same gates
3. Multi-symbol exposure/correlation limits
4. Symbol-specific strategy configs + unified risk budget

### Exit Criteria
- SOL stable with acceptable DD and execution quality.
- ETH onboarded without degrading portfolio risk profile.

---

## Immediate Sprint (Start Now)
1. Implement entry block-reason counters (in progress)
2. Emit SIGNAL HEALTH + BLOCK HEALTH summary logs
3. Run quick dry-run smoke
4. Review logs and adjust top 2 bottlenecks

---

## KPI Set (Operational)
- Signal conversion: generated/checks
- Trade conversion: entries/signals
- Skip reason distribution (% each block reason)
- Execution quality: fill rate, slippage bps
- Risk: daily/weekly DD, streak pause hits
- Strategy robustness: holdout score, robustness ratio, fold stability
