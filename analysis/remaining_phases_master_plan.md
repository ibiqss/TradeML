# Remaining Phases Master Plan (Phase-3 + Phase-4 + Final Rebuild)

## Status Snapshot
- Phase-1 (Observability): in progress/mostly done
- Phase-2 (Stability gates + explainable WF): done
- Remaining: Phase-3, Phase-4, full validation, fresh strategy regeneration

---

## Phase-3 — Live/Backtest Parity Hardening

### Goal
Reduce behavioral mismatch between backtest assumptions and live execution.

### Scope
- `live_trading/core/data_fetcher.py`
- `live_trading/strategies/indicator_combo.py`
- runtime diagnostics (signal/block/parity logs)

### Tasks
1. Raw klines parity reliability
   - harden raw klines call path
   - expose success/failure counters
2. CVD guard refinement
   - strict taker_buy_volume quality checks
   - explicit skip reason path when CVD parity not satisfied
3. Skew control refinement
   - closed-candle aware skew checks
   - keep warn-only unless explicitly configured as hard block
4. Live parity diagnostics
   - periodic parity health line: raw_klines_ok/fail, skew stats, cvd skips

### Exit Criteria
- CVD combos never run on degraded taker_buy_volume quality.
- Parity diagnostics visible in logs and explain live no-trade conditions.

---

## Phase-4 — Multi-Asset Readiness (SOL -> ETH)

### Goal
Prepare production-safe expansion from SOL to ETH without risk blowup.

### Scope
- strategy deployment checklist
- multi-symbol risk constraints
- rollout process docs

### Tasks
1. Deployment gates before live activation
   - only promoted strategies eligible
   - gate snapshot archived with strategy artifact
2. Symbol-specific constraints
   - per-symbol max exposure
   - portfolio max exposure
   - simple correlation-aware cap policy
3. Rollout protocol
   - SOL canary window first
   - ETH onboarding only after SOL metrics stable

### Exit Criteria
- Strategy artifact includes gate pass evidence.
- Risk caps enforced before enabling ETH route.

---

## Final Validation & Strategy Regeneration

### A) Test/Validation Matrix
1. Syntax compile validation (changed modules)
2. Unit tests (phase-related modules)
3. Pipeline dry-run sanity
4. Walk-forward artifact schema check

### B) Regeneration Procedure
1. Run full pipeline with holdout + stability gates
2. Review `phase4_walkforward.json` reject/promote reasons
3. Pick best promoted candidate
4. Update `strategies/active.json`
5. Start controlled live canary

### C) Canary Acceptance
- signal generation > 0
- block reasons explainable
- no parity red flags
- acceptable DD and execution behavior

---

## Suggested Execution Order
1. Finish Phase-3 code
2. Finish Phase-4 guardrails/docs
3. Run full validation matrix
4. Regenerate strategy from fresh pipeline run
5. Controlled live canary on SOL
6. ETH integration step
