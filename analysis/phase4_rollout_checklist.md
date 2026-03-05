# Phase-4 Rollout Checklist (SOL -> ETH)

## Preconditions (must pass)
- Latest pipeline run completed with holdout split.
- `phase4_walkforward.json` contains at least 1 promoted strategy.
- Reject reason histogram reviewed.
- No critical parity health alarms in latest live diagnostics.

## SOL Canary
1. Activate best promoted strategy only.
2. Run with conservative risk budget.
3. Monitor for at least one full market session.
4. Verify:
   - signal generation exists
   - block reasons are explainable
   - no repeated CVD parity guard issues

## ETH Onboarding
1. Run full pipeline for ETH with same gates.
2. Promote only if gates pass.
3. Enable ETH with lower exposure cap than SOL initially.
4. Monitor cross-symbol exposure and drawdown.

## Portfolio Guardrails
- Per-symbol exposure cap enabled.
- Total portfolio exposure cap enabled.
- Weekly DD guard enabled.

## Go/No-Go
- GO: stable metrics + acceptable DD + consistent signal quality
- NO-GO: unstable window metrics, unexplained no-trade behavior, parity warnings
