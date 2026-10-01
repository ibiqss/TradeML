# Runtime implementation

`live_botv2.py` is the process entry point. Runtime orchestration and safety
controls live under `core/`; strategy adapters and frozen profiles live under
`strategies/`.

Research output enters this layer only through a validated, versioned shadow
bundle. Live approval is a separate gate and remains disabled during the
pipeline freeze.

## Leveraged paper profile

The explicit incubation profile is
`analysis/strategy_factory/risk_profiles/shadow_10x_risk5.json`: a 10x
leverage cap with a 5% wallet-risk budget, sized from the causal protective
stop plus cost buffer. This is a provisional risk guardrail; it does not
select a strategy's stop, target, trailing, or time exit. It is applied only when an immutable bundle declares
the matching profile ID and risk-sizing policy. Missing, inverted, or
over-wide stops fail closed before fill; live execution stays disabled.

The frozen five-candidate catalog is still 1x fixed-notional evidence until
its stop/exit fields are replayed under this profile. See
`analysis/reports/execution_profiles_10x_risk5_20260903.md` for the readiness
decision and per-candidate stop coverage.
