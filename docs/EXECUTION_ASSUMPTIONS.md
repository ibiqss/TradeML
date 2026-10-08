# Economic model assumptions — 2026-10-08

This is the short authoritative model index, not a strategy/shadow approval.
Signal cadence remains 1h. The same funded Backtrader engine owns entries,
protection, timed exits, fees, funding and the shared cash ledger. Existing
registrations, profiles, claims, reports and historical gate outcomes are not
rewritten. Every source/model change requires a NEW immutable registration.

## Stops: three explicit, non-interchangeable modes

| Model | Trigger / executable price | Status |
|---|---|---|
| `mark_cross_adverse_trade_range_v1` | Hourly mark crosses; traded open on mark-open breach, otherwise the adverse traded hourly extreme | Preserved conservative diagnostic/stress scenario, NOT typical market execution or a mathematically guaranteed loss bound |
| `mark_cross_first_5m_close_diagnostic_v1` | First paired 5m mark interval crossing; traded open for that interval's opening breach, traded close for an intrainterval breach | NEW v1/v2 delayed diagnostic; explicitly permits up to 5m detection delay; NOT tick reconstruction or shadow admission |
| `observed_depth_mark_events_v1` | Received mark event crosses; after registered latency, sweep available bid/ask depth, retain partial quantity and deadlines | Conditional observed-book replay; still NOT guaranteed exchange execution |

The NEW 5m mode requires separately registered `ohlcv_5m` AND `mark_price_5m`
data for every symbol. Exactly 12 complete UTC subbars per source hour must
aggregate to the exact registered hourly mark/traded OHLC. Gaps, duplicated,
nonfinite, naive, contradictory or absent inputs reject execution. Their
contents enter the financial input hash. Existing profiles keep their original
mode: no silent default replacement or borrowed PASS.

Mark is a trigger basis, not the price at which the contract necessarily trades.
Using 5m TRADE lows as MARK lows or filling at the mark threshold is forbidden.
The review's `max(stop, open)` formula would be optimistic for a LONG sell gap
even on a single price series. The new paired-price model does not need that
interpolation. Unknown intrainterval order is explicitly retained as an interval;
the model exits at its end, not an invented tick. It can under/overestimate a
real stop-market fill. Realistic admission continues to require event facts.

5m execution is NOT general 5m signal support. The new mode is admitted for
v1 single-position and v2 shared-wallet diagnostic financial profiles
(including the explicit v8 single-wallet compatibility policy). In v2 each
leg stops at its own first crossing interval; this is consistent because the
economic broker evaluates entries, wallet limits, drawdown halts and
maintenance only at hour boundaries and has no intrahour liquidation, so
cross-leg intrahour order changes no shared state (2026-10-08). Release/runtime
profiles, 5m joint raw MC block transport and subbar-aware full scientific
evidence are not admitted. In particular, an hourly MC cannot be used for this mode and
fails `CAPABILITY_REQUIRED`. Release/runtime v8 is still unsupported.

## Cost and cash clocks

- Current pinned fees/slippage are NOT reduced to manufacture alpha. The
  diagnostic engine charges both as explicit commission components on actual
  entry/exit notional. Thus “20bps round trip” is the flat-price approximation;
  exit-notional costs change with price. Leverage is not an alpha multiplier.
- The adverse range and residual slippage are distinct declared model choices,
  not two separately observed execution losses. Do not call their difference
  recoverable profit. A real correction requires full lifecycle reexecution:
  stop times, funding, pauses, cash and subsequent accepted entries can change.
- Symbol/notional-specific slippage needs captured executions/books and a locked
  calibration; illustrative BTC2bps/SOL10bps are not measurements. Maker fill
  probability, queue priority and adverse selection remain unsupported here.
- Funding at entry time precedes the new entry; at an exit time it precedes exit.
  The 5m model pays actual events before/AT its subbar exit, including an exact
  hour-boundary settlement, never after it. Credits never subsidize an assumed
  power-planning cost floor. Sparse payments do not establish completeness.
- Historical mark/trade candles and assumed delays do not prove receipt-time
  availability. A +5/10min sensitivity is DIAGNOSTIC, never “temporary PIT PASS”.

Primary semantics: [Binance conditional order API](https://developers.binance.com/docs/derivatives/usds-margined-futures/trade/rest-api/New-Algo-Order)
distinguishes mark/contract trigger type; [Backtrader execution documentation](https://www.backtrader.com/docu/order-creation-execution/order-creation-execution/)
describes its OHLC stop model. Neither is evidence of a particular historical
fill. Exchange conformance tests here are MODEL/synthetic tests, not exchange
integration attestations.

## Power, selection and synthetic controls

New v2 declarative registrations declaring `change_scope: ["mechanism", ...]`
must carry `research_feasibility` BEFORE registration/claim. Actual bounded,
unique train-observation rows in a registered calibration artifact supply std;
evaluation/holdout/outcomes outside train and metadata-only calibration reject.
Expected trade count, conservative effective sample fraction, gross-edge
hypothesis, nonnegative funding debit, alpha, desired power and total hypothesis
budget are explicit locked ASSUMPTIONS. Current profile costs supply the floor.
Forecast trade count is also bounded by the registered evaluation hours and
wallet/symbol slot ceiling; a billion-trade forecast cannot fake a tiny MDE.

The one-sided normal planning approximation is
`MDE_net=(z_(1-alpha/M)+z_power)*std/sqrt(n_eff)` and
`required_gross_edge=cost+MDE_net`. An infeasible new mechanism registration is
blocked without a claim. Example: n90/std200/alpha5%/power80%/M1/independent
assumption → MDE≈52.42bps, gross requirement≈72.42bps at20bps cost, not42bps.
Dependence and larger hypothesis budgets raise it. Actual strategy power may
be worse; this is neither measured sensitivity nor scientific PASS. Existing
registered plans stay readable/idempotent. Maintenance/validation-only plans
without this record are not retroactively invalidated or alpha-search-ready.
Declaring a mechanism experiment as validation-only to evade the check violates
the research protocol; the pipeline cannot detect the author's intent.

`research_statistics.py` implements DSR arithmetic on comparable unannualized
calendar returns and BH/BY adjusted p-values. These are DIAGNOSTICS, not added
admission gates. DSR needs complete search history, comparable trial-Sharpe
variance, an effective trial-count method and serial-dependence treatment.
Incomplete history or seen confirmation remains `NOT_VALIDATED`, even with a
computed diagnostic probability. Error claims stay counted in accounting but
are never inserted as invented zero-Sharpe observations. BY permits arbitrary
dependence given valid p-values; BH requires its dependence assumptions. Neither
corrects invalid adaptive p-values or makes inspected periods unseen.
Near one fractional effective trial, the asymptotic DSR benchmark is bounded
below by the zero-null benchmark; searching cannot increase significance by
producing a negative expected maximum.
Reference: [Bailey / López de Prado original DSR paper](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).

`tests/test_execution_assumptions.py` injects known0/10/20/40bps moves in SYNTHETIC
raw prices, checks every mask against the separate scalar oracle and executes
the same funded wallet on both directions. Costs correctly kill10bps while
40bps survives this deterministic fixture. This tests wiring/arithmetic, NOT
the empirical power of all16 gates. Existing generic registered/control tests
exercise the report chain. No test is a real candidate PASS, forward capture
or simulation of every live-market microstructure condition.

## Remaining work: do not claim it completed

- Local BTC/ETH/SOL traded5m files exist; matching historical5m mark files were
  not present in this review. No fabricated mark data, network backfill or
  120-mechanism rerun was performed. Existing results remain their original
  status; comparisons after a model change need a separate NON_COMPARABLE
  comparison artifact, never rewriting historical results.
- Actual campaign DSR/FDR inference cannot be asserted without a complete,
  comparable selection/calibration ledger and valid hypothesis p-values.
- Receipt collector code/opt-in already exists; activation/deployment was NOT
  performed. Use the [runbook](RULE_PIPELINE_RUNBOOK.md) with a separately
  authorized capture directory/server scope. Capture is not strategy activation.
- Cross-sectional dynamic rankings across11coins, two-leg spot/perp carry,
  volatility-target sizing, maker execution and horizon/cadence extensions
  are separate maintained capabilities, NOT automatic consequences of baskets.
  Delta-neutral does not mean funding/basis/margin/liquidation risk-free.
- Legacy lab moves need an import and pinned-reference migration manifest;
  moving them blindly would break readable historical evidence. Nothing was
  deleted or bulk-moved in this change.

No new governance gate or report schema was introduced. Terminal reporting uses
the new `evaluation_close_clock_v3` publication directory to fix the misleading
MC count; prior v2 report bytes remain immutable. Zero evidenced simulations is
reported as zero, not the locked1000-path budget.
