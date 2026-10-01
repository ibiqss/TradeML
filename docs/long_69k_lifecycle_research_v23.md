# Frozen 69k LONG — Lifecycle Research Program v23

## Objective and boundary

The 250-trade 69k LONG parent signal is frozen.  This program does not change
its signal mask or silently turn a management experiment into a new strategy.
It asks one narrower question at a time:

> Can an entry, parent, add or portfolio-management overlay improve
> **realizable wallet return per unit of risk** without using future data or
> assuming an intrabar MFE was filled?

No result from this program creates an active strategy, shadow bundle or live
configuration.  Every successful experiment remains `RESEARCH_MORE` until it
passes the declared validation gates.

## Non-negotiable execution contract

1. A discretionary decision uses a fully closed 5m candle.
2. A discretionary exit, trim, extension or re-add fills at the next 5m open.
3. A protective stop is active throughout a candle.  A gap through the stop
   fills at that candle's open; otherwise it fills at the stop price.
4. Parent, Add1 and Add2 have separate entry, exit, costs, horizon, PnL and
   reason fields.
5. A parent exit force-closes same-direction add legs; an add exit never
   changes the parent.
6. Missing exact 5m bars, malformed OHLC or unavailable next open are
   `NON_COMPARABLE` / `INCOMPLETE`, never interpolated.
7. Add allocation cannot be positive while the parent mark is non-positive.
8. Wallet comparison is valid only when parent contract status is explicitly
   `FROZEN_REFERENCE` or independently parity-approved.

The code contract is implemented in
`analysis/strategy_factory/lifecycle_contract.py`.

## Research lanes

### A. Add lifecycle first — frozen parent preserved

Run the same source-authorized Add1/Add2 entry events on 5m execution with
independent add horizons `12/24/36/48h`.

Required outputs per add leg:

- gross/net return, MAE/MFE, holding time and exit reason;
- `ADD_MAX_TIME`, `HARD_STOP`, `HARD_STOP_GAP`, `PARENT_EXIT` and partial
  exit counts separated;
- direct add PnL, not parent-plus-add PnL mislabeled as add alpha;
- base and stress wallet replay with the frozen parent unchanged.

This answers which horizon is economically best for *the later continuation
leg*, not for the parent.

### B. Parent dynamic horizon — isolated exploratory branch

Only after lane A is clean, test `48 -> 72 -> 96h` for the parent.  At each
checkpoint extension requires only contemporaneous data:

- positive current return;
- recent new-high production;
- path efficiency and short momentum;
- optional flow/OI support after data coverage is audited.

This branch changes the parent exit contract and must therefore never be
reported as an improvement over the frozen 69k core without an explicit
parent parity comparison.

### C. Add-only partial de-risk

The first permitted form is deliberately small:

```text
meaningful running MFE
+ long stale-high period
+ high giveback
+ weak recent momentum
=> reduce only a fraction of the add at next 5m open
```

The parent remains untouched.  A rule passes only if its event study shows
that add future expectancy declines around the trigger, rather than merely
looking attractive in the final PnL labels.

### D. Dynamic add sizing

The add fraction is limited by all of:

```text
continuation state score
parent-positive gate
local stop + cost distance
separate overlay risk budget
parent-notional ceiling
portfolio/global open-risk cap
```

The score is a transparent, causal state descriptor.  It is not optimized as
a black-box label classifier.  Its mapping to size must be monotonic in
train, tune, lockbox and rolling walk-forward before an increase in exposure
is allowed.

### E. Entry timing

Keep the original core as a control.  A new entry policy must make the setup
and trigger distinct:

```text
1h setup becomes active
-> bounded 5m confirmation window
-> pullback/reclaim + acceptance + flow/OI/breadth check
-> next 5m open entry, otherwise skip or explicit timeout behavior
```

Every new entry policy receives its own post-entry horizon and stop.  Reusing
the original trade's exit index after delaying an entry is forbidden.

### F. Portfolio allocation

At coincident BTC/ETH/SOL signals, allocate by independently validated
expected-edge score per incremental risk, subject to:

- global open-risk cap;
- symbol and sleeve caps;
- rolling correlation/beta group cap;
- volatility-normalized stop distance;
- deterministic tie-breaking.

This is a scheduler, not a source of alpha.  It cannot use final trade return
to choose the order.

### G. Re-entry and regime transition — later lanes

Re-entry is distinct from an add: it needs a new continuation setup after a
prior reduction/exit, a cooldown and fresh-high/flow confirmation.  Regime
transition research may suspend new parent entries or add budget, but it must
not retroactively close a valid parent just because the classifier changed.

## Acceptance sequence

For each lane, in this order:

1. Source and 5m coverage audit.
2. Exact lifecycle ledger audit and no unresolved legs.
3. Base and stress wallet replay.
4. Chronological train/tune selection, then untouched lockbox.
5. Rolling walk-forward with parameters selected only from earlier folds.
6. Shifted/random timing controls where the lane creates a timing claim.
7. Independent implementation parity against the event ledger.
8. Shadow execution reconciliation before any observational bundle.

The final decision fields are separate:

```text
contract_status
research_validation
shadow_observation_permission
live_eligibility
```

None implies the next one.

## Implemented entrypoint

```powershell
python analysis/strategy_factory/long_69k_lifecycle_v23.py --quick
python analysis/strategy_factory/long_69k_lifecycle_v23.py --profile frozen_parent_add_h24_partial_derisk
```

The report and ledger are deliberately research-only:

- `analysis/reports/long_69k_lifecycle_v23_5m_20260831.json`
- `analysis/reports/long_69k_lifecycle_v23_5m_ledger_20260831.csv`
