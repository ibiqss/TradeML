# Equity Event Backtest Contract

## Scope

- U.S.-listed common stocks.
- Regular-session entries only.
- Fifteen-minute decision bars derived from canonical one-minute bars.
- Initial holding horizon: one to five trading sessions.
- Long-only version 1.
- Research only; no strategy promotion.

## Information timing

An event becomes knowable at `max(published_at_utc, received_at_utc)`. Revised
documents are separate versions. Features may use only event versions and bars
known at the decision timestamp.

Version 1 accepts only filings disseminated from the previous XNYS close through
09:15 ET on the decision session. Filings after 09:15 ET and during the regular
session are excluded rather than remapped. The first bar is 09:30-09:45 ET; a
decision at 09:45 ET uses the 10:00 ET minute open as the earliest entry reference.

Same-bar signal and fill are forbidden. Hard-coded UTC session times are
forbidden. Early closes follow the exchange calendar.

## Fill model

The free-data event study uses the 10:00 ET minute open and reports gross returns,
10 bps round-trip net returns, and a 20 bps round-trip stress. It does not claim a
quote-derived fill. The diagnostic stop is first-15-minute low minus 0.10 ATR20
and remains a path metric until a portfolio backtest is authorized.

The engine must model:

- commissions and regulatory fees where applicable;
- partial or rejected orders under participation caps;
- gap-through-stop fills at the next executable price;
- simultaneous signals competing for finite cash;
- non-fractional shares unless the execution account confirms fractional-order
  support for the selected order type;
- market halts and missing quotes;
- no fill when the security is not tradable.

## Portfolio rules

The blueprint freezes per-trade risk, gross exposure, maximum concurrent
positions, sector concentration, per-name cap, and daily loss block. Position
sizing uses the stressed stop distance and available settled/usable buying power.
Rejected signals are logged with the exact reason.

## Validation split

Use expanding or rolling walk-forward folds followed by one untouched chronological
holdout. Security rows from the same event cannot cross train/test boundaries.
Parameter selection sees training folds only. The final holdout is evaluated once
per frozen blueprint version.

## Controls

At minimum compare against:

- randomly shifted event dates preserving weekday/month structure;
- matched non-event securities/days;
- entry delayed by one additional bar;
- simple gap-only and market-regime-only baselines;
- SPY and sector-relative returns;
- zero-information random selection with matched trade count.

## Stress matrix

- base, 1.5x, and 2x spread/slippage;
- one-bar entry delay;
- worse gap-stop execution;
- missed best decile of fills;
- removal of the top five trades;
- sector and year leave-one-out;
- capacity/participation caps;
- alternative but plausible corporate-action processing.

## Required gates

The initial blueprint pre-registers exact numeric gates. In addition, every run
must pass data audits, trade-ledger audit, walk-forward discipline, placebo
controls, concentration checks, and a reproducible evidence manifest. The free
study can return only `REJECT`, `REDESIGN`, or `PROMISING_NEEDS_MORE_DATA`; it
cannot approve paper or live trading.
