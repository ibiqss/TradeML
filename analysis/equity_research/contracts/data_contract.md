# Equity Data Contract

## Identity

Ticker is not a permanent identity. Every table uses a stable `security_id` and
also records `symbol_as_of_event`. Joins by today's ticker are forbidden.
Instrument history must include effective intervals, ticker changes, mergers,
spinoffs, acquisitions, and delistings.

## Universe

Universe membership is computed using only information available at the
membership decision time. A present-day constituent list cannot be projected
backward. Every eligibility row records:

- `security_id` and historical ticker;
- `decided_at_utc` and effective interval;
- security type and primary listing;
- trailing price, dollar volume, and trading-day history used by the filter;
- inclusion/exclusion reason;
- source dataset version and hash.

Version 1 permits U.S.-listed common stocks only. ETFs may be context assets but
not trade candidates. ADRs, OTC securities, warrants, units, preferred shares,
closed-end funds, leveraged/inverse ETFs, and penny stocks are excluded.

## Market bars

Canonical raw minute bars contain:

- `security_id`, `symbol_as_of_bar`, `timestamp_utc`;
- unadjusted `open`, `high`, `low`, `close`, `volume`;
- transaction count when available;
- session label: `premarket`, `regular`, `postmarket`;
- provider, feed, ingestion time, and source hash.

Timestamps denote the opening instant of the interval. Duplicate keys are
forbidden. OHLC invariants and non-negative volumes are mandatory. Missing bars
are not forward-filled. Zero-trade intervals stay absent unless the source
explicitly emits them.

## Corporate actions and adjustments

Raw bars remain unadjusted. Split-adjusted research views are derived using
point-in-time corporate actions. Dividend-adjusted total-return series may be
used for benchmarks but never for executable intraday prices. Every derived
dataset records adjustment factors and source hashes.

## Events

Every event follows `event_record.schema.json`. The following clocks must remain
distinct:

- source publication time;
- first observed/received time;
- ingestion time;
- effective market-session date.

Backtests use the latest of publication and first-observed time. Later document
amendments create new event versions and cannot rewrite old records.

For historical SEC filings, `received_at_utc` is set equal to EDGAR acceptance /
dissemination time and explicitly labeled `source_dissemination_proxy`; it is not
represented as a captured websocket receipt. Version 1 includes an event only
when acceptance is from the previous XNYS close through 09:15 ET on the decision
session. Later and regular-session filings receive an exclusion reason.

## Calendars

Store UTC, evaluate sessions using `America/New_York`, and use an exchange
calendar that represents holidays, daylight saving transitions, early closes,
and unscheduled closures. Hard-coded UTC market-open hours are forbidden.

## Required audits

- schema and type validation;
- uniqueness and monotonicity;
- OHLC and volume invariants;
- session/calendar alignment;
- missing-day and missing-bar coverage;
- split discontinuity and adjustment reconciliation;
- ticker-history and delisting coverage;
- event timestamp completeness and ordering;
- event-to-security join coverage;
- deterministic rebuild hash;
- random raw-document and bar samples against the source.

Any failed identity, timing, or survivorship audit blocks event studies and
backtests.

Raw 1m files remain unadjusted. The event-study minute, 15m and 1D views are
split-adjusted from a separately hashed corporate-action table. Failure to
resolve that table marks affected event windows incomplete.
