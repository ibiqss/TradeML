# Zero-Cost Data Plan

Decision date: 2026-07-22

## Budget and authority

- Monthly external-data budget: USD 0.
- No paid trial, subscription, or payment-card entry is authorized.
- API registration that is genuinely free is permitted only when the owner
  supplies or approves the account/credential step.
- Credentials belong in `.env`; they are never committed.

## Source stack

### SEC EDGAR - selected event source

Use public submissions, filing documents, and XBRL company facts. The SEC states
that public filing access is free and its data APIs do not require API keys.
Automated access must use an identifying user agent and stay within the published
fair-access ceiling.

Version 1 focuses on 8-K Item 2.02 filings and earnings-release exhibits. This
does not claim the filing time is the company's first public disclosure time; it
only ensures the strategy never acts before the SEC-observed event timestamp.

Official references:

- https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data

### Massive Stocks Basic - selected feasibility candidate

As researched on 2026-07-22, the official pricing page advertises a free plan
with two years of history, five API calls per minute, full U.S. market coverage,
minute aggregates, reference data, and corporate actions.

This must be verified with a real free account before implementation assumptions
are frozen. The two-year limit is adequate for plumbing and early falsification,
but not for the blueprint's full five-year validation gate.

Official reference:

- https://massive.com/pricing?product=stocks

### Alpaca free IEX - non-canonical alternative

Alpaca documents that its free live stock feed is IEX only. A single-exchange
feed is not interchangeable with consolidated SIP data for volume, spread, gap,
or relative-volume research. It may later be used for adapter testing or a
clearly labeled shadow comparison, not as the canonical backtest dataset.

Official reference:

- https://docs.alpaca.markets/us/docs/market-data-faq

## Feasibility sequence

1. **Complete:** owner created a free account and stored the API key in `.env`.
2. **Initial probe complete:** active/delisted reference, split/dividend, and
   minute-bar access passed five low-rate calls. Evidence:
   `reports/massive_free_capability_report.json`.
3. Test ticker-event and daily entitlements, then expand the minute sample to
   the same ten-symbol fixture.
4. Test reference, ticker-event, delisted, split/dividend, daily, and minute-bar
   entitlements with a ten-symbol integration fixture.
5. Record request limits, earliest timestamps, schemas, missing fields, and raw
   response hashes in a capability report.
6. Fetch a small set of SEC 8-K Item 2.02 events and verify filing timestamps,
   exhibits, CIK-to-security joins, and amendments.
7. Build unadjusted one-minute and derived regular-session 15-minute samples.
8. Reconcile random prices/actions against the provider's website and SEC source
   documents.
9. Estimate the time and storage needed for the wider two-year universe before
   expanding downloads.
10. Run an event study before implementing portfolio execution logic.

The initial AAPL day response contained extended/overnight bars as well as the
regular session. This is expected provider behavior and confirms that the next
dataset builder must label sessions with the exchange calendar rather than
assuming every returned minute is tradable by the blueprint.

## Fixture checkpoint - 2026-07-22

Completed without paid data:

- ten pilot symbols downloaded for 2026-07-20;
- 6,897 unadjusted one-minute observations preserved;
- 3,900 regular-session minutes identified by the XNYS calendar;
- 260 regular-session 15-minute bars derived, exactly 26 per symbol;
- zero duplicate minute keys and zero OHLC/negative-volume audit failures;
- 77 SEC 8-K Item 2.02 metadata events indexed from 2024-07-22 onward;
- all ten symbols represented in the event index;
- XOM predecessor CIK 34088 linked to successor CIK 2115436 after its
  2026-07-01 redomiciliation.

The SEC rows are still metadata-only. Primary filing documents have not yet
been downloaded or hashed, so `canonical_event_ready` remains false. The pilot
symbols are integration fixtures selected today and are not a historical
point-in-time investment universe.

## Free-phase completion rules

The phase passes as infrastructure feasibility only when:

- no money was spent;
- raw responses are reproducible and hashed;
- point-in-time identity and delisted-symbol samples work;
- split adjustments reconcile;
- event clocks and bar clocks align with the exchange calendar;
- the ingestion process resumes safely under the rate limit;
- known feed limitations are carried into every report.

The strongest positive conclusion allowed is
`PROMISING_NEEDS_MORE_DATA`. A negative result may kill the hypothesis without
buying more data; a positive result cannot authorize paper or live trading.
