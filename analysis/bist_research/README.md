# BIST News Research Lab

This namespace isolates BIST/KAP research from the Binance live system and the
US equity experiments.

## Frozen V1 scope

- point-in-time BIST 50 universe (membership data is not implemented yet)
- KAP disclosures as the primary event source
- 15-minute decision bars and daily market context
- same-day through D+15 reaction paths
- continuation and fade are both measured; neither is assumed in advance
- research-only outputs with `promotion_allowed: false`
- no LLM, live execution, leverage, short selling or portfolio promotion

The first code slice implements the event contract and XIST session mapping.
Market-data and KAP-download adapters deliberately remain separate.  The
official KAP data-distribution REST service requires a distribution agreement,
so this project does not pretend that it is a free public API.

The public-page adapter is limited to a small recent-data pilot. It uses one
worker, waits at least 10 seconds between requests, has a hard request budget,
and permanently caches every response. It must not be presented as a complete
historical feed. Example:

```bash
python -m analysis.bist_research.kap_public_backfill --symbols ASELS --limit-per-symbol 3
```

For the first 3-15 session path study, the lab can cache daily bars from
Yahoo's public chart response. This is explicitly an unofficial pilot source,
not the final source of record:

```bash
python -m analysis.bist_research.daily_market_backfill --symbols ASELS XU100 --start 2026-05-01 --end 2026-08-04
```

The daily proxy path study uses the next session open for an intraday event,
reports missing sessions explicitly, and applies the current Ziraat commission
estimate plus a small slippage buffer:

```bash
python -m analysis.bist_research.daily_event_path
```

## Timing contract

Borsa Istanbul's current continuous equity session is 10:00-18:00 local time
on full days and 10:00-12:30 on half days.  Opening and closing auctions are not
used as V1 fills.

- A disclosure known before continuous trading is first evaluated at 10:15.
- An intraday disclosure is evaluated only after the first 15-minute bar that
  closes strictly after publication.
- The earliest research fill is the opening of the following 15-minute bar,
  which has the same timestamp as that decision boundary.
- If that boundary is at or beyond the continuous close, the event is deferred
  to the next session and first evaluated at 10:15.

Official references:

- Borsa Istanbul Equity Market Procedure: https://borsaistanbul.com/files/equity-market-procedure.pdf
- KAP data-distribution service summary: https://www.kap.org.tr/tr/api/about/content-file/8a019492945fbe080194b26d8bed4873
