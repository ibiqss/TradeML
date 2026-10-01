# Three-reference launch work — 2026-09-08

## Current operational handoff — 2026-09-10 OI repair installed, start pending

`reference-shadow-20260910v1` is installed in a separate release on
129.159.25.138:48222. The prior v5 release and a state backup remain intact;
252 runtime events and zero open/pending lifecycles were preserved. The release
passed 272 safety tests and an isolated six-model import probe. Its OI polling
repair has not been started yet: the platform rejected the SSH start command
for an account usage limit, so the four services are intentionally stopped.
No new server, key, paid resource, or live order was used. Start is the only
remaining deployment action; after it, readiness and new live-hour evidence
must be checked again.

Evidence: `analysis/reports/reference_oi_fix_20260910_v1/remote_installation.json`.

The older v5 note below is historical and superseded by this handoff.

## Historical operational handoff — 2026-09-09 v5

`reference-shadow-20260909v5` was installed and started on the existing
129.159.25.138:48222 server at 17:25:30 UTC. All four exact-reference services
were active/enabled at the persisted 17:26:22 UTC check. The dashboard reported
`ledger_status=AVAILABLE`; restart flow gaps for BTC/ETH/SOL were repaired,
SQLite quick-check was OK, and duplicate event count was zero. Telegram test
114 and startup 115 were delivered. The runtime checkpoint remained 17:00 UTC.

The final permission and dashboard WAL fixes are included in v5. Comparison
of 96 local Python/service files against v5 found no drift. The subsequent
fresh SSH hash audit was rejected by the approval service for usage limits;
this is not evidence of a server failure or an uninstalled fix.

Evidence and current connection records:
- `analysis/reports/reference_shadow_launch_20260909_v5/remote_check_172622.json`
- `analysis/reports/reference_shadow_launch_20260909_v5/local_v5_code_comparison.json`
- `deploy/oracle_shadow_target.json`
- `deploy/oracle_shadow_installation.json`

Acceptance remains pending: the recorded 216 decisions are retrospective
recovery, not new live decisions. Inference latency had no new-hour sample.
Six hours is only the initial operational check, not a stop time or strategy
performance acceptance. Shadow remains ongoing; live and risk sizing are off.

Everything below is historical context, superseded by this handoff and its
dated evidence. Old releases and research reports are preserved.

## Superseding engineering finding — 2026-09-09

`reference-shadow-20260909v2` must NOT be deployed. An isolated execution of
that unchanged archive reproduced missing component admission, null checkpoint
exit/pause, and first-fill failure. Constructor/model loading was insufficient
acceptance. Repairs are in the working tree; a newly registered validation and
successor release are required. No remote start occurred in this debug pass.
See [runtime debug evidence](../../analysis/reports/runtime_debug_20260909/README.md).

The notes below remain historical evidence, not current end-to-end acceptance.

User approved launching raw fixed-100-USDT-per-position observation, independent
of risk optimization, plus one Telegram delivery test and operational notices.
This note is not acceptance or a research report.

Current remote staging remains v4; no strategy or collector service was started
by the work documented here. New code stays local until a single final release.

## Verified public connectivity

On the existing pinned host 129.159.25.138:48222, Binance public time, klines,
openInterestHist, fundingRate and depth returned valid data without credentials.
WebSocket `/market/ws/btcusdt@aggTrade` returned a real `aggTrade` event containing
aggregate ID `a`; legacy `/ws/btcusdt@aggTrade` and `/ws/btcusdt@kline_1h` timed out.
The frozen large-flow model cannot substitute raw `trade` for `aggTrade` because
aggregation changes the 10k/50k per-event thresholds. Exact-reference routing is
being corrected separately from legacy modes.

## Implemented locally

- Persistent bounded 512-bar feature state carries EMA24/96 and canonical regime
  debounce. Prefix, append, JSON restart and gap tests added.
- Raw reference positions retain 100 USDT sizing regardless of previous PnL;
  they are not a compounded or margin-constrained $100 wallet.
- Existing source, broker, ownership and bundle acceptance checks remain intact.
- Common public collector implemented with separate market/public WebSockets,
  bounded coalesced quotes, first receipt timestamps, persistent aggregate IDs,
  partial-first-hour rejection and ordered REST gap repair. A 30-second LOCAL
  public probe crossed an hourly boundary and received BTC/ETH/SOL aggregate
  events; this is not a server readiness or six-hour acceptance result.
- The existing paper broker now has an opt-in observed-quote mode. Actual
  quote time is distinct from scheduled entry/bar time, missed-entry deadlines
  are explicit, candle-based fills are disabled in that mode, and its dashboard
  projection does not invent a compounded wallet. Mode changes with existing
  lifecycle state are rejected. Entry/exit/restart and deferred cost
  reconciliation tests have been run locally.
- Actual entry/exit notionals determine fees. The existing exchange snapshot
  schema/hash is verified; 24-hour expiry uses visible 5 bps/side fallback.
  Missing funding coverage leaves net PnL null. Late cost reconciliation does
  not rewrite fills and uses its actual availability time for the LONG pause.
- A separate 60-second decision-readiness clock permits genuinely late receipt
  without admitting post-close OI events. Strict historical callers retain
  the old boundary; current integration tests do not substitute for historical
  feature-contract validation.
- Full-price-history EMA/regime seeds can initialize the bounded warm window;
  price overlap and source lineage are checked. Synthetic prefix equivalence
  passed; authoritative real-data bootstrap parity remains outstanding.

## Data refreshed separately from research archives

- `data/reference_launch_tail/microstructure`: BTC/ETH/SOL, 2026-08-21 through
  2026-09-07 inclusive, 432 aggregate-flow bars each, zero download errors.
- `data/reference_launch_tail/rest_20260908`: immutable public REST warmup
  manifest, 473 hourly candles, 5,676 5m candles, 5,676 OI observations and 60
  funding settlements per symbol. Retrospective receipt is explicitly NOT
  real-time decision-availability evidence.
- Same-day BTC/ETH/SOL flow through 2026-09-08 17:00 UTC is present with
  predecessor/contiguous-ID/end-boundary proof in
  `data/reference_launch_tail/intraday_flow_20260908_17`.
- `rest_20260908_1946` provides a separate refreshed snapshot, including the
  OI boundary omitted by the old exclusive-end request. The archive's missing
  2026-08-12 12:00 observation is covered by this REST snapshot.
- Recent archive OI labels were empirically proven to equal REST at label+5m:
  2,593/2,593 exact comparisons for each symbol in the first overlap probe.
  `normalize_recent_archive_oi` requires exact overlap proof on every build;
  it does not modify archives or normalize older historical conventions.
- Retrospective feature seed: `feature_seed_20260908_17.json`, SHA-256
  `8ac66d0e4fb6c57a8aad1c39bfac4acb34fd09fd693bb4171d2dc75584bedb29`.
  512 bars per symbol, full registered price-origin EMA/regime lineage.
  Actual last-hour append plus JSON restart matched batch in an engineering
  regression (1 passed); this is NOT governed strategy acceptance.

## Latest engineering work (2026-09-09 local)

- Exact three adapters share their six-model cache across symbols; one closed
  peer batch reaches the existing broker with its atomic feature checkpoint.
- Every observed setup decision, including setup_false, receives a persistent
  event and feature fingerprint. Event-ID payload conflicts now fail closed;
  retrying an old lifecycle event cannot rewind newer state.
- Duplicate final candles retain first receipt/envelope timestamps while true
  OHLC/content revisions still require reconciliation.
- Durable Telegram outbox added with retry-after handling, 30-minute repeated
  error suppression and explicit UNKNOWN delivery after ambiguous send/crash.
  No actual Telegram message has been sent by this work.
- Entry-health and bounded market-SQLite retention helpers added. Retention
  refuses deletion without a recovery floor; no ledger/release/file deletion.
- Targeted state/broker regressions: 25 passed. Notification/retention/health:
  6 passed. Earlier broad run: 138 passed, 1 adapter-wrapper fixture failure;
  wrapper corrected and its four routing tests subsequently passed. A fresh
  combined run is required before release.
- Read-only SSH check confirms foundation-20260908f remains current, legacy
  shadow/collector services and timers disabled. New worker not started.

## Remaining before activation

Finish same-day data backfill and reconcile the frozen OI/funding time-bucket
definitions with live source joins; authoritative historical bootstrap parity;
wire the collector/feature-state/adapter/broker worker, including delayed-bar
recovery labels, atomic feature checkpoints, context-derived funding coverage
and runtime cost reconciliation; registered validation and three governed
bundles; final operational services, retention, dashboard/Telegram and six-hour
acceptance. Do not treat isolated helpers, synthetic tests or staging checks as
these missing proofs. Existing 5m stop research remains deferred; live stays blocked.

## 2026-09-09 registered launch audit and remaining external block

- `analysis/reports/three_reference_launch_audit_20260909_v1` retained a real
  LONG ledger failure: one historical `SIDEWAYS_SHOCK` trade was absent from
  the inherited plan's descriptive regime roster. It was not deleted or
  relabelled. The v2 registration corrects this metadata, leaving the recipe,
  model files, historical trades and signal selection unchanged.
- `analysis/reports/three_reference_launch_audit_20260909_v2`: all three have
  PASS for causality checks, source coverage and automatically reconciled
  ledger arithmetic. Source drift is empty. The 730-day historical prepared
  setup stream was executed in Backtrader's own order/lifecycle loop.
- This is NOT scientific/economic acceptance. Historical receipt is unproven;
  production models only have seven actual post-availability warmup inference
  rows per coin in this audit. Refit-WF, independent signal implementation,
  risk economics and portfolio bootstrap remain NOT_VALIDATED. Repaired flow
  tail is not falsely represented as old signal reproduction.
- Broad regression run: 165 passed. Subsequent additions have targeted tests:
  losslessly compressed decision-input evidence; startup preload of all six
  models; independent persistent Telegram heartbeat watchdog; Linux resource
  telemetry; hash-checked model metadata relocation to sibling artifacts.
- `deploy/reference_release.py` builds through the existing governed bundle
  boundary and re-runs the full safety suite. `deploy/reference_install.py`
  uses a separate versioned venv, preserved old releases, explicit activation,
  private journald namespace and the four exact-reference services. These
  installer paths have NOT yet been verified on the server.
- Last remote public probe: all four BTC WebSocket feeds (aggTrade, hourly
  candle, bid/ask, mark price) responded successfully from the existing host.
  Last server service check: reference collector/worker/notifier inactive.
- A subsequent read-only SSH preflight was rejected by the approval service
  because of its usage limit. No alternate transport or weakened host-key
  checks were used. No new release was uploaded, no Telegram message sent,
  and shadow has NOT started. Remote installation/start and six-hour acceptance
  remain blocked pending restored tool approval access.

## Local release completion

- Final registered audit: `three_reference_launch_audit_20260909_v3`, no source
  drift; all three technical evidence gates passed, scientific/economic caveats
  retained.
- Final local release: `deploy/releases/reference-shadow-20260909v2/release.tar.gz`.
  189 regression tests passed. Fresh-directory archive extraction and actual
  worker construction loaded all six models successfully. No services/messages
  were started by this constructor-only probe.
- Full hashes, failures retained, exact remaining server steps and real status:
  `deploy/releases/reference-shadow-20260909v2/DELIVERY.md`.
- Remote installation/start remains blocked by approval-service usage limit;
  do not change keys, endpoints, or host verification to work around this.
