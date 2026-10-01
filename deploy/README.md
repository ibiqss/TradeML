# Deployment and operations

## Oracle target record (2026-09-08)

Read `deploy/oracle_shadow_target.json` before any remote action. It records
the current instance, verified SSH endpoint and the stable key path outside
this repository. Never reuse the retired `130.61.60.176` target. Budget is zero;
no paid upgrades or resource deletion are authorized by this setup. Private key
contents must never enter the repository, reports, chat or release archive.

The current target uses key-only SSH on the non-default port recorded in
`ssh_port`:

```powershell
ssh -p 48222 -i "C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907" ubuntu@129.159.25.138
```

Scripts in this directory are the only supported process entry points:

- `shadow_preflight_check.py` and `start_shadow_bundle.ps1` — bundle-based
  shadow startup (requires the explicit unfrozen shadow-observation state)
- `live_preflight_check.py` — current paper/live approval safety check
- `preflight_check.py` — current four-sleeve contract, freeze and runtime
  safety check
- `deploy.py` — retained **legacy tmux compatibility deploy**. It is blocked by
  default; `--legacy-tmux` is required for an explicitly approved rollback of
  an old host. It must not be used to start the current shadow runtime.
- `reconcile_runtime.py` — explicit runtime reconciliation
- `scripts/recover_runtime_owner.py` — recover a stale SQLite owner lease
  after verifying the worker PID is no longer running
- `stop_*`/watchdog scripts — operational controls

The dashboard is intentionally read-only and must not become another process
launcher.

Current shadow runtime contract:

1. The supported workers are `tradebot-shadow@1h.service` and
   `tradebot-shadow@5m.service` from `deploy/systemd/`.
2. A release is accepted only after `deploy/shadow_preflight_check.py` and
   immutable registry/bundle verification pass.
3. `live_trading/live_botv2.py --shadow-paper` is the only current runtime
   entrypoint; it forces `strategy.mode=no_trade`, paper environment and live
   execution disabled.
4. Health is observed by `tradebot-shadow-healthcheck.timer`; it never starts,
   stops or promotes a process.
5. `tradebot-liquidation-collector.service` independently archives observed
   Binance force-order events; liquidation data is observational context only,
   never an automatic strategy gate.

The retired tmux compatibility deployment has this separate contract:

1. upload to `~/tradebot_releases/<run_id>`;
2. attach host-persistent `~/logs` and required `~/data/*` directories;
3. verify imports/config/strategy there;
4. for live runs, source the host-managed `~/.env` and repeat the live
   preflight with the remote credentials;
5. stop the existing tmux process only after verification;
6. start the staged release and roll back to the previous tree **and its
   original paper/testnet/mainnet mode** on failed
   health checks.

The generic code archive is intentionally minimal: live Python modules,
configuration, and the three direct `analysis`/`data` runtime dependencies.
Research history and raw datasets are never swept into the archive. Immutable
bundle evidence is copied separately only after its hashes validate.

The remote `~/.env` is never copied from the developer workstation or placed
inside a release. It must already exist on the host with the Binance,
Telegram, and approval variables required by `live_preflight_check.py`.

`deploy.py` requires an explicit Oracle target and key for every deployment;
it has no baked-in host or key fallback. Set both values explicitly, for
example:

```powershell
$env:TRADEBOTU_SSH_TARGET = "ubuntu@<server-ip>"
$env:TRADEBOTU_SSH_KEY = "C:\path\to\oracle-key.pem"
```

This prevents a release from accidentally targeting the retired Oracle host.

The current strategy source is
`analysis/reports/shadow_paper_candidate_registry.json` plus its declared
immutable bundle evidence. The retired `strategies/active/active.json` pointer
is not a deployment prerequisite.

The deploy script must not use `rm -rf` on the current release or kill a
process before staging verification. If the current host is systemd-based,
do not pass `--legacy-tmux`; use the systemd unit/release procedure instead.
