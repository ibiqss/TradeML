# Oracle shadow operations (LEGACY — DO NOT USE for exact-three reference shadow)

> This document describes the retired four-sleeve runtime. The supported
> deployment entrypoint is `deploy/reference_install.py` with the
> `tradebot-reference-*.service` units. Do not start the services below on a
> host running the exact-three reference shadow.

## Atomic server release

The supported release path is `release_shadow.py`; `deploy/deploy.py` is only
the explicitly gated legacy tmux compatibility path.  On the Oracle host:

```bash
sudo /opt/tradebot/venv/bin/python deploy/systemd/release_shadow.py \
  --source /opt/tradebot/incoming/TradeBOTU \
  --release-id "$(date -u +%Y%m%dT%H%M%SZ)"
```

The helper stages a complete release, runs the shadow registry/bundle
preflight before switching `current`, installs the systemd units, restarts the
two workers, runs the health check, and restores the previous `current`
symlink if any step fails.  It never enables live orders.  Use `--dry-run` to
exercise packaging and validation without touching systemd.

After the release, run the server-only acceptance gate:

```bash
sudo /opt/tradebot/venv/bin/python deploy/server_acceptance_check.py \
  --root /opt/tradebot/reference-current \
  --state-dir /var/lib/tradebot/reference-shadow
```

The exact-three runtime has one collector, one worker, one dashboard and one
notifier.  The old worker/timer commands below are retired and must not be
enabled on this host:

```bash
sudo systemctl status tradebot-reference-collector.service
sudo systemctl status tradebot-reference-worker.service
sudo systemctl status tradebot-reference-dashboard.service
sudo systemctl status tradebot-reference-notifier.service
```

Run these commands only when `config/pipeline_freeze.json` explicitly allows
shadow observation (`UNFROZEN_FOR_SHADOW_OBSERVATION` or
`SHADOW_OBSERVATION_ALLOWED`). A frozen or missing boundary must stop startup;
the release preflight must pass first.

Follow the process and structured logs:

```bash
systemctl status tradebot-shadow@1h tradebot-shadow@5m
systemctl status tradebot-liquidation-collector
journalctl -u tradebot-shadow@1h -f
journalctl -u tradebot-shadow@5m -f
journalctl -u tradebot-liquidation-collector -f
journalctl -u tradebot-shadow-healthcheck.service --since "1 hour ago"
journalctl -u tradebot-context-oi.service --since "1 hour ago"
```

If the reference acceptance gate blocks, rerun the same read-only check so the
worker heartbeat, API envelope and live-execution flag are visible together:

```bash
sudo /usr/bin/python3 \
  /opt/tradebot/reference-current/deploy/reference_acceptance_check.py \
  --root /opt/tradebot/reference-current \
  --state-dir /var/lib/tradebot/reference-shadow
df -h /opt/tradebot
du -h /var/lib/tradebot/reference-shadow/*/runtime.sqlite3
```

If a runtime database is oversized, stop only the two paper workers, compact
each database (the command makes a timestamped backup), then start the workers
and rerun the healthcheck:

```bash
sudo systemctl stop tradebot-shadow@1h.service tradebot-shadow@5m.service
sudo /opt/tradebot/venv/bin/python /opt/tradebot/current/scripts/compact_runtime_store.py \
  /opt/tradebot/logs/runtime/shadow_paper_1h
sudo /opt/tradebot/venv/bin/python /opt/tradebot/current/scripts/compact_runtime_store.py \
  /opt/tradebot/logs/runtime/shadow_paper_5m
sudo systemctl start tradebot-shadow@1h.service tradebot-shadow@5m.service
```

Do not delete `runtime.sqlite3`, replay snapshots, or the backup created by
the compactor while investigating a failed healthcheck.

The application also keeps rotating files under `/opt/tradebot/logs` and
durable runtime state under `/opt/tradebot/logs/runtime/<timeframe>`:

- `heartbeat.json`: liveness and PID
- `metrics.json`: latest runtime snapshot
- `decision_ledger.jsonl`: append-only compatibility export
- `runtime.sqlite3`: idempotent event/state source
- `shadow_control.json`: shared `/stop`/`/start` state

Telegram is a monitoring/control channel only. The 1H worker polls commands;
the 5M worker sends notifications and follows the shared pause file. The
systemd `ExecStartPre` Telegram preflight rejects an invalid/revoked token
before a worker starts.

The OI timer refreshes Binance's recent public open-interest window. The
strategy keeps the stale/missing-context block active; a failed refresh is
visible in the journal and cannot silently turn into a trade signal.

## One-time host hardening checklist

Do this on the Oracle host before installing the units:

- OCI security list: expose TCP 22 only from the administrator IP; expose no
  dashboard or application port publicly.
- On the host firewall, allow the configured SSH port and deny unsolicited
  inbound traffic; the dashboard remains localhost/read-only.
- Run the workers as the dedicated `tradebot` user with no sudo access; keep
  `/etc/tradebot/shadow.env` mode `600` and owned by that user.
- Keep `NoNewPrivileges`, `ProtectHome`, `ProtectSystem=strict`, `PrivateTmp`
  and the explicit `ReadWritePaths` in the units.
- Enable automatic security updates and time synchronisation.  Binance
  timestamp/clock checks are part of the runtime preflight.
