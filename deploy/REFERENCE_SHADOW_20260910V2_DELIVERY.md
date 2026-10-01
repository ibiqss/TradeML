# Reference shadow v2 delivery

This release contains the three unchanged reference mechanisms plus the
runtime health fix. It is paper observation only; live execution remains
disabled.

For a single SSH connection, run
`deploy/push_and_start_reference_shadow_v2.ps1` from PowerShell. It streams the
archive through that one connection and performs verify, stop, install, start
and the read-only health check remotely. The manual commands below are only a
fallback.

- Archive: `deploy/releases/reference-shadow-20260910v2/release.tar.gz`
- Archive SHA-256: `395aeebedd1fcf583429097811711dbb4e0b7032b424e83c719f0aa62b7ac0a5`
- Release manifest SHA-256: `ea340d9d4fbc98a757b6e3b34886ef4c4cae46f4a03a6ff8055666c54e3eaba9`
- Release id: `reference-shadow-20260910v2`
- Safety suite: 277 passed

The candidate version remains `three_reference_runtime_prepare_v1`; only the
governed audit/release evidence and runtime code hash changed.

## Upload from Windows PowerShell

```powershell
$archive = "C:\Users\ibiş\Desktop\TradeBOTU\deploy\releases\reference-shadow-20260910v2\release.tar.gz"
$expected = "395aeebedd1fcf583429097811711dbb4e0b7032b424e83c719f0aa62b7ac0a5"
if ((Get-FileHash $archive -Algorithm SHA256).Hash.ToLower() -ne $expected) { throw "archive hash mismatch" }
scp -P 48222 -i "C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907" $archive ubuntu@129.159.25.138:/tmp/reference-shadow-20260910v2.release.tar.gz
```

## Extract, verify, install and start on Ubuntu

Run this in the existing Ubuntu SSH session. The old release and venv are
preserved; the installer refuses an existing release directory or any active
legacy service.

```bash
set -euo pipefail
release_id=reference-shadow-20260910v2
archive=/tmp/${release_id}.release.tar.gz
root=/opt/tradebot/releases/${release_id}
manifest_sha=ea340d9d4fbc98a757b6e3b34886ef4c4cae46f4a03a6ff8055666c54e3eaba9
archive_sha=395aeebedd1fcf583429097811711dbb4e0b7032b424e83c719f0aa62b7ac0a5
test "$(sha256sum "$archive" | awk '{print $1}')" = "$archive_sha"
test ! -e "$root"
sudo install -d -o root -g root "$root"
sudo tar -xzf "$archive" -C "$root"
sudo -n /usr/bin/python3 -B "$root/deploy/reference_install.py" verify --root "$root" --manifest-sha256 "$manifest_sha"
for unit in tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service; do sudo systemctl stop "$unit"; done
sudo -n /usr/bin/python3 -B "$root/deploy/reference_install.py" install --root "$root" --manifest-sha256 "$manifest_sha"
sudo -n /usr/bin/python3 -B "$root/deploy/reference_install.py" start --root "$root" --manifest-sha256 "$manifest_sha"
```

The start command must report `START_REQUESTED_ACCEPTANCE_PENDING`, with
`live_execution_enabled: false`.

## Immediate read-only check

```bash
curl -fsS http://127.0.0.1:8765/status | /usr/bin/python3 -c '
import json,sys
s=json.load(sys.stdin)
print(json.dumps({
  "observation_status":s.get("observation_status"),
  "updated_at":s.get("updated_at"),
  "checkpoint":s.get("checkpoint"),
  "waiting_reason":s.get("waiting_reason"),
  "last_evaluation":s.get("last_evaluation"),
  "allow_new_entries":(s.get("source_health") or {}).get("allow_new_entries"),
  "blockers":(s.get("source_health") or {}).get("blockers"),
  "lifecycles":s.get("lifecycles"),
  "live_execution_enabled":s.get("live_execution_enabled")
},indent=2,ensure_ascii=False))
'
```

`WAITING_NEXT_CLOSE` is normal between hourly boundaries. `RECOVERED_ONLY`
means the preceding evaluation was retrospective recovery and is not a live
observation. At an evaluation boundary, BTC/ETH/SOL must all have the exact
OI boundary; otherwise the worker must expose a symbol-specific blocker.
