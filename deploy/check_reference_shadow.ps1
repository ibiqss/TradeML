param(
    [switch]$Tunnel,
    [switch]$Interactive,
    [switch]$Watch,
    [int]$IntervalSeconds = 30
)

$ErrorActionPreference = 'Stop'

# Read-only, single-session connectivity/status helper for the reference shadow host.
# The dashboard remains bound to the remote loopback; -Tunnel exposes it locally on 18765.
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$hostName = '129.159.25.138'
$port = '48222'
$user = 'ubuntu'

if (-not (Test-Path -LiteralPath $key -PathType Leaf)) {
    throw "SSH key missing: $key"
}

$sshArgs = @(
    '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=yes',
    '-o', 'ConnectTimeout=10',
    '-p', $port,
    '-i', $key
)

if ($Tunnel) {
    Write-Host "Opening local dashboard tunnel: http://127.0.0.1:18765/"
    Write-Host 'Keep this window open; press Ctrl+C to close the tunnel.'
    & ssh.exe @sshArgs '-N' '-L' '18765:127.0.0.1:8765' "$user@$hostName"
    exit $LASTEXITCODE
}

if ($Interactive) {
    & ssh.exe @sshArgs "$user@$hostName"
    exit $LASTEXITCODE
}

if ($Watch) {
    if ($IntervalSeconds -lt 5 -or $IntervalSeconds -gt 3600) {
        throw 'IntervalSeconds must be between 5 and 3600.'
    }
    $watchCommand = @'
set -euo pipefail
while true; do
  date -u +"=== SHADOW %FT%TZ ==="
  curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8765/status | python3 -c 'import json,sys; d=json.load(sys.stdin); h=d.get("source_health") or {}; s=h.get("source_health") or {}; c=d.get("collector") or {}; print(json.dumps({"status":d.get("observation_status"),"checkpoint":d.get("checkpoint"),"waiting":d.get("waiting_reason"),"source_completion":d.get("source_completion"),"allow_new_entries":h.get("allow_new_entries"),"blockers":h.get("blockers"),"sockets":{k:{"status":v.get("payload",{}).get("status"),"heartbeat_age_s":v.get("heartbeat_age_seconds")} for k,v in s.items() if k.startswith("socket:")},"oi_live":{k:{"status":v.get("status"),"event_time":v.get("event_time")} for k,v in c.items() if k.startswith("oi_live_poll:")},"rest":c.get("rest"),"collector":c.get("collector"),"last_evaluation":d.get("last_evaluation"),"disk_free_gib":d.get("disk_free_gib"),"memory_mib":d.get("memory_mib"),"live_execution_enabled":d.get("live_execution_enabled")},ensure_ascii=False))'
  sleep __INTERVAL__
done
'@
    $watchCommand = $watchCommand.Replace('__INTERVAL__',[string]$IntervalSeconds)
    Write-Host "Watching remote shadow in one SSH session; Ctrl+C stops the watch."
    & ssh.exe @sshArgs "$user@$hostName" $watchCommand
    exit $LASTEXITCODE
}

$remoteCheck = @'
set -euo pipefail
echo "HOST=$(hostname)"
echo "UTC=$(date -u +%FT%TZ)"
echo "SERVICES"
sudo -n systemctl --type=service --state=running --no-pager --plain \
  | grep -Ei 'tradebot|shadow|reference' || true
echo "REFERENCE_UNITS"
for unit in tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service; do
  sudo -n systemctl --no-pager --full --plain status "$unit" | sed -n '1,16p' || true
done
echo "STATUS"
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8765/status \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); c=d.get("collector") or {}; print(json.dumps({"observation_status":d.get("observation_status"),"updated_at":d.get("updated_at"),"checkpoint":d.get("checkpoint"),"waiting_reason":d.get("waiting_reason"),"source_completion":d.get("source_completion"),"last_source_failure":d.get("last_source_failure"),"last_recovery":d.get("last_recovery"),"last_evaluation":d.get("last_evaluation"),"live_execution_enabled":d.get("live_execution_enabled"),"risk_sized_enabled":d.get("risk_sized_enabled"),"source_health":d.get("source_health"),"collector":{k:v for k,v in c.items() if k.startswith("oi_live_poll") or k in ("rest","collector","socket:market","socket:public")},"ledger_status":d.get("ledger_status"),"disk_free_gib":d.get("disk_free_gib")},ensure_ascii=False,indent=2))'
echo "DIAGNOSTIC_LOGS"
for f in /var/lib/tradebot/reference-shadow/reference_worker_diagnostics.jsonl /var/lib/tradebot/reference-shadow/reference_collector_diagnostics.jsonl; do
  if sudo -n test -f "$f"; then
    echo "--- $f (tail 80)"
    sudo -n tail -n 80 "$f"
  else
    echo "--- $f MISSING"
  fi
done
echo "RESTART_COUNTS"
for unit in tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service; do
  printf '%s ' "$unit"
  sudo -n systemctl show "$unit" -p ActiveState -p SubState -p NRestarts --value | paste -sd ' ' -
done
'@

& ssh.exe @sshArgs "$user@$hostName" $remoteCheck
exit $LASTEXITCODE
