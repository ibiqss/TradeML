# Installs the generic failure alert (tradebot-unit-alert@.service) and the OnFailure-wired units for crowd-live and the cross-exchange recorder
# on the shadow host (2026-10-19 audit F3). Changes only systemd unit files; code, state, env files and timers stay as they are.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$units = @('tradebot-unit-alert@.service', 'tradebot-crowd-live.service', 'tradebot-xex-crowd-recorder.service') | ForEach-Object { Join-Path $repoRoot "deploy\systemd\$_" }
& scp.exe @sshArgs -P 48222 @units "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
sudo -n install -o root -g root -m 644 /tmp/tradebot-unit-alert@.service /tmp/tradebot-crowd-live.service /tmp/tradebot-xex-crowd-recorder.service /etc/systemd/system/
rm -f /tmp/tradebot-unit-alert@.service /tmp/tradebot-crowd-live.service /tmp/tradebot-xex-crowd-recorder.service
sudo -n systemctl daemon-reload
systemctl show -p OnFailure tradebot-crowd-paper.service tradebot-crowd-live.service tradebot-xex-crowd-recorder.service tradebot-liquidation-collector.service
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') unit-alerts 'deploy/systemd/tradebot-unit-alert@.service=/etc/systemd/system/tradebot-unit-alert@.service', 'deploy/systemd/tradebot-crowd-live.service=/etc/systemd/system/tradebot-crowd-live.service', 'deploy/systemd/tradebot-xex-crowd-recorder.service=/etc/systemd/system/tradebot-xex-crowd-recorder.service'
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
