# Installs the hourly staleness check (2026-10-19 audit F7): tools/ops_health.py -> /opt/tradebot/backup, status -> /var/lib/tradebot-backup/ops_health.json,
# timer :40 UTC, OnFailure Telegram alert. Reads state only; the retired tradebot-shadow-healthcheck stays disabled (it watched the old runtime).
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$files = @((Join-Path $repoRoot 'tools\ops_health.py')) + (@('tradebot-ops-health.service', 'tradebot-ops-health.timer', 'tradebot-unit-alert@.service') | ForEach-Object { Join-Path $repoRoot "deploy\systemd\$_" })
& scp.exe @sshArgs -P 48222 @files "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
sudo -n install -d -o root -g root -m 755 /opt/tradebot/backup
sudo -n install -o root -g root -m 644 /tmp/ops_health.py /opt/tradebot/backup/ops_health.py
sudo -n install -o root -g root -m 644 /tmp/tradebot-ops-health.service /tmp/tradebot-ops-health.timer /tmp/tradebot-unit-alert@.service /etc/systemd/system/
rm -f /tmp/ops_health.py /tmp/tradebot-ops-health.service /tmp/tradebot-ops-health.timer /tmp/tradebot-unit-alert@.service
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now tradebot-ops-health.timer
sudo -n systemctl start tradebot-ops-health.service || true
systemctl show tradebot-ops-health.service -p Result
sudo -n -u tradebot cat /var/lib/tradebot-backup/ops_health.json
systemctl list-timers --no-pager | grep ops-health
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
$pairs = @('tools/ops_health.py=/opt/tradebot/backup/ops_health.py', 'deploy/systemd/tradebot-ops-health.service=/etc/systemd/system/tradebot-ops-health.service', 'deploy/systemd/tradebot-ops-health.timer=/etc/systemd/system/tradebot-ops-health.timer')
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') ops-health @pairs
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
