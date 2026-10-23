# Installs the daily runtime-evidence snapshot on the shadow host (2026-10-23 audit U8): tools/state_backup.py -> /opt/tradebot/backup,
# archives -> /var/lib/tradebot-backup (14 kept), timer 02:30 UTC, OnFailure Telegram alert. Sources: crowd_paper, crowd_live, xex_crowd,
# liquidation stream archive. No secrets (/etc/tradebot is never read). Runs one snapshot right away and prints its manifest.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$files = @((Join-Path $repoRoot 'tools\state_backup.py')) + (@('tradebot-state-backup.service', 'tradebot-state-backup.timer', 'tradebot-unit-alert@.service') | ForEach-Object { Join-Path $repoRoot "deploy\systemd\$_" })
& scp.exe @sshArgs -P 48222 @files "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
sudo -n install -d -o root -g root -m 755 /opt/tradebot/backup
sudo -n install -o root -g root -m 644 /tmp/state_backup.py /opt/tradebot/backup/state_backup.py
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot-backup
sudo -n install -o root -g root -m 644 /tmp/tradebot-state-backup.service /tmp/tradebot-state-backup.timer /tmp/tradebot-unit-alert@.service /etc/systemd/system/
rm -f /tmp/state_backup.py /tmp/tradebot-state-backup.service /tmp/tradebot-state-backup.timer /tmp/tradebot-unit-alert@.service
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now tradebot-state-backup.timer
sudo -n systemctl start tradebot-state-backup.service
sudo -n sh -c 'ls -la /var/lib/tradebot-backup; cat /var/lib/tradebot-backup/*.json | tail -12'
systemctl list-timers --no-pager | grep state-backup
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') state-backup 'tools/state_backup.py=/opt/tradebot/backup/state_backup.py', 'deploy/systemd/tradebot-state-backup.service=/etc/systemd/system/tradebot-state-backup.service', 'deploy/systemd/tradebot-state-backup.timer=/etc/systemd/system/tradebot-state-backup.timer'
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
