# Installs the CROWD dry-run fleet on the shadow host: code -> /opt/tradebot/crowd-dry (separate copy, the crowd-live install is not touched), state -> /var/lib/tradebot/crowd_live/fleet
# (covered by the daily backup). Dry mode only: the service reads no crowd_live.env and passes no exchange key to the accounts.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$files = @((Join-Path $repoRoot 'tools\crowd_live.py'), (Join-Path $repoRoot 'tools\crowd_dry_fleet.py'), (Join-Path $repoRoot 'deploy\systemd\tradebot-crowd-dry-fleet.service'), (Join-Path $repoRoot 'deploy\systemd\tradebot-crowd-dry-fleet.timer'))
& scp.exe @sshArgs -P 48222 @files "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
sudo -n install -d -o root -g root -m 755 /opt/tradebot/crowd-dry
sudo -n install -o root -g root -m 644 /tmp/crowd_live.py /tmp/crowd_dry_fleet.py /opt/tradebot/crowd-dry/
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_live/fleet
sudo -n install -o root -g root -m 644 /tmp/tradebot-crowd-dry-fleet.service /tmp/tradebot-crowd-dry-fleet.timer /etc/systemd/system/
rm -f /tmp/crowd_live.py /tmp/crowd_dry_fleet.py /tmp/tradebot-crowd-dry-fleet.service /tmp/tradebot-crowd-dry-fleet.timer
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now tradebot-crowd-dry-fleet.timer
systemctl list-timers --no-pager | grep crowd
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
$pairs = @('tools/crowd_live.py=/opt/tradebot/crowd-dry/crowd_live.py', 'tools/crowd_dry_fleet.py=/opt/tradebot/crowd-dry/crowd_dry_fleet.py', 'deploy/systemd/tradebot-crowd-dry-fleet.service=/etc/systemd/system/tradebot-crowd-dry-fleet.service', 'deploy/systemd/tradebot-crowd-dry-fleet.timer=/etc/systemd/system/tradebot-crowd-dry-fleet.timer')
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') crowd-dry-fleet @pairs
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
