# Installs/updates the CROWD live executor on the shadow host. Never writes API keys: /etc/tradebot/crowd_live.env is created once with
# CROWD_LIVE_MODE=dry (no orders) and is edited by the operator only (testnet/live keys, mode). live_allowed.json mirrors
# config/pipeline_freeze.json allow_live_orders, or config/crowd_live_authorization.json (CROWD only, 2026-11-15); live mode refuses to start unless it is true.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$freeze = Get-Content (Join-Path $repoRoot 'config\pipeline_freeze.json') -Raw | ConvertFrom-Json
# 2026-11-15: CROWD-only live authorization; pipeline_freeze.json stays frozen for the retired live_trading runtime.
$authPath = Join-Path $repoRoot 'config\crowd_live_authorization.json'
$auth = if (Test-Path $authPath) { Get-Content $authPath -Raw | ConvertFrom-Json } else { $null }
$allowLive = [bool]$freeze.allow_live_orders -or ($auth -and $auth.allow_live_orders -eq $true)
$source = if ($auth -and $auth.allow_live_orders -eq $true) { 'config/crowd_live_authorization.json' } else { 'config/pipeline_freeze.json' }
$allowed = Join-Path $env:TEMP 'live_allowed.json'
@{ allow_live_orders = $allowLive; source = $source; freeze_status = $freeze.status; approved_at = $(if ($auth) { $auth.approved_at } else { $null }) } | ConvertTo-Json | Set-Content $allowed -NoNewline
$files = @((Join-Path $repoRoot 'tools\crowd_live.py'), (Join-Path $repoRoot 'tools\live_vs_paper.py'), (Join-Path $repoRoot 'deploy\systemd\tradebot-unit-alert@.service'), $allowed, (Join-Path $repoRoot 'deploy\systemd\tradebot-crowd-live.service'), (Join-Path $repoRoot 'deploy\systemd\tradebot-crowd-live.timer'))
& scp.exe @sshArgs -P 48222 @files "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
sudo -n install -d -o root -g root -m 755 /opt/tradebot/crowd-live
sudo -n install -o root -g root -m 644 /tmp/crowd_live.py /tmp/live_vs_paper.py /tmp/live_allowed.json /opt/tradebot/crowd-live/
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_live
if ! sudo -n test -e /etc/tradebot/crowd_live.env; then
  printf 'CROWD_LIVE_MODE=dry\nCROWD_LIVE_LEG=A\nCROWD_LIVE_SCALE=1.0\nCROWD_LIVE_KILL_DD=0.35\nCROWD_LIVE_EQUITY_CAP=0\nCROWD_LIVE_DRY_EQUITY=100\n# testnet/live: BINANCE_API_KEY=... BINANCE_API_SECRET=... (operator only)\n' | sudo -n tee /etc/tradebot/crowd_live.env >/dev/null
  sudo -n chown root:tradebot /etc/tradebot/crowd_live.env
  sudo -n chmod 640 /etc/tradebot/crowd_live.env
fi
sudo -n install -o root -g root -m 644 /tmp/tradebot-crowd-live.service /tmp/tradebot-crowd-live.timer /tmp/tradebot-unit-alert@.service /etc/systemd/system/
rm -f /tmp/crowd_live.py /tmp/live_vs_paper.py /tmp/tradebot-unit-alert@.service /tmp/live_allowed.json /tmp/tradebot-crowd-live.service /tmp/tradebot-crowd-live.timer
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now tradebot-crowd-live.timer
sudo -n systemctl start tradebot-crowd-live.service || true
systemctl show tradebot-crowd-live.service -p Result
sudo -n grep -v -i -E 'KEY|SECRET' /etc/tradebot/crowd_live.env
sudo -n -u tradebot tail -c 700 /var/lib/tradebot/crowd_live/status.json
systemctl list-timers --no-pager | grep crowd
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
$pairs = @('tools/crowd_live.py=/opt/tradebot/crowd-live/crowd_live.py', 'tools/live_vs_paper.py=/opt/tradebot/crowd-live/live_vs_paper.py',
           'deploy/systemd/tradebot-crowd-live.service=/etc/systemd/system/tradebot-crowd-live.service',
           'deploy/systemd/tradebot-crowd-live.timer=/etc/systemd/system/tradebot-crowd-live.timer',
           'deploy/systemd/tradebot-unit-alert@.service=/etc/systemd/system/tradebot-unit-alert@.service')
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') crowd-live @pairs
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
