# Installs/updates the unlock short paper recorder (UNLOCK_P1_PRE V0 + V1 at zero weight) on the shadow host.
# Public DefiLlama + Binance data only: no API keys, no orders. Code -> /opt/tradebot/unlock-paper (root-owned);
# state -> /var/lib/tradebot/crowd_paper/unlock_paper (inside the crowd_paper tree, so the daily state backup covers it).
# Plan: analysis/reports/unlocks_wave2_20261125/PLAN_unlock_forward.md. Run only with the user's approval, after the production suite.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$files = @((Join-Path $repoRoot 'tools\unlock_paper.py'), (Join-Path $repoRoot 'deploy\systemd\tradebot-unlock-paper.service'), (Join-Path $repoRoot 'deploy\systemd\tradebot-unlock-paper.timer'), (Join-Path $repoRoot 'tools\unlock_paper_universe.json'))
& scp.exe @sshArgs -P 48222 @files "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
sudo -n install -d -o root -g root -m 755 /opt/tradebot/unlock-paper
sudo -n install -o root -g root -m 644 /tmp/unlock_paper.py /tmp/unlock_paper_universe.json /opt/tradebot/unlock-paper/
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_paper/unlock_paper
sudo -n install -o root -g root -m 644 /tmp/tradebot-unlock-paper.service /tmp/tradebot-unlock-paper.timer /etc/systemd/system/
rm -f /tmp/unlock_paper.py /tmp/unlock_paper_universe.json /tmp/tradebot-unlock-paper.service /tmp/tradebot-unlock-paper.timer
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now tradebot-unlock-paper.timer
sudo -n systemctl start tradebot-unlock-paper.service || true
sudo -n -u tradebot cat /var/lib/tradebot/crowd_paper/unlock_paper/run_status.json || true
systemctl list-timers --no-pager | grep unlock
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
$pairs = @('tools/unlock_paper.py=/opt/tradebot/unlock-paper/unlock_paper.py', 'deploy/systemd/tradebot-unlock-paper.service=/etc/systemd/system/tradebot-unlock-paper.service', 'deploy/systemd/tradebot-unlock-paper.timer=/etc/systemd/system/tradebot-unlock-paper.timer', 'tools/unlock_paper_universe.json=/opt/tradebot/unlock-paper/unlock_paper_universe.json')
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') unlock-paper @pairs
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
