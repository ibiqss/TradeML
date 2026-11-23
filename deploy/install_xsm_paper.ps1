# Installs/updates the XSM paper recorder (XSM_7D_K4 + XSM_ENS at zero weight) on the shadow host.
# Public Binance data only: no API keys, no orders. Code -> /opt/tradebot/xsm-paper (root-owned);
# state -> /var/lib/tradebot/crowd_paper/xsm_paper (inside the crowd_paper tree, so the daily state backup covers it).
# Plan: analysis/reports/xsm_robust_20261123/PLAN_xsm_forward.md. Run only with the user's approval, after the production suite.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$files = @((Join-Path $repoRoot 'tools\xsm_paper.py'), (Join-Path $repoRoot 'deploy\systemd\tradebot-xsm-paper.service'), (Join-Path $repoRoot 'deploy\systemd\tradebot-xsm-paper.timer'), (Join-Path $repoRoot 'deploy\systemd\tradebot-xsm-watch.service'), (Join-Path $repoRoot 'deploy\systemd\tradebot-xsm-watch.timer'))
& scp.exe @sshArgs -P 48222 @files "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
sudo -n install -d -o root -g root -m 755 /opt/tradebot/xsm-paper
sudo -n install -o root -g root -m 644 /tmp/xsm_paper.py /opt/tradebot/xsm-paper/xsm_paper.py
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_paper/xsm_paper
sudo -n install -o root -g root -m 644 /tmp/tradebot-xsm-paper.service /tmp/tradebot-xsm-paper.timer /tmp/tradebot-xsm-watch.service /tmp/tradebot-xsm-watch.timer /etc/systemd/system/
rm -f /tmp/xsm_paper.py /tmp/tradebot-xsm-paper.service /tmp/tradebot-xsm-paper.timer /tmp/tradebot-xsm-watch.service /tmp/tradebot-xsm-watch.timer
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now tradebot-xsm-paper.timer tradebot-xsm-watch.timer
sudo -n systemctl start tradebot-xsm-paper.service || true
sudo -n -u tradebot cat /var/lib/tradebot/crowd_paper/xsm_paper/run_status.json || true
systemctl list-timers --no-pager | grep xsm
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
$pairs = @('tools/xsm_paper.py=/opt/tradebot/xsm-paper/xsm_paper.py', 'deploy/systemd/tradebot-xsm-paper.service=/etc/systemd/system/tradebot-xsm-paper.service', 'deploy/systemd/tradebot-xsm-paper.timer=/etc/systemd/system/tradebot-xsm-paper.timer', 'deploy/systemd/tradebot-xsm-watch.service=/etc/systemd/system/tradebot-xsm-watch.service', 'deploy/systemd/tradebot-xsm-watch.timer=/etc/systemd/system/tradebot-xsm-watch.timer')
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') xsm-paper @pairs
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
