# Installs/updates the NL paper recorder (NL_D10_H28 + NL_TP50 + NL_DAILY_VT20 at zero weight) on the shadow host.
# Public Binance data only: no API keys, no orders. Code -> /opt/tradebot/nl-paper (root-owned);
# state -> /var/lib/tradebot/crowd_paper/nl_paper (inside the crowd_paper tree, so the daily state backup covers it).
# Plans: PLAN_nl_quant_exits.md (75954b5a) & PLAN_nl_dd_control.md (530c5e9c). Run only with the user's approval, after tests.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$files = @(
  (Join-Path $repoRoot 'tools\nl_paper.py'),
  (Join-Path $repoRoot 'deploy\systemd\tradebot-nl-paper.service'),
  (Join-Path $repoRoot 'deploy\systemd\tradebot-nl-paper.timer')
)
& scp.exe @sshArgs -P 48222 @files "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
sudo -n install -d -o root -g root -m 755 /opt/tradebot/nl-paper
sudo -n install -o root -g root -m 644 /tmp/nl_paper.py /opt/tradebot/nl-paper/nl_paper.py
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_paper/nl_paper
sudo -n install -o root -g root -m 644 /tmp/tradebot-nl-paper.service /tmp/tradebot-nl-paper.timer /etc/systemd/system/
rm -f /tmp/nl_paper.py /tmp/tradebot-nl-paper.service /tmp/tradebot-nl-paper.timer
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now tradebot-nl-paper.timer
sudo -n systemctl start tradebot-nl-paper.service || true
sudo -n -u tradebot cat /var/lib/tradebot/crowd_paper/nl_paper/run_status.json || true
systemctl list-timers --no-pager | grep nl-paper
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
$pairs = @(
  'tools/nl_paper.py=/opt/tradebot/nl-paper/nl_paper.py',
  'deploy/systemd/tradebot-nl-paper.service=/etc/systemd/system/tradebot-nl-paper.service',
  'deploy/systemd/tradebot-nl-paper.timer=/etc/systemd/system/tradebot-nl-paper.timer'
)
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') nl-paper @pairs
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
