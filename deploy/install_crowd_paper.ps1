param([string]$Seed = "")
# Installs/updates the CROWD_MA200 paper recorder on the shadow host (deploy/oracle_shadow_target.json).
# Public Binance data only: no API keys, no orders. Code -> /opt/tradebot/crowd-paper (root-owned), state -> /var/lib/tradebot/crowd_paper.
# -Seed <json> (from tools/crowd_paper_seed.py) is applied once; stores are append-only, so re-applying a seed never rewrites data.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$extSeed = Join-Path $env:TEMP 'crowd_paper_ext_seed.json'
& (Join-Path $repoRoot '.venv\Scripts\python.exe') -W ignore (Join-Path $repoRoot 'tools\crowd_paper_ext_seed.py') $extSeed --start 2026-10-14
if ($LASTEXITCODE -ne 0) { throw 'ext seed failed' }
$k2Seed = Join-Path (Get-Item $env:TEMP).FullName 'k2c4_seed'  # long path: Remove-Item fails on the 8.3 short name
if (Test-Path $k2Seed) { Remove-Item -Recurse -Force $k2Seed }
& (Join-Path $repoRoot '.venv\Scripts\python.exe') -W ignore (Join-Path $repoRoot 'tools\k2c4_paper_seed.py') $k2Seed --from 2026-03-01 --to 2026-10-15
if ($LASTEXITCODE -ne 0) { throw 'k2c4 seed failed' }
& scp.exe @sshArgs -P 48222 -r $k2Seed "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'k2c4 seed upload failed' }
$files = @($extSeed, (Join-Path $repoRoot 'tools\k2c4_core.py'), (Join-Path $repoRoot 'tools\k2c4_features.py'), (Join-Path $repoRoot 'tools\k2c4_paper.py'), (Join-Path $repoRoot 'tools\crowd_paper_ext.py'), (Join-Path $repoRoot 'tools\crowd_paper.py'), (Join-Path $repoRoot 'tools\crowd_paper_legs.py'), (Join-Path $repoRoot 'tools\crowd_paper_lots.py'), (Join-Path $repoRoot 'tools\crowd_paper_runner.py'), (Join-Path $repoRoot 'tools\paper_digest.py'), (Join-Path $repoRoot 'deploy\systemd\tradebot-unit-alert@.service'), (Join-Path $repoRoot 'deploy\crowd_paper_legs_seed.json'), (Join-Path $repoRoot 'deploy\systemd\tradebot-crowd-paper.service'), (Join-Path $repoRoot 'deploy\systemd\tradebot-crowd-paper.timer'))
if ($Seed) { $files += (Resolve-Path $Seed).Path }
& scp.exe @sshArgs -P 48222 @files "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$seedName = if ($Seed) { Split-Path $Seed -Leaf } else { '' }
$remote = @"
set -e
sudo -n install -d -o root -g root -m 755 /opt/tradebot/crowd-paper
sudo -n install -o root -g root -m 644 /tmp/crowd_paper.py /opt/tradebot/crowd-paper/crowd_paper.py
sudo -n install -o root -g root -m 644 /tmp/crowd_paper_runner.py /opt/tradebot/crowd-paper/crowd_paper_runner.py
sudo -n install -o root -g root -m 644 /tmp/paper_digest.py /opt/tradebot/crowd-paper/paper_digest.py
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_paper
sudo -n install -o root -g root -m 644 /tmp/crowd_paper_legs.py /opt/tradebot/crowd-paper/crowd_paper_legs.py
sudo -n install -o root -g root -m 644 /tmp/crowd_paper_lots.py /opt/tradebot/crowd-paper/crowd_paper_lots.py
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_paper/legs
sudo -n install -o root -g root -m 644 /tmp/crowd_paper_ext.py /opt/tradebot/crowd-paper/crowd_paper_ext.py
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_paper/ext
sudo -n install -o root -g root -m 644 /tmp/k2c4_core.py /tmp/k2c4_features.py /tmp/k2c4_paper.py /opt/tradebot/crowd-paper/
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/crowd_paper/k2c4 /var/lib/tradebot/crowd_paper/k2c4/seed_in
if ! sudo -n test -e /var/lib/tradebot/crowd_paper/k2c4/store/perp_BTC.parquet; then sudo -n install -o tradebot -g tradebot -m 640 /tmp/k2c4_seed/*.parquet /var/lib/tradebot/crowd_paper/k2c4/seed_in/; sudo -n -u tradebot /opt/tradebot/venv/bin/python /opt/tradebot/crowd-paper/k2c4_paper.py --state /var/lib/tradebot/crowd_paper --seed-dir /var/lib/tradebot/crowd_paper/k2c4/seed_in --no-telegram; fi
rm -rf /tmp/k2c4_seed /tmp/k2c4_core.py /tmp/k2c4_features.py /tmp/k2c4_paper.py
sudo -n test -e /var/lib/tradebot/crowd_paper/ext/seed.json || sudo -n install -o tradebot -g tradebot -m 640 /tmp/crowd_paper_ext_seed.json /var/lib/tradebot/crowd_paper/ext/seed.json
sudo -n test -e /var/lib/tradebot/crowd_paper/legs/seed.json || sudo -n install -o tradebot -g tradebot -m 640 /tmp/crowd_paper_legs_seed.json /var/lib/tradebot/crowd_paper/legs/seed.json
if [ -n '$seedName' ]; then
  sudo -n install -o tradebot -g tradebot -m 640 /tmp/$seedName /var/lib/tradebot/crowd_paper/seed.json
  sudo -n -u tradebot /usr/bin/python3 /opt/tradebot/crowd-paper/crowd_paper.py --state /var/lib/tradebot/crowd_paper --seed /var/lib/tradebot/crowd_paper/seed.json
  rm -f /tmp/$seedName
fi
sudo -n install -o root -g root -m 644 /tmp/tradebot-crowd-paper.service /tmp/tradebot-crowd-paper.timer /tmp/tradebot-unit-alert@.service /etc/systemd/system/
rm -f /tmp/crowd_paper_runner.py /tmp/paper_digest.py /tmp/tradebot-unit-alert@.service /tmp/crowd_paper.py /tmp/crowd_paper_ext.py /tmp/crowd_paper_ext_seed.json /tmp/crowd_paper_legs.py /tmp/crowd_paper_lots.py /tmp/crowd_paper_legs_seed.json /tmp/tradebot-crowd-paper.service /tmp/tradebot-crowd-paper.timer
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now tradebot-crowd-paper.timer
sudo -n sha256sum /opt/tradebot/crowd-paper/crowd_paper_lots.py /opt/tradebot/crowd-paper/crowd_paper_runner.py /opt/tradebot/crowd-paper/paper_digest.py /opt/tradebot/crowd-paper/k2c4_core.py /opt/tradebot/crowd-paper/k2c4_features.py /opt/tradebot/crowd-paper/crowd_paper.py /opt/tradebot/crowd-paper/crowd_paper_legs.py /opt/tradebot/crowd-paper/crowd_paper_ext.py /opt/tradebot/crowd-paper/k2c4_paper.py
sudo -n systemctl start tradebot-crowd-paper.service || true
sudo -n -u tradebot cat /var/lib/tradebot/crowd_paper/run_status.json || true
sudo -n -u tradebot cat /var/lib/tradebot/crowd_paper/legs/legs.json | head -c 300
sudo -n -u tradebot python3 -c "import json; d=json.load(open('/var/lib/tradebot/crowd_paper/ext/ext.json')); print(d['now'], d['summary'], d['errors'], d['latest_inputs'])"
sudo -n -u tradebot /opt/tradebot/venv/bin/python -c "import json; d=json.load(open('/var/lib/tradebot/crowd_paper/k2c4/k2c4.json')); print('K2C4', d['now'], d['summary'], d['errors'], d['store_last'])"
systemctl list-timers --no-pager | grep crowd-paper
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
$pairs = @('tools/crowd_paper.py=/opt/tradebot/crowd-paper/crowd_paper.py', 'tools/crowd_paper_legs.py=/opt/tradebot/crowd-paper/crowd_paper_legs.py', 'tools/crowd_paper_lots.py=/opt/tradebot/crowd-paper/crowd_paper_lots.py', 'tools/crowd_paper_ext.py=/opt/tradebot/crowd-paper/crowd_paper_ext.py', 'tools/crowd_paper_runner.py=/opt/tradebot/crowd-paper/crowd_paper_runner.py', 'tools/paper_digest.py=/opt/tradebot/crowd-paper/paper_digest.py', 'tools/k2c4_paper.py=/opt/tradebot/crowd-paper/k2c4_paper.py', 'tools/k2c4_core.py=/opt/tradebot/crowd-paper/k2c4_core.py', 'tools/k2c4_features.py=/opt/tradebot/crowd-paper/k2c4_features.py', 'deploy/systemd/tradebot-crowd-paper.service=/etc/systemd/system/tradebot-crowd-paper.service', 'deploy/systemd/tradebot-crowd-paper.timer=/etc/systemd/system/tradebot-crowd-paper.timer', 'deploy/systemd/tradebot-unit-alert@.service=/etc/systemd/system/tradebot-unit-alert@.service')
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') crowd-paper @pairs
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
