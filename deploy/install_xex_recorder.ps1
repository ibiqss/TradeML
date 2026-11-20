# Installs tools/xex_crowd_recorder.py on the shadow host (/opt/tradebot/xex-recorder/, run by tradebot-xex-crowd-recorder.timer, hourly at :07).
# Changes only that one code file; unit, timer, state and env files stay as they are. Public data only, no keys, no orders.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$now = (Get-Date).ToUniversalTime()
if ($now.Hour -eq 0 -or ($now.Hour -eq 1 -and $now.Minute -lt 5)) { throw 'Not during the 00:00-01:05 UTC decision window.' }
$src = Join-Path $repoRoot 'tools\xex_crowd_recorder.py'
& scp.exe @sshArgs -P 48222 $src "${target}:/tmp/xex_crowd_recorder.py"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
/usr/bin/python3 -m py_compile /tmp/xex_crowd_recorder.py
sudo -n install -o root -g root -m 644 /tmp/xex_crowd_recorder.py /opt/tradebot/xex-recorder/xex_crowd_recorder.py
rm -f /tmp/xex_crowd_recorder.py
systemctl list-timers --no-pager tradebot-xex-crowd-recorder.timer | head -3
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local source (deploy/deployments.jsonl)
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') xex-recorder 'tools/xex_crowd_recorder.py=/opt/tradebot/xex-recorder/xex_crowd_recorder.py'
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server file differs from the local source' }
