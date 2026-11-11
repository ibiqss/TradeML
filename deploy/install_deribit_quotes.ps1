# Installs the Deribit option quote recorder on the shadow host: tools/deribit_quote_recorder.py -> /opt/tradebot/deribit-quotes,
# day files -> /var/lib/tradebot/deribit_quotes, hourly timer at minute 0 UTC, OnFailure Telegram alert. Public data only: no keys,
# no orders, no other unit is changed. Runs one recording right away and prints the result.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$target = 'ubuntu@129.159.25.138'
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$files = @((Join-Path $repoRoot 'tools\deribit_quote_recorder.py')) + (@('tradebot-deribit-quote-recorder.service', 'tradebot-deribit-quote-recorder.timer') | ForEach-Object { Join-Path $repoRoot "deploy\systemd\$_" })
& scp.exe @sshArgs -P 48222 @files "${target}:/tmp/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remote = @"
set -e
sudo -n install -d -o root -g root -m 755 /opt/tradebot/deribit-quotes
sudo -n install -o root -g root -m 644 /tmp/deribit_quote_recorder.py /opt/tradebot/deribit-quotes/deribit_quote_recorder.py
sudo -n install -d -o tradebot -g tradebot -m 750 /var/lib/tradebot/deribit_quotes
sudo -n install -o root -g root -m 644 /tmp/tradebot-deribit-quote-recorder.service /tmp/tradebot-deribit-quote-recorder.timer /etc/systemd/system/
rm -f /tmp/deribit_quote_recorder.py /tmp/tradebot-deribit-quote-recorder.service /tmp/tradebot-deribit-quote-recorder.timer
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now tradebot-deribit-quote-recorder.timer
sudo -n systemctl start tradebot-deribit-quote-recorder.service
sudo -n journalctl -u tradebot-deribit-quote-recorder.service -n 3 --no-pager
sudo -n ls -la /var/lib/tradebot/deribit_quotes
df -h /var/lib/tradebot | tail -1
systemctl list-timers --no-pager | grep deribit-quote
"@
& ssh.exe @sshArgs -p 48222 $target $remote.Replace("`r", "")
if ($LASTEXITCODE -ne 0) { throw 'Remote install failed.' }

# Record the deployment: server sha256 must equal the local sources (deploy/deployments.jsonl)
$pairs = @('tools/deribit_quote_recorder.py=/opt/tradebot/deribit-quotes/deribit_quote_recorder.py', 'deploy/systemd/tradebot-deribit-quote-recorder.service=/etc/systemd/system/tradebot-deribit-quote-recorder.service', 'deploy/systemd/tradebot-deribit-quote-recorder.timer=/etc/systemd/system/tradebot-deribit-quote-recorder.timer')
& (Join-Path $repoRoot '.venv\Scripts\python.exe') (Join-Path $repoRoot 'tools\record_deployment.py') deribit-quotes @pairs
if ($LASTEXITCODE -ne 0) { throw 'deployment record: server files differ from the local sources' }
