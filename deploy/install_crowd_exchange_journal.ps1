# Install the read-only SOL observer and reporting CLI alongside the existing executor.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$target = 'ubuntu@129.159.25.138'
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$sshOptions = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-i', $key)
$sshArgs = $sshOptions + @('-p', '48222', $target)
$stage = & ssh.exe @sshArgs 'mktemp -d /tmp/crowd-journal.XXXXXXXX'
if ($LASTEXITCODE -ne 0 -or $stage -notmatch '^/tmp/crowd-journal\.[a-zA-Z0-9]{8}$') { throw 'Could not create upload directory.' }
$mapping = [ordered]@{
    'tools/crowd_exchange_journal.py' = '/opt/tradebot/crowd-live/crowd_exchange_journal.py'
    'tools/live_vs_paper.py' = '/opt/tradebot/crowd-live/live_vs_paper.py'
    'deploy/systemd/tradebot-crowd-exchange-journal.service' = '/etc/systemd/system/tradebot-crowd-exchange-journal.service'
    'deploy/systemd/tradebot-crowd-exchange-journal.timer' = '/etc/systemd/system/tradebot-crowd-exchange-journal.timer'
}
$files = @($mapping.Keys | ForEach-Object { Join-Path $repo $_ })
& scp.exe @sshOptions -P 48222 @files "${target}:$stage/"
if ($LASTEXITCODE -ne 0) { throw 'Observer upload failed.' }
$clientHash = (Get-FileHash (Join-Path $repo 'tools/crowd_live.py')).Hash.ToLowerInvariant()
$remote = @("set -eu", "cd '$stage'", "echo '$clientHash  /opt/tradebot/crowd-live/crowd_live.py' | sudo -n -u tradebot sha256sum -c -")
$reportPath = $mapping['tools/live_vs_paper.py']
$records = Get-Content (Join-Path $repo 'deploy/deployments.jsonl') | ForEach-Object { $_ | ConvertFrom-Json }
$previous = @($records | Where-Object { $_.all_match -and $_.files.PSObject.Properties[$reportPath] })[-1]
$oldReportHash = $previous.files.PSObject.Properties[$reportPath].Value.server
$newReportHash = (Get-FileHash (Join-Path $repo 'tools/live_vs_paper.py')).Hash.ToLowerInvariant()
if ($oldReportHash -notmatch '^[a-f0-9]{64}$') { throw 'Previous reporting CLI deployment hash unavailable.' }
$remote += "echo '$oldReportHash  $reportPath' | sudo -n -u tradebot sha256sum -c - || echo '$newReportHash  $reportPath' | sudo -n -u tradebot sha256sum -c -"
foreach ($pair in $mapping.GetEnumerator()) {
    $name = Split-Path $pair.Key -Leaf
    $sha = (Get-FileHash (Join-Path $repo $pair.Key)).Hash.ToLowerInvariant()
    $remote += "echo '$sha  $name' | sha256sum -c -"
}
foreach ($pair in $mapping.GetEnumerator()) {
    $name = Split-Path $pair.Key -Leaf
    $remote += "sudo -n install -o root -g root -m 644 '$name' '$($pair.Value)'"
    $remote += "unlink '$name'"
}
$remote += @("cd /", "rmdir '$stage'",
             'sudo -n install -d -m 750 -o tradebot -g tradebot /var/lib/tradebot/crowd_live/exchange_journal',
             'sudo -n systemctl daemon-reload',
             'sudo -n systemctl start tradebot-crowd-exchange-journal.service',
             'sudo -n systemctl enable --now tradebot-crowd-exchange-journal.timer')
($remote -join "`n") + "`n# end" | & ssh.exe @sshArgs 'bash -s'
if ($LASTEXITCODE -ne 0) { throw 'Observer installation or first read failed.' }
$pairs = @($mapping.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" })
& (Join-Path $repo '.venv/Scripts/python.exe') (Join-Path $repo 'tools/record_deployment.py') crowd-exchange-journal @pairs
if ($LASTEXITCODE -ne 0) { throw 'Observer deployment hashes did not match.' }
