$ErrorActionPreference = 'Stop'

# v14: read-only operational console, explicit reconciliation semantics.
# This is a single-session, versioned rollout. It preserves paper state and
# keeps live execution disabled; run only after reviewing the local hashes.
$archive = Join-Path $PSScriptRoot '..\deploy\releases\reference-shadow-20260911v14\release.tar.gz'
$archive = [IO.Path]::GetFullPath($archive)
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$hostName = '129.159.25.138'; $port = '48222'; $user = 'ubuntu'
$expectedArchive = '58a9b8ae1f75c0456d374c2413dea737dcc779f389d7f5df65c7903fbccaf2b5'
$expectedManifest = '41e29fafbc285baf842092313d9e2fd31e276f21a4831a541b3812e7d145c6ca'
if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { throw "Release archive missing: $archive" }
if (-not (Test-Path -LiteralPath $key -PathType Leaf)) { throw "SSH key missing: $key" }
$localHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($localHash -ne $expectedArchive) { throw "Local archive hash mismatch: $localHash" }

$remoteCommand = @'
set -euo pipefail
archive=/tmp/reference-shadow-20260911v14.release.tar.gz
root=/opt/tradebot/releases/reference-shadow-20260911v14
manifest_sha=__MANIFEST_SHA__
archive_sha=__ARCHIVE_SHA__
cat > $archive
actual=$(sha256sum $archive); actual=${actual%% *}; test $actual = $archive_sha
test ! -e $root
sudo -n install -d -o root -g root $root
sudo -n tar -xzf $archive -C $root
actual=$(sudo -n sha256sum $root/release_manifest.json); actual=${actual%% *}; test $actual = $manifest_sha
sudo -n /usr/bin/python3 -B $root/deploy/reference_install.py verify --root $root --manifest-sha256 $manifest_sha
for unit in tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service; do sudo -n systemctl stop $unit; done
sudo -n /usr/bin/python3 -B $root/deploy/reference_install.py install --root $root --manifest-sha256 $manifest_sha
sudo -n /usr/bin/python3 -B $root/deploy/reference_install.py start --root $root --manifest-sha256 $manifest_sha
sudo -n systemctl --no-pager --full status tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service
curl -fsS http://127.0.0.1:8765/status >/dev/null
curl -fsS http://127.0.0.1:8765/api/trades >/dev/null
curl -fsS http://127.0.0.1:8765/api/decisions >/dev/null
curl -fsS 'http://127.0.0.1:8765/api/events?limit=100' >/dev/null
curl -fsS 'http://127.0.0.1:8765/api/notifications?limit=50' >/dev/null
test "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8765/api/chart)" = 404
'@
$remoteCommand = $remoteCommand.Replace('__MANIFEST_SHA__',$expectedManifest).Replace('__ARCHIVE_SHA__',$expectedArchive)

$startInfo = New-Object System.Diagnostics.ProcessStartInfo
$startInfo.FileName = 'ssh.exe'; $startInfo.UseShellExecute = $false; $startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardInput = $true; $startInfo.RedirectStandardOutput = $true; $startInfo.RedirectStandardError = $true
$startInfo.Arguments = "-o BatchMode=yes -o StrictHostKeyChecking=yes -p $port -i `"$key`" $user@$hostName `"$remoteCommand`""
$process = New-Object System.Diagnostics.Process; $process.StartInfo = $startInfo
if (-not $process.Start()) { throw 'Could not start ssh.exe' }
$exitCode = $null
try {
    $input = $process.StandardInput.BaseStream
    $file = [IO.File]::OpenRead($archive)
    try { $file.CopyTo($input) } finally { $file.Dispose() }
    $input.Close(); $stdout = $process.StandardOutput.ReadToEnd(); $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit(); $exitCode = $process.ExitCode
} finally { $process.Dispose() }
if ($stdout) { Write-Output $stdout }
if ($exitCode -ne 0) { if ($stderr) { Write-Error $stderr }; throw "Single-session remote install failed with exit code $exitCode" }
if ($stderr) { Write-Warning $stderr }
