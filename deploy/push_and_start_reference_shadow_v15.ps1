$ErrorActionPreference = 'Stop'

# v15: read-only operational console and explicit reconciliation semantics.
$archive = Join-Path $PSScriptRoot '..\deploy\releases\reference-shadow-20260911v15\release.tar.gz'
$archive = [IO.Path]::GetFullPath($archive)
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$hostName = '129.159.25.138'; $port = '48222'; $user = 'ubuntu'
$expectedArchive = '05f44845849ead48a41b5b759622cfd04d9f11d975a0128a2f9bb9a886feca19'
$expectedManifest = '558b309c7c22ad824bc971a2f2362eecb8c5699e007de427e69863ad7db9ba5d'
if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { throw "Release archive missing: $archive" }
if (-not (Test-Path -LiteralPath $key -PathType Leaf)) { throw "SSH key missing: $key" }
$localHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($localHash -ne $expectedArchive) { throw "Local archive hash mismatch: $localHash" }

$remoteCommand = @'
set -euo pipefail
archive=/tmp/reference-shadow-20260911v15.release.tar.gz
root=/opt/tradebot/releases/reference-shadow-20260911v15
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
