$ErrorActionPreference = 'Stop'

# v12: Binance public chart klines with explicit collector fallback. Existing
# lifecycle state and the three frozen bundle identities are preserved.
$archive = Join-Path $PSScriptRoot '..\deploy\releases\reference-shadow-20260910v12\release.tar.gz'
$archive = [IO.Path]::GetFullPath($archive)
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$hostName = '129.159.25.138'; $port = '48222'; $user = 'ubuntu'
$expectedArchive = 'bb0cacdb01f3cc06edefdf4d6aa193475c093571f6e7c0d7f232b20c5d27e3fe'
$expectedManifest = 'b546e085a1be82bfd89c282368d378a5f7b4fa67d52a7ccb619be9692d15ff22'
if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { throw "Release archive missing: $archive" }
if (-not (Test-Path -LiteralPath $key -PathType Leaf)) { throw "SSH key missing: $key" }
$localHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($localHash -ne $expectedArchive) { throw "Local archive hash mismatch: $localHash" }

$remoteCommand = @'
set -euo pipefail
archive=/tmp/reference-shadow-20260910v12.release.tar.gz
root=/opt/tradebot/releases/reference-shadow-20260910v12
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
curl -fsS http://127.0.0.1:8765/status
curl -fsS http://127.0.0.1:8765/api/trades >/dev/null
curl -fsS 'http://127.0.0.1:8765/api/chart?symbol=SOLUSDT&tf=1h&limit=20&source=binance' >/dev/null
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
