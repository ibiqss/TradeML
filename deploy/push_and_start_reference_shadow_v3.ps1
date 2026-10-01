$ErrorActionPreference = 'Stop'

$archive = Join-Path $PSScriptRoot '..\deploy\releases\reference-shadow-20260910v3\release.tar.gz'
$archive = [IO.Path]::GetFullPath($archive)
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$hostName = '129.159.25.138'
$port = '48222'
$user = 'ubuntu'
$expectedArchive = '3dba3ad4ce4cc4cfee45f0bddc2956a32732ec5a81877786e4cd69f5e64e0985'
$expectedManifest = '7e261c3ae3fc9f9a9634fe8b011648fd9c4b86d57dee02065520b83520d6dcf7'

if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { throw "Release archive missing: $archive" }
if (-not (Test-Path -LiteralPath $key -PathType Leaf)) { throw "SSH key missing: $key" }
$localHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($localHash -ne $expectedArchive) { throw "Local archive hash mismatch: $localHash" }

# One SSH session: archive bytes are streamed on stdin; all remote steps run
# in this same verified shell. Live execution remains disabled by the bundle.
$remoteCommand = @'
set -euo pipefail
archive=/tmp/reference-shadow-20260910v3.release.tar.gz
root=/opt/tradebot/releases/reference-shadow-20260910v3
manifest_sha=__MANIFEST_SHA__
archive_sha=__ARCHIVE_SHA__
cat > $archive
actual=$(sha256sum $archive)
actual=${actual%% *}
test $actual = $archive_sha
if sudo -n test -f $root/release_manifest.json; then
  actual=$(sudo -n sha256sum $root/release_manifest.json)
  actual=${actual%% *}
  test $actual = $manifest_sha
else
  test ! -e $root
  sudo -n install -d -o root -g root $root
  sudo -n tar -xzf $archive -C $root
  actual=$(sudo -n sha256sum $root/release_manifest.json)
  actual=${actual%% *}
  test $actual = $manifest_sha
fi
sudo -n /usr/bin/python3 -B $root/deploy/reference_install.py verify --root $root --manifest-sha256 $manifest_sha
for unit in tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service; do sudo -n systemctl stop $unit; done
sudo -n /usr/bin/python3 -B $root/deploy/reference_install.py install --root $root --manifest-sha256 $manifest_sha
sudo -n /usr/bin/python3 -B $root/deploy/reference_install.py start --root $root --manifest-sha256 $manifest_sha
sudo systemctl --no-pager --full status tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service
curl -fsS http://127.0.0.1:8765/status
'@
$remoteCommand = $remoteCommand.Replace('__MANIFEST_SHA__',$expectedManifest).Replace('__ARCHIVE_SHA__',$expectedArchive)

$startInfo = New-Object System.Diagnostics.ProcessStartInfo
$startInfo.FileName = 'ssh.exe'
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardInput = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true
$startInfo.Arguments = "-o BatchMode=yes -o StrictHostKeyChecking=yes -p $port -i `"$key`" $user@$hostName `"$remoteCommand`""

$process = New-Object System.Diagnostics.Process
$process.StartInfo = $startInfo
if (-not $process.Start()) { throw 'Could not start ssh.exe' }
$exitCode = $null
try {
    $input = $process.StandardInput.BaseStream
    $file = [IO.File]::OpenRead($archive)
    try { $file.CopyTo($input) } finally { $file.Dispose() }
    $input.Close()
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    $exitCode = $process.ExitCode
} finally {
    $process.Dispose()
}
if ($stdout) { Write-Output $stdout }
if ($exitCode -ne 0) {
    if ($stderr) { Write-Error $stderr }
    throw "Single-session remote install failed with exit code $exitCode"
}
if ($stderr) { Write-Warning $stderr }
