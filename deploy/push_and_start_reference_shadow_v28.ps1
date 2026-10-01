$ErrorActionPreference = 'Stop'

# v28: final P1/P2 hardening package. Single SSH session, exact hash checks,
# reference-only services, read-only API smoke tests, live execution false.
$archive = Join-Path $PSScriptRoot '..\deploy\releases\reference-shadow-20260911v28\release.tar.gz'
$archive = [IO.Path]::GetFullPath($archive)
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$hostName = '129.159.25.138'; $port = '48222'; $user = 'ubuntu'
$expectedArchive = 'a40594cc3f41e9487ad61251ffa73340aeee9f17e56dfe27b4dc94c458f1348e'
$expectedManifest = 'c6477ddfdfe52faabbbcb2620c19b8a2a42bc2678e384c2eaaead2d1b3423c1c'
if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { throw "Release archive missing: $archive" }
if (-not (Test-Path -LiteralPath $key -PathType Leaf)) { throw "SSH key missing: $key" }
$localHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($localHash -ne $expectedArchive) { throw "Local archive hash mismatch: $localHash" }
$remoteCommand = @'
set -euo pipefail
archive=/tmp/reference-shadow-20260911v28.release.tar.gz
root=/opt/tradebot/releases/reference-shadow-20260911v28
manifest_sha=__MANIFEST_SHA__
archive_sha=__ARCHIVE_SHA__
trap 'rm -f -- "$archive"' EXIT
cat > "$archive"
actual=$(sha256sum "$archive"); actual=${actual%% *}; test "$actual" = "$archive_sha"
test ! -e "$root"
sudo -n install -d -o root -g root "$root"
sudo -n tar -xzf "$archive" -C "$root"
actual=$(sudo -n sha256sum "$root/release_manifest.json"); actual=${actual%% *}; test "$actual" = "$manifest_sha"
sudo -n /usr/bin/python3 -B "$root/deploy/reference_install.py" verify --root "$root" --manifest-sha256 "$manifest_sha"
for unit in tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service tradebot-reference-notifier-failure.service; do sudo -n systemctl stop "$unit" || true; done
sudo -n /usr/bin/python3 -B "$root/deploy/reference_install.py" install --root "$root" --manifest-sha256 "$manifest_sha"
sudo -n /usr/bin/python3 -B "$root/deploy/reference_install.py" start --root "$root" --manifest-sha256 "$manifest_sha"
sudo -n systemctl --no-pager --full status tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service
for endpoint in status api/trades api/decisions; do curl -fsS "http://127.0.0.1:8765/$endpoint" >/dev/null; done
curl -fsS 'http://127.0.0.1:8765/api/events?limit=100' >/dev/null
curl -fsS 'http://127.0.0.1:8765/api/notifications?limit=50' >/dev/null
test "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8765/api/chart)" = 404
sudo -n /usr/bin/python3 -B "$root/deploy/reference_acceptance_check.py" --root /opt/tradebot/reference-current --state-dir /var/lib/tradebot/reference-shadow
'@
$remoteCommand = $remoteCommand.Replace('__MANIFEST_SHA__',$expectedManifest).Replace('__ARCHIVE_SHA__',$expectedArchive)
$startInfo = New-Object System.Diagnostics.ProcessStartInfo
$startInfo.FileName = 'ssh.exe'; $startInfo.UseShellExecute = $false; $startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardInput = $true; $startInfo.RedirectStandardOutput = $true; $startInfo.RedirectStandardError = $true
$startInfo.Arguments = "-o BatchMode=yes -o StrictHostKeyChecking=yes -p $port -i `"$key`" $user@$hostName `"$remoteCommand`""
$process = New-Object System.Diagnostics.Process; $process.StartInfo = $startInfo
if (-not ($process.Start())) { throw 'Could not start ssh.exe' }
try {
    $input = $process.StandardInput.BaseStream; $file = [IO.File]::OpenRead($archive)
    try { $file.CopyTo($input) } finally { $file.Dispose() }
    $input.Close(); $stdout = $process.StandardOutput.ReadToEnd(); $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit(); $exitCode = $process.ExitCode
} finally { $process.Dispose() }
if ($stdout) { Write-Output $stdout }
if ($exitCode -ne 0) { if ($stderr) { Write-Error $stderr }; throw "Single-session remote install failed with exit code $exitCode" }
if ($stderr) { Write-Warning $stderr }
