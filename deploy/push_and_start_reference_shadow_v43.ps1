$ErrorActionPreference = 'Stop'
$releaseId = if($env:REFERENCE_RELEASE_ID){$env:REFERENCE_RELEASE_ID}else{'reference-shadow-20260913v43'}
$expectedArchive = if($env:REFERENCE_ARCHIVE_SHA256){$env:REFERENCE_ARCHIVE_SHA256}else{'66f74cbde9056b48b2149b154fc4f54dbf0f896b9cb3d030739b44d69a6b39a9'}
$expectedManifest = if($env:REFERENCE_MANIFEST_SHA256){$env:REFERENCE_MANIFEST_SHA256}else{'3823b5536ddc859ecaa206b41ea3a0f78e88a3f10c9d8104d7cf91db295d40d8'}
$archive = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ("..\deploy\releases\$releaseId\release.tar.gz")))
$key = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'; $hostName='129.159.25.138'; $port='48222'; $user='ubuntu'
if(-not(Test-Path -LiteralPath $archive -PathType Leaf)){throw "Release archive missing: $archive"}
if(-not(Test-Path -LiteralPath $key -PathType Leaf)){throw "SSH key missing: $key"}
if((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedArchive){throw 'Local archive hash mismatch'}
$remoteCommand=@"
set -euo pipefail
archive=/tmp/$releaseId.release.tar.gz; root=/opt/tradebot/releases/$releaseId
manifest_sha=$expectedManifest; archive_sha=$expectedArchive
cat > "`$archive"; actual=`$(sha256sum "`$archive"); actual=`${actual%% *}; test "`$actual" = "`$archive_sha"; test ! -e "`$root"
sudo -n install -d -o root -g root "`$root"; sudo -n tar -xzf "`$archive" -C "`$root"; actual=`$(sudo -n sha256sum "`$root/release_manifest.json"); actual=`${actual%% *}; test "`$actual" = "`$manifest_sha"
sudo -n /usr/bin/python3 -B "`$root/deploy/reference_install.py" verify --root "`$root" --manifest-sha256 "`$manifest_sha"
for unit in tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service tradebot-reference-notifier-failure.service; do sudo -n systemctl stop "`$unit" || true; done
sudo -n /usr/bin/python3 -B "`$root/deploy/reference_install.py" install --root "`$root" --manifest-sha256 "`$manifest_sha"; sudo -n /usr/bin/python3 -B "`$root/deploy/reference_install.py" start --root "`$root" --manifest-sha256 "`$manifest_sha"
ready=0
for _ in `$(seq 1 90); do
  active=1
  for unit in tradebot-reference-collector.service tradebot-reference-worker.service tradebot-reference-dashboard.service tradebot-reference-notifier.service; do
    sudo -n systemctl is-active --quiet "`$unit" || active=0
  done
  if [ "`$active" -eq 1 ] && curl -fsS http://127.0.0.1:8765/api/status >/dev/null; then ready=1; break; fi
  sleep 1
done
test "`$ready" -eq 1
sudo -n /usr/bin/python3 -B "`$root/deploy/reference_acceptance_check.py" --root /opt/tradebot/reference-current --state-dir /var/lib/tradebot/reference-shadow
for endpoint in status api/trades api/decisions; do curl -fsS "http://127.0.0.1:8765/`$endpoint" >/dev/null; done; curl -fsS 'http://127.0.0.1:8765/api/events?limit=100' >/dev/null; curl -fsS 'http://127.0.0.1:8765/api/notifications?limit=50' >/dev/null; test "`$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8765/api/chart)" -eq 404
"@
$startInfo=New-Object System.Diagnostics.ProcessStartInfo; $startInfo.FileName='ssh.exe'; $startInfo.UseShellExecute=$false; $startInfo.CreateNoWindow=$true; $startInfo.RedirectStandardInput=$true; $startInfo.RedirectStandardOutput=$true; $startInfo.RedirectStandardError=$true; $startInfo.Arguments="-o BatchMode=yes -o StrictHostKeyChecking=yes -p $port -i `"$key`" $user@$hostName `"$remoteCommand`""
$process=New-Object System.Diagnostics.Process; $process.StartInfo=$startInfo; if(-not($process.Start())){throw 'Could not start ssh.exe'}
try{$input=$process.StandardInput.BaseStream;$file=[IO.File]::OpenRead($archive);try{$file.CopyTo($input)}finally{$file.Dispose()};$input.Close();$stdout=$process.StandardOutput.ReadToEnd();$stderr=$process.StandardError.ReadToEnd();$process.WaitForExit();$exitCode=$process.ExitCode}finally{$process.Dispose()}
if($stdout){Write-Output $stdout};if($exitCode -ne 0){if($stderr){Write-Error $stderr};throw "Single-session remote install failed with exit code $exitCode"};if($stderr){Write-Warning $stderr}
