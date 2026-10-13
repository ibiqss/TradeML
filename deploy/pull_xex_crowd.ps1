param(
    [string]$Destination = ""
)
# Read-only pull of the server's cross-exchange crowd recordings (/var/lib/tradebot/xex_crowd/*.jsonl) to this computer.
# The server only records (tradebot-xex-crowd-recorder.timer); research uses the local copy under data/xex_crowd_live/.
# Files on the server are append-only by day; this copies them as a tar stream and overwrites the local copy of each day file.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Destination) { $Destination = Join-Path $repoRoot 'data\xex_crowd_live' }
New-Item -ItemType Directory -Force -Path $Destination | Out-Null
$keyPath = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$tarFile = Join-Path $env:TEMP ("xex_crowd_" + [guid]::NewGuid().ToString('N') + ".tar.gz")
try {
    & ssh.exe -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -p 48222 -i $keyPath ubuntu@129.159.25.138 "sudo -n tar czf - -C /var/lib/tradebot xex_crowd" > $tarFile
    if ($LASTEXITCODE -ne 0) { throw 'Remote read failed.' }
    & tar.exe -xzf $tarFile -C $Destination --strip-components=1
    if ($LASTEXITCODE -ne 0) { throw 'Local extract failed.' }
    Get-ChildItem $Destination -Filter *.jsonl | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
}
finally {
    if (Test-Path -LiteralPath $tarFile) { [System.IO.File]::Delete($tarFile) }
}
