param([string]$Destination = "")
# Read-only pull of the server's CROWD_MA200 paper recorder state (/var/lib/tradebot/crowd_paper) to data/crowd_paper_live/.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Destination) { $Destination = Join-Path $repoRoot 'data\crowd_paper_live' }
New-Item -ItemType Directory -Force -Path $Destination | Out-Null
$keyPath = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$tarFile = Join-Path $env:TEMP ("crowd_paper_" + [guid]::NewGuid().ToString('N') + ".tar.gz")
try {
    & ssh.exe -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -p 48222 -i $keyPath ubuntu@129.159.25.138 "sudo -n tar czf - -C /var/lib/tradebot --exclude=crowd_paper/seed.json --exclude=crowd_paper/.lock crowd_paper" > $tarFile
    if ($LASTEXITCODE -ne 0) { throw 'Remote read failed.' }
    & tar.exe -xzf $tarFile -C $Destination --strip-components=1
    if ($LASTEXITCODE -ne 0) { throw 'Local extract failed.' }
    Get-Content (Join-Path $Destination 'status.json')
}
finally {
    if (Test-Path -LiteralPath $tarFile) { [System.IO.File]::Delete($tarFile) }
}
