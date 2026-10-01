param(
    [string]$OutputFile = ""
)

$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$inputRoot = [System.IO.Path]::GetFullPath((Join-Path $repoRoot 'analysis\input'))
if (-not $OutputFile) {
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss')
    $OutputFile = Join-Path $inputRoot "server_runtime_$stamp.sqlite3"
}
$OutputFile = [System.IO.Path]::GetFullPath($OutputFile)
if (-not $OutputFile.StartsWith($inputRoot + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'OutputFile must be a new file inside analysis/input.'
}
if ([System.IO.Path]::GetExtension($OutputFile) -ne '.sqlite3') {
    throw 'OutputFile must use the .sqlite3 extension.'
}
if (Test-Path -LiteralPath $OutputFile) {
    throw "Refusing to overwrite existing snapshot: $OutputFile"
}

$keyPath = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$hostName = '129.159.25.138'
$port = '48222'
$user = 'ubuntu'
if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf)) {
    throw 'The configured SSH key is unavailable.'
}

$remotePath = '/tmp/tradebot-runtime-' + [guid]::NewGuid().ToString('N') + '.sqlite3'
$sshOptions = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-p', $port, '-i', $keyPath)
$scpOptions = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15', '-P', $port, '-i', $keyPath)
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Project virtualenv Python is unavailable for snapshot verification.'
}

$remoteDbLiteral = $remotePath.Replace("'", "''")
$remotePython = @"
import hashlib,json,os,pwd,sqlite3
source=sqlite3.connect('file:/var/lib/tradebot/reference-shadow/worker/runtime.sqlite3?mode=ro',uri=True,timeout=15)
source.execute('PRAGMA query_only=ON')
destination=sqlite3.connect('$remoteDbLiteral',timeout=30)
try:
    source.backup(destination,pages=256,sleep=0.01)
    destination.commit()
    integrity=destination.execute('PRAGMA integrity_check').fetchone()[0]
    result={'integrity_check':integrity,'runtime_events':destination.execute('SELECT COUNT(*) FROM runtime_events').fetchone()[0],'candle_input_snapshots':destination.execute('SELECT COUNT(*) FROM candle_input_snapshots').fetchone()[0],'latest_candle_time':destination.execute('SELECT MAX(candle_time) FROM candle_input_snapshots').fetchone()[0],'latest_decision_time':destination.execute("SELECT MAX(signal_candle_time) FROM runtime_events WHERE event_type='reference_setup_decision'").fetchone()[0]}
finally:
    destination.close()
    source.close()
result['sha256']=hashlib.sha256(open('$remoteDbLiteral','rb').read()).hexdigest()
account=pwd.getpwnam('ubuntu')
os.chown('$remoteDbLiteral',account.pw_uid,account.pw_gid)
os.chmod('$remoteDbLiteral',0o600)
print(json.dumps(result,separators=(',',':')))
"@
$remoteEncoded = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($remotePython))
$remoteCommand = "sudo -n python3 -c 'import base64;exec(base64.b64decode(`"$remoteEncoded`"))'"
$remoteMetadata = $null
$transferComplete = $false
try {
    $backupOutput = & ssh.exe @sshOptions "$user@$hostName" $remoteCommand
    if ($LASTEXITCODE -ne 0) { throw 'Remote SQLite backup failed.' }
    $remoteMetadata = (($backupOutput -join "`n") | ConvertFrom-Json)
    if ($remoteMetadata.integrity_check -ne 'ok') { throw 'Remote backup integrity check failed.' }

    $scpSource = "$user@$hostName`:$remotePath"
    & scp.exe @scpOptions $scpSource $OutputFile
    if ($LASTEXITCODE -ne 0) { throw 'Snapshot transfer failed.' }

    $localVerify = @'
import hashlib,json,sqlite3,sys
from pathlib import Path
path=Path(sys.argv[1]).resolve()
connection=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=10)
connection.execute('PRAGMA query_only=ON')
try:
    integrity=connection.execute('PRAGMA integrity_check').fetchone()[0]
    result={'integrity_check':integrity,'runtime_events':connection.execute('SELECT COUNT(*) FROM runtime_events').fetchone()[0],'candle_input_snapshots':connection.execute('SELECT COUNT(*) FROM candle_input_snapshots').fetchone()[0],'latest_candle_time':connection.execute('SELECT MAX(candle_time) FROM candle_input_snapshots').fetchone()[0],'latest_decision_time':connection.execute("SELECT MAX(signal_candle_time) FROM runtime_events WHERE event_type='reference_setup_decision'").fetchone()[0]}
finally:
    connection.close()
result['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
print(json.dumps(result,separators=(',',':')))
'@
    $localOutput = & $python -c $localVerify $OutputFile
    if ($LASTEXITCODE -ne 0) { throw 'Local SQLite verification failed.' }
    $localMetadata = ($localOutput -join "`n") | ConvertFrom-Json
    foreach ($field in @('sha256', 'integrity_check', 'runtime_events', 'candle_input_snapshots', 'latest_candle_time', 'latest_decision_time')) {
        if ($localMetadata.$field -ne $remoteMetadata.$field) { throw "Transferred snapshot verification mismatch: $field" }
    }
    $transferComplete = $true
    [pscustomobject]@{
        status = 'SNAPSHOT_PULLED_AND_VERIFIED'
        path = $OutputFile
        sha256 = $localMetadata.sha256
        integrity_check = $localMetadata.integrity_check
        runtime_events = $localMetadata.runtime_events
        candle_input_snapshots = $localMetadata.candle_input_snapshots
        latest_candle_time = $localMetadata.latest_candle_time
        latest_decision_time = $localMetadata.latest_decision_time
    } | ConvertTo-Json -Depth 4
}
finally {
    $cleanupPython = "import os; p='$remoteDbLiteral'; os.path.exists(p) and os.remove(p)"
    $cleanupEncoded = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($cleanupPython))
    $cleanupCommand = "python3 -c 'import base64;exec(base64.b64decode(`"$cleanupEncoded`"))'"
    & ssh.exe @sshOptions "$user@$hostName" $cleanupCommand *> $null
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Remote temporary snapshot cleanup did not complete.' }
    if (-not $transferComplete -and (Test-Path -LiteralPath $OutputFile)) {
        Remove-Item -LiteralPath $OutputFile -Force
    }
}
