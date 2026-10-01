param(
    [string]$WindowStartUtc = '2026-09-08T17:00:00Z',
    [string]$WindowEndUtc = '',
    [string]$OutputPrefix = ''
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$inputRoot = [System.IO.Path]::GetFullPath((Join-Path $repoRoot 'analysis\input'))
$keyPath = 'C:\Users\ibiş\Desktop\SSH\tradebot-shadow-20260907'
$hostName = '129.159.25.138'
$port = '48222'
$user = 'ubuntu'
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'

if (-not $WindowEndUtc) {
    $WindowEndUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:00:00Z')
}
$start = [DateTimeOffset]::Parse($WindowStartUtc).ToUniversalTime()
$end = [DateTimeOffset]::Parse($WindowEndUtc).ToUniversalTime()
if ($start -ge $end) { throw 'WindowStartUtc must precede WindowEndUtc.' }
$startIso = $start.ToString('yyyy-MM-ddTHH:mm:ss.fffzzz')
$endIso = $end.ToString('yyyy-MM-ddTHH:mm:ss.fffzzz')
if (-not $OutputPrefix) {
    $OutputPrefix = 'server_compare_' + (Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmssZ')
}
if ($OutputPrefix -notmatch '^[A-Za-z0-9_-]{1,80}$') { throw 'OutputPrefix may contain only letters, digits, underscore and hyphen.' }
if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf)) { throw 'The configured SSH key is unavailable.' }
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Project virtualenv Python is unavailable.' }

$runtimeOutput = Join-Path $inputRoot ($OutputPrefix + '_runtime.sqlite3')
$marketOutput = Join-Path $inputRoot ($OutputPrefix + '_market_flow.sqlite3')
$payloadOutput = Join-Path $inputRoot ($OutputPrefix + '_server_evidence.json')
foreach ($path in @($runtimeOutput, $marketOutput, $payloadOutput)) {
    if (Test-Path -LiteralPath $path) { throw "Refusing to overwrite existing file: $path" }
}

$sshOptions = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', '-p', $port, '-i', $keyPath)
$startLiteral = $startIso.Replace("'", "''")
$endLiteral = $endIso.Replace("'", "''")
$remotePython = @'
import base64,datetime,gzip,json,signal,sqlite3,sys
base='/var/lib/tradebot/reference-shadow'
start=datetime.datetime.fromisoformat('__START__')
end=datetime.datetime.fromisoformat('__END__')
signal.alarm(120)
runtime=sqlite3.connect('file:'+base+'/worker/runtime.sqlite3?mode=ro',uri=True,timeout=10)
market=sqlite3.connect('file:'+base+'/market.sqlite3?mode=ro',uri=True,timeout=10)
runtime.execute('PRAGMA query_only=ON')
market.execute('PRAGMA query_only=ON')
runtime.execute('BEGIN')
market.execute('BEGIN')
start_event=(start-datetime.timedelta(hours=12)).isoformat(timespec='milliseconds')
end_event=(end+datetime.timedelta(hours=12)).isoformat(timespec='milliseconds')
event_types=('reference_setup_decision','reference_recovered_decision','research_paper_signal_queued','research_paper_entry','research_paper_exit')
placeholders=','.join('?' for _ in event_types)
event_cursor=runtime.execute('SELECT event_id,event_type,event_time,ingested_at,monotonic_sequence,lifecycle_key,candidate_version,payload_json FROM runtime_events WHERE event_time>=? AND event_time<=? AND event_type IN ('+placeholders+') ORDER BY monotonic_sequence,event_time,event_id',(start_event,end_event,*event_types))
events=[list(row) for row in event_cursor]
flow_start=(start-datetime.timedelta(hours=48)).isoformat(timespec='milliseconds')
flow_cursor=market.execute("SELECT kind,symbol,event_time,first_received_at,payload FROM market_evidence WHERE kind='flow_1h' AND event_time>=? AND event_time<? ORDER BY symbol,event_time",(flow_start,end.isoformat(timespec='milliseconds')))
flows=[list(row) for row in flow_cursor]
by_symbol={}
for symbol in ('BTCUSDT','ETHUSDT','SOLUSDT'):
    times=[row[2] for row in flows if row[1]==symbol]
    by_symbol[symbol]={'rows':len(times),'start':min(times) if times else None,'end':max(times) if times else None}
server_time=datetime.datetime.now(datetime.timezone.utc).isoformat()
payload={'schema_version':'reference_comparison_event_flow_export_v1','server_snapshot_at':server_time,'window':{'start':start.isoformat(),'end_exclusive':end.isoformat()},'event_types':list(event_types),'events':events,'flow_1h':flows,'flow_by_symbol':by_symbol}
runtime.close()
market.close()
raw=json.dumps(payload,separators=(',',':'),ensure_ascii=False).encode('utf-8')
encoded=base64.b64encode(gzip.compress(raw,compresslevel=6)).decode('ascii')
print('PAYLOAD:'+encoded)
'@
$remotePython = $remotePython.Replace('__START__', $startLiteral).Replace('__END__', $endLiteral)
$remoteEncoded = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($remotePython))
$remoteCommand = "sudo -n python3 -c 'import base64;exec(base64.b64decode(`"$remoteEncoded`"))'"
$localComplete = $false
try {
    $remoteOutput = & ssh.exe @sshOptions "$user@$hostName" $remoteCommand
    if ($LASTEXITCODE -ne 0) { throw 'Read-only comparison evidence query failed on the server.' }
    $payloadLine = @($remoteOutput | Where-Object { $_ -like 'PAYLOAD:*' } | Select-Object -Last 1)
    if ($payloadLine.Count -ne 1) { throw 'Server did not return the expected compressed evidence payload.' }
    $compressed = [Convert]::FromBase64String(([string]$payloadLine[0]).Substring(8))
    $memory = [System.IO.MemoryStream]::new($compressed)
    $gzip = [System.IO.Compression.GZipStream]::new($memory, [System.IO.Compression.CompressionMode]::Decompress)
    $reader = [System.IO.StreamReader]::new($gzip, [System.Text.Encoding]::UTF8)
    try { $json = $reader.ReadToEnd() }
    finally { $reader.Dispose(); $gzip.Dispose(); $memory.Dispose() }
    [System.IO.File]::WriteAllText($payloadOutput, $json, [System.Text.UTF8Encoding]::new($false))

    $localBuild = @'
import hashlib,json,sqlite3,sys
from pathlib import Path
source=Path(sys.argv[1])
runtime_path=Path(sys.argv[2])
market_path=Path(sys.argv[3])
payload=json.loads(source.read_text(encoding='utf-8'))
if payload.get('schema_version')!='reference_comparison_event_flow_export_v1': raise ValueError('unexpected server evidence schema')
runtime=sqlite3.connect(runtime_path)
runtime.execute('CREATE TABLE runtime_events (event_id TEXT,event_type TEXT,event_time TEXT,ingested_at TEXT,monotonic_sequence INTEGER,lifecycle_key TEXT,candidate_version TEXT,payload_json TEXT)')
runtime.executemany('INSERT INTO runtime_events VALUES (?,?,?,?,?,?,?,?)',payload['events'])
runtime.commit()
runtime_check=runtime.execute('PRAGMA integrity_check').fetchone()[0]
runtime.close()
market=sqlite3.connect(market_path)
market.execute('CREATE TABLE market_evidence (kind TEXT,symbol TEXT,event_time TEXT,first_received_at TEXT,payload TEXT)')
market.executemany('INSERT INTO market_evidence VALUES (?,?,?,?,?)',payload['flow_1h'])
market.commit()
market_check=market.execute('PRAGMA integrity_check').fetchone()[0]
market.close()
if runtime_check!='ok' or market_check!='ok': raise RuntimeError('local comparison database integrity failure')
print(json.dumps({'schema_version':payload['schema_version'],'server_snapshot_at':payload['server_snapshot_at'],'window':payload['window'],'events':len(payload['events']),'event_types':payload['event_types'],'runtime_integrity':runtime_check,'runtime_sha256':hashlib.sha256(runtime_path.read_bytes()).hexdigest(),'flow_rows':len(payload['flow_1h']),'flow_by_symbol':payload['flow_by_symbol'],'market_integrity':market_check,'market_sha256':hashlib.sha256(market_path.read_bytes()).hexdigest(),'evidence_json_sha256':hashlib.sha256(source.read_bytes()).hexdigest()},separators=(',',':')))
'@
    $localOutput = & $python -c $localBuild $payloadOutput $runtimeOutput $marketOutput
    if ($LASTEXITCODE -ne 0) { throw 'Local comparison evidence database build/verification failed.' }
    $metadata = ($localOutput -join "`n") | ConvertFrom-Json
    $localComplete = $true
    $metadata | ConvertTo-Json -Depth 6
}
finally {
    if (-not $localComplete) {
        foreach ($path in @($runtimeOutput, $marketOutput, $payloadOutput)) {
            if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
        }
    }
}
