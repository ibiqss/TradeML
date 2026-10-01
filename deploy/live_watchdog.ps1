param(
    [string]$RuntimeDir = "logs/runtime",
    [int]$MaxAgeSeconds = 120
)

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$heartbeat = Join-Path $root $RuntimeDir "heartbeat.json"
if (-not (Test-Path -LiteralPath $heartbeat)) {
    Write-Error "Heartbeat missing: $heartbeat"
    exit 2
}

try {
    $state = Get-Content -LiteralPath $heartbeat -Raw | ConvertFrom-Json
    $updated = [DateTimeOffset]::Parse([string]$state.updated_at)
    $age = ([DateTimeOffset]::UtcNow - $updated).TotalSeconds
    if ($age -gt $MaxAgeSeconds) {
        Write-Error ("Heartbeat stale: {0:N0}s old" -f $age)
        exit 3
    }
    if ([string]$state.status -ne "running") {
        Write-Error "Bot heartbeat status is not running"
        exit 4
    }
    Write-Output ("OK | pid={0} environment={1} strategy={2} age={3:N0}s" -f $state.pid, $state.environment, $state.strategy, $age)
    exit 0
} catch {
    Write-Error "Heartbeat parse failed: $($_.Exception.Message)"
    exit 5
}
