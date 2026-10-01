param(
    [ValidateSet("1h", "5m", "both")]
    [string]$Timeframe = "both"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$logRoot = Join-Path $root "logs\shadow_paper"
$freezePath = Join-Path $root "config\pipeline_freeze.json"

if (-not (Test-Path -LiteralPath $freezePath)) {
    throw "Pipeline freeze manifest bulunamadı; shadow başlatılmadı: $freezePath"
}
if (Test-Path -LiteralPath $freezePath) {
    try {
        $freeze = Get-Content -LiteralPath $freezePath -Raw | ConvertFrom-Json
    } catch {
        throw "Pipeline freeze manifest okunamıyor; shadow başlatılmadı: $freezePath"
    }
    if ([string]$freeze.status -like "FROZEN_*" -or $freeze.allow_new_shadow_signals -ne $true) {
        throw ("Pipeline {0}; yeni shadow sinyali üretilemez. Önce debug acceptance gate'leri gerekir." -f $freeze.status)
    }
}

if (-not (Test-Path -LiteralPath $python)) {
    throw "Bundled Python bulunamadı: $python"
}

& $python (Join-Path $root "deploy\shadow_preflight_check.py")
if ($LASTEXITCODE -ne 0) {
    throw "Shadow preflight başarısız; process başlatılmadı."
}

New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$targets = if ($Timeframe -eq "both") {
    $registryPath = Join-Path $root "analysis\reports\shadow_paper_candidate_registry.json"
    if (-not (Test-Path -LiteralPath $registryPath)) { throw "Shadow registry bulunamadı: $registryPath" }
    $registry = Get-Content -LiteralPath $registryPath -Raw | ConvertFrom-Json
    @($registry.candidates |
        Where-Object { $_.status -in @("SHADOW_OBSERVATION_ALLOWED", "SHADOW_RUNNING") -and $_.timeframe -in @("1h", "5m") } |
        ForEach-Object { [string]$_.timeframe } |
        Sort-Object -Unique)
} else { @($Timeframe) }
if (-not $targets -or $targets.Count -eq 0) {
    throw "Registry'de çalıştırılabilir aktif timeframe yok. Bundle/profile onarılmalı."
}
$started = @()

foreach ($tf in $targets) {
    $stdout = Join-Path $logRoot ("shadow_{0}.out.log" -f $tf)
    $stderr = Join-Path $logRoot ("shadow_{0}.err.log" -f $tf)
    $args = @(
        (Join-Path $root "live_trading\live_botv2.py"),
        "--shadow-paper",
        "--timeframe",
        $tf
    )
    $proc = Start-Process `
        -FilePath $python `
        -ArgumentList $args `
        -WorkingDirectory $root `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -PassThru
    Set-Content -LiteralPath (Join-Path $logRoot ("shadow_{0}.pid" -f $tf)) -Value $proc.Id -Encoding ascii
    $started += [pscustomobject]@{ timeframe = $tf; pid = $proc.Id; stdout = $stdout; stderr = $stderr }
}

# A successful Start-Process only means that Windows created a child process;
# it does not mean the runtime survived exchange/Telegram/bootstrap checks.
# Wait briefly and fail visibly if a worker exits immediately, otherwise stale
# heartbeats make the dashboard claim that shadow is running.
Start-Sleep -Seconds 5
$failed = @()
foreach ($item in $started) {
    $heartbeatPath = Join-Path $root ("logs\runtime\shadow_paper_{0}\heartbeat.json" -f $item.timeframe)
    $proc = Get-Process -Id ([int]$item.pid) -ErrorAction SilentlyContinue
    $heartbeatStatus = $null
    if (Test-Path -LiteralPath $heartbeatPath) {
        try {
            $heartbeatStatus = [string]((Get-Content -LiteralPath $heartbeatPath -Raw | ConvertFrom-Json).status)
        } catch {
            $heartbeatStatus = "invalid_heartbeat"
        }
    }
    if (-not $proc -or $heartbeatStatus -in @("startup_error", "stopped")) {
        $failed += [pscustomobject]@{
            timeframe = $item.timeframe
            pid = $item.pid
            heartbeat = $heartbeatStatus
            stderr = $item.stderr
        }
    }
}
if ($failed.Count -gt 0) {
    foreach ($item in $started) {
        $proc = Get-Process -Id ([int]$item.pid) -ErrorAction SilentlyContinue
        if ($proc) { Stop-Process -Id ([int]$item.pid) -Force -ErrorAction SilentlyContinue }
    }
    $details = ($failed | ForEach-Object { "$($_.timeframe): heartbeat=$($_.heartbeat), stderr=$($_.stderr)" }) -join "; "
    throw "Shadow worker startup failed: $details"
}

$started | Format-Table -AutoSize
Write-Output "Shadow paper processleri başlatıldı; gerçek emir modu açılmadı."
