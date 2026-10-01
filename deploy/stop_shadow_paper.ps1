$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$logRoot = Join-Path $root "logs\shadow_paper"
$stopped = $false
foreach ($tf in @("1h", "5m")) {
    $pidPath = Join-Path $logRoot ("shadow_{0}.pid" -f $tf)
    if (-not (Test-Path -LiteralPath $pidPath)) { continue }
    $rawPid = (Get-Content -LiteralPath $pidPath -Raw).Trim()
    if ($rawPid -notmatch '^\d+$') { Remove-Item -LiteralPath $pidPath -Force; continue }
    $proc = Get-Process -Id ([int]$rawPid) -ErrorAction SilentlyContinue
    if ($proc) {
        Stop-Process -Id ([int]$rawPid) -Force
        Write-Output ("Durduruldu: {0} PID {1}" -f $tf, $rawPid)
        $stopped = $true
    }
    Remove-Item -LiteralPath $pidPath -Force
}
if (-not $stopped) {
    try {
        $matches = Get-CimInstance Win32_Process | Where-Object {
            $_.Name -match "python(\.exe)?$" -and $_.CommandLine -match "live_botv2\.py.*--shadow-paper"
        }
        foreach ($item in $matches) {
            Stop-Process -Id ([int]$item.ProcessId) -Force
            Write-Output ("Durduruldu: PID {0}" -f $item.ProcessId)
            $stopped = $true
        }
    } catch {
        # Process discovery may require an elevated PowerShell session.
    }
    if (-not $stopped) { Write-Output "Çalışan shadow paper process'i yok." }
}
