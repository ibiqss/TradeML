param(
    [Parameter(Mandatory=$true)]
    [string]$BundlePath
)

$ErrorActionPreference = "Stop"
$root = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot)).TrimEnd('\')
$python = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

function Resolve-WithinProjectRoot([string]$candidate) {
    if (-not [IO.Path]::IsPathRooted($candidate)) {
        $candidate = Join-Path $root $candidate
    }
    $resolved = [IO.Path]::GetFullPath($candidate)
    $prefix = $root + [IO.Path]::DirectorySeparatorChar
    if ($resolved -ne $root -and -not $resolved.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Shadow bundle yolu proje kökü dışına çıkamaz: $candidate"
    }
    return $resolved
}

$BundlePath = Resolve-WithinProjectRoot $BundlePath
if (-not (Test-Path -LiteralPath $BundlePath)) {
    throw "Shadow bundle bulunamadı: $BundlePath"
}

# The orchestrator updates this pointer atomically. Resolve it to the actual
# immutable bundle before preflight and runtime startup; the runtime must never
# receive the pointer JSON as if it were a bundle.
$pointer = Get-Content -LiteralPath $BundlePath -Raw | ConvertFrom-Json
if ($null -ne $pointer.bundle_path -and $null -eq $pointer.schema_version) {
    $resolved = Resolve-WithinProjectRoot ([string]$pointer.bundle_path)
    if (-not (Test-Path -LiteralPath $resolved)) {
        throw "Latest shadow bundle pointer hedefi bulunamadı: $resolved"
    }
    $BundlePath = $resolved
}

& $python (Join-Path $root "deploy\shadow_preflight_check.py") --bundle $BundlePath
if ($LASTEXITCODE -ne 0) {
    throw "Shadow preflight başarısız; bundle başlatılmadı."
}

& $python (Join-Path $root "live_trading\live_botv2.py") --shadow-paper --shadow-bundle $BundlePath
