[CmdletBinding()]
param([switch]$Apply)

$ErrorActionPreference = "Stop"
$root = [System.IO.Path]::GetFullPath((Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)))
$cacheNames = @("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".test_artifacts")
$targets = @(Get-ChildItem -LiteralPath $root -Recurse -Force -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -in $cacheNames })

if (-not $Apply) {
    Write-Output "Dry run. Cache directories that would be removed:"
    $targets | ForEach-Object { Write-Output (" - " + $_.FullName) }
    Write-Output "Run with -Apply to remove only these generated cache directories."
    exit 0
}

$removed = 0
$blocked = @()
foreach ($target in $targets) {
    try {
        Remove-Item -LiteralPath $target.FullName -Recurse -Force -ErrorAction Stop
        $removed++
    } catch {
        $blocked += [pscustomobject]@{ Path = $target.FullName; Error = $_.Exception.Message }
    }
}

Write-Output ("Removed cache directories: " + $removed)
if ($blocked.Count -gt 0) {
    Write-Warning ("Could not remove " + $blocked.Count + " protected/locked cache directory(ies).")
    $blocked | Format-Table -AutoSize
    exit 2
}
