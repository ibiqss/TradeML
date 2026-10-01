param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    Write-Host "Installing research-only validation dependencies from requirements-validation.txt"
    & $Python -m pip install -r requirements-validation.txt
    if ($LASTEXITCODE -ne 0) {
        throw "Validation dependency installation failed with exit code $LASTEXITCODE"
    }
    & $Python tools\validation_environment.py
    if ($LASTEXITCODE -ne 0) {
        throw "Validation environment is still incomplete"
    }
} finally {
    Pop-Location
}
