param([ValidateSet("cpu","cu118")][string]$Wheel = "cpu", [switch]$SkipInstall)
$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $python = ".venv\Scripts\python.exe"
    if (!(Test-Path $python)) {
        if ($SkipInstall) { throw "Missing .venv" }
        py -3.12 -m venv .venv
        if ($LASTEXITCODE) { throw "Python 3.12 environment creation failed" }
    }
    if (!$SkipInstall) {
        & $python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url "https://download.pytorch.org/whl/$Wheel"
        if ($LASTEXITCODE) { throw "Torch install failed" }
        & $python -m pip install -r requirements-v1.txt -r requirements-app.txt
        if ($LASTEXITCODE) { throw "Dependency install failed" }
        npm.cmd ci --prefix frontend --ignore-scripts --no-audit --no-fund
        if ($LASTEXITCODE) { throw "Frontend installation failed" }
    }
    npm.cmd run build --prefix frontend
    if ($LASTEXITCODE) { throw "Frontend build failed" }
    & $python scripts/doctor.py
    if ($LASTEXITCODE) { throw "Environment check failed" }
} finally { Pop-Location }
