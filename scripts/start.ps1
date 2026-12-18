param(
    [ValidateRange(1024,65535)][int]$Port=8000,
    [string]$PythonExe = ""
)
$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $python = $PythonExe
    if ([string]::IsNullOrWhiteSpace($python) -and $env:CLOAKGUARD_PYTHON) {
        $python = $env:CLOAKGUARD_PYTHON
    }
    if ([string]::IsNullOrWhiteSpace($python) -and $env:VIRTUAL_ENV) {
        $venvPython = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
        if (Test-Path $venvPython) { $python = $venvPython }
    }
    if ([string]::IsNullOrWhiteSpace($python)) {
        $python = ".venv\Scripts\python.exe"
    }
    if (!(Test-Path $python)) {
        throw "Python executable not found: $python (pass -PythonExe, activate a virtual environment, or run scripts/setup.ps1)"
    }
    $env:HF_HUB_OFFLINE="1"
    $env:USE_TF="0"
    & $python -m uvicorn backend.app:app --host 127.0.0.1 --port $Port --workers 1
    if ($LASTEXITCODE) { throw "Local app stopped with an error" }
} finally { Pop-Location }
