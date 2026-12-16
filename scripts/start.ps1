param([ValidateRange(1024,65535)][int]$Port=8000)
$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $env:HF_HUB_OFFLINE="1"
    $env:USE_TF="0"
    & .venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port $Port --workers 1
    if ($LASTEXITCODE) { throw "Local app stopped with an error" }
} finally { Pop-Location }
