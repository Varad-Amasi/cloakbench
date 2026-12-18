param(
    [ValidateSet("cpu","cu128","cu118")][string]$Wheel = "cpu",
    [string]$PythonExe = "",
    [switch]$SkipInstall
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
        if (!(Test-Path $python)) {
            if ($SkipInstall) { throw "Missing .venv (or pass -PythonExe / activate a virtual environment)" }
            $pyMinor = if ($Wheel -eq "cu118") { "-3.12" } else { "-3.13" }
            py $pyMinor -m venv .venv
            if ($LASTEXITCODE) { throw "Python $pyMinor environment creation failed" }
        }
    } elseif (!(Test-Path $python)) {
        throw "Python executable not found: $python"
    }

    $expectedPy = if ($Wheel -eq "cu118") { "3.12" } else { "3.13" }
    $actualPy = (& $python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null).Trim()
    if ($LASTEXITCODE -or $actualPy -ne $expectedPy) {
        throw "Python $expectedPy is required for -Wheel $Wheel, but found '$actualPy' at $python"
    }

    if (!$SkipInstall) {
        $existingTorch = (& $python -c "from importlib.metadata import version; print(version('torch'))" 2>$null)
        if ($LASTEXITCODE -eq 0 -and $existingTorch -match "\+cu" -and !$PSBoundParameters.ContainsKey("Wheel")) {
            throw "Existing CUDA-enabled PyTorch ($existingTorch) detected. Pass -Wheel cu128 (or -Wheel cpu to replace it, or -SkipInstall to preserve it)."
        }
        if ($Wheel -eq "cu118") {
            & $python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url "https://download.pytorch.org/whl/cu118"
            if ($LASTEXITCODE) { throw "Torch install failed" }
            & $python -m pip install -r requirements-v1.txt -r requirements-app.txt
        } else {
            & $python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url "https://download.pytorch.org/whl/$Wheel"
            if ($LASTEXITCODE) { throw "Torch install failed" }
            & $python -m pip install -r requirements-combined.txt
        }
        if ($LASTEXITCODE) { throw "Dependency install failed" }
        & $python -m pip check
        if ($LASTEXITCODE) { throw "Dependency consistency check failed" }
        npm.cmd ci --prefix frontend --ignore-scripts --no-audit --no-fund
        if ($LASTEXITCODE) { throw "Frontend installation failed" }
    }
    npm.cmd run build --prefix frontend
    if ($LASTEXITCODE) { throw "Frontend build failed" }
    & $python scripts/doctor.py
    if ($LASTEXITCODE) { throw "Environment check failed" }
} finally { Pop-Location }
