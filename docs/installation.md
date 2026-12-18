
# CloakGuard Installation Guide

This guide covers the canonical Python 3.13.3 integrated application and ML environment. For the legacy Python 3.12 V1-only setup, see [the phase 1 and 2 notes](phase-1-2.md).

## 1. Verified environment

- Windows
- Python 3.13.3
- NVIDIA RTX 3050 6GB Laptop GPU (CPU-only wheel also supported via `-Wheel cpu`)
- PyTorch 2.11.0+cu128
- Torchvision 0.26.0+cu128
- Node 24 and npm

## 2. Canonical installation (scripted)

From the repository root in PowerShell:

```powershell
# Fresh .venv with CUDA 12.8 (or omit -Wheel cu128 for CPU):
.\scripts\setup.ps1 -Wheel cu128

# Or reuse an existing activated virtual environment:
# & "<venv>\Scripts\Activate.ps1"
# .\scripts\setup.ps1 -SkipInstall
```

`setup.ps1` validates that the selected interpreter matches the stack (`3.13` for `cpu`/`cu128`, `3.12` for legacy `cu118`) and will not replace an existing CUDA-enabled PyTorch installation unless `-Wheel` is explicitly passed.

## 3. Manual installation steps

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
# For CPU-only: --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-combined.txt
python -m pip check
npm.cmd ci --prefix frontend --ignore-scripts --no-audit --no-fund
npm.cmd run build --prefix frontend
```

## 4. Dependency files

- `requirements-combined.txt`: **Canonical** integrated backend, ML engine, `pytest==9.2.0`, and `playwright==1.66.0` pins for Python 3.13.3.
- `requirements-ml-engine.txt`: ML-engine-only subset of `requirements-combined.txt`.
- `requirements-v1.txt` and `requirements-app.txt`: **Legacy** Python 3.12 + PyTorch 2.2.0 V1 reference pins.
- `requirements-ml.txt`: **Legacy** backend/ML snapshot with conflicting pins (`numpy`, `huggingface_hub`, `pillow`, `opencv-python`). Do **not** install alongside `requirements-combined.txt`.

## 5. Model setup

Place the official DiffVax repository alongside
the Cloakbench_private repository.

Required DiffVax source revision:
77fe66a8e6d50223a929081ec0851d9a49153903

Required checkpoint location:
DiffVax/checkpoints/diffvax_trained.pth

Use the official pretrained checkpoint.
The engine verifies its SHA256 automatically.

## 6. Verify CUDA

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## 7. Run unit tests

```powershell
python -m pytest tests/unit -q
```

All collected tests should pass.

## 8. Integration

Refer to docs/ml_engine_integration.md
for the backend interface and output contract.

## 9. Original DiffVax verification status

- GPU inference: Passed
- Combined dependency installation: Passed
- Unit tests: 32 passed
- Backend integration: Pending
- Protection effectiveness: Unverified
- Compression robustness: Unverified

Installation was verified on the ML developer's
laptop. Other hardware configurations require
additional testing.
