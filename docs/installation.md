
# CloakGuard Installation Guide

For the local V1 browser application, follow [the phase 1 and 2 setup](phase-1-2.md). This guide covers the separate DiffVax environment.

## 1. Tested environment

- Windows
- Python 3.13.3
- NVIDIA RTX 3050
- PyTorch 2.11.0+cu128
- Torchvision 0.26.0+cu128

## 2. Create virtual environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 3. Install PyTorch

```powershell
python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

## 4. Install project dependencies

```powershell
python -m pip install -r requirements-combined.txt
python -m pip install pytest==9.2.0
python -m pip check
```

Use requirements-combined.txt for integrated
backend and ML development.

Do not additionally install requirements-ml.txt,
as its pinned versions conflict.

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
