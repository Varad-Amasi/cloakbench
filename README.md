# CloakGuard

Local experimental image protection and matched evaluation. Conventional V1 processes images through a cached encoder. The learned and V2 methods are unavailable until their approved implementations and artifacts arrive. Visual similarity does not establish prevention of editing.

## Install on Windows

Use Python 3.13 (3.13.3 verified) with the Windows Python launcher, Node 24 and npm. From the repository root in PowerShell run the following commands. The setup script creates `.venv` (or uses an activated `$env:VIRTUAL_ENV`, `-PythonExe`, or `$env:CLOAKGUARD_PYTHON`), installs `torch==2.11.0`, `torchvision==0.26.0`, and `requirements-combined.txt`, and builds the React frontend. CPU is the default for a new environment; pass `-Wheel cu128` for CUDA 12.8 (verified on RTX 3050). Use separate environments when switching wheel families.

```powershell
.\scripts\setup.ps1 -Wheel cu128
$python = ".venv\Scripts\python.exe"   # or your active virtual environment's python.exe
& $python scripts/doctor.py
& $python -m pytest tests/unit -q
```

If dependencies are already installed (for example in an activated virtual environment), `.\scripts\setup.ps1 -SkipInstall` rebuilds the frontend and runs offline diagnostics. Legacy Python 3.12 V1 setup (`requirements-v1.txt`, `requirements-app.txt`, `torch==2.2.0`) is documented in [the V1 installation notes](docs/phase-1-2.md); [the installation guide](docs/installation.md) details all dependency files and DiffVax setup.

## Start the app

Review the pinned surrogate's terms in [the model repository](https://huggingface.co/stabilityai/sd-vae-ft-mse) before caching it. The following explicit setup step needs network access if the VAE is not already in the local Hugging Face cache. The app loads local weights only.

```powershell
& $python -c "import yaml; from ml.encoders import load_encoder; load_encoder(yaml.safe_load(open('configs/models.yaml',encoding='utf-8-sig'))['surrogate'],'cpu')"
.\scripts\start.ps1
```

Open [localhost](http://127.0.0.1:8000). Use one server process. Stop with Ctrl+C. The interface provides four workspaces—**Protect** (canonical upload, presets, Original/Protected/Compare/Difference inspection, download, and deletion), **Compression** (codec and resize analysis), **Research** (matched evaluation reports and synthetic pilot), and **Models** (readiness, GPU/worker diagnostics, and retention policy). A missing VAE leaves upload, deletion and reports available. Check the revision in `configs/models.yaml`, restore the cache and restart. Use `-Port 8001` if necessary. For the browser suite use `$env:BROWSER_CHANNEL="msedge"` on a machine with Edge, then `& $python -m pytest tests/browser_smoke.py tests/report_smoke.py -q`. For the opt-in Phase 6 release verification (formats, privacy, 5-run GPU stability, and restart recovery), run `& $python -m pytest tests/release_smoke.py -q -s`.

Only upload images you are authorized to use. The app strips metadata, scales the long edge to at most 256 pixels and stores canonical PNGs and jobs in `runtime/app.sqlite`. Use **Delete files** for each associated result. The worker removes terminal jobs older than 24 hours and unreferenced expired assets at startup and periodically. Deletion is logical. Keep the directory private and avoid sensitive images. Browser storage retains an asset ID. Downloaded files and offline research records have separate lifetimes.

## Evaluation and handoff

- [Development pilot](docs/phase-3-member-2.md) covers approved fixtures, baseline generation, cached editor setup and blinded rating. The Evaluation Lab can queue that fixed pilot only. Generate current baselines and cache the editor and AlexNet LPIPS before starting the server. The worker requires CUDA for editing. Do not run training concurrently.
- [Compression Lab](docs/phase-4-member-2.md) documents codec settings, per-method reports and measurements.
- [Dataset card](docs/dataset_card.md) covers local dataset build, split isolation and outstanding approval. Run `& $python -m scripts.phase5 build` once, then `& $python -m scripts.phase5 verify`.
- [Architecture and handoff](docs/integration.md) and [Learned model delivery specification](docs/model_handoff.md) cover model placement, checkpoint validation, run metadata, the final planner, release checks and limitations. No training command or downloadable learned model is supplied.
- [Final scoring proposal](docs/phase5-scoring.md) requires joint review before selection. Running `& $python -m evaluation.final` after dataset setup prints a planning manifest without editing held-out images.

Keep datasets, checkpoints, ratings, local runs and generated exports out of Git.
