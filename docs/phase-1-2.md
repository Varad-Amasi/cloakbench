# CloakGuard phases 1 and 2

This audit follows the revised plan dated 12 December 2026, section 7. The starting checkout at `b7ac1ae` contained the V1 reference, ML diagnostics and additional DiffVax work. It had no local application, API or job store. DiffVax experiments do not establish the performance of V1.

## Gate evidence on 15 December 2026

**P1.** Shared contracts and the original conventional engine are present on private main through merges #1 and #2. Neither PR had a recorded review submission. Joint agreement on the revised plan remains unconfirmed. The local API, application dependencies, SQLite queue and real device health check now exist. On this RTX 4050 Laptop GPU, the pinned VAE produced finite nonzero input gradients with frozen parameters and no parameter gradients. The 512 × 512 check took 1.199 seconds and reserved 4,022 MiB at peak. The primary editor result of 6.59 seconds comes from the plan's original hardware. The pinned secondary editor completed two 512 × 512 synthetic shape runs locally in 7.53 and 7.05 seconds at 2,276 MiB peak reserved VRAM. Its model configuration supplies no safety checker. This smoke command is restricted to a fixed geometric fixture. No cloaked images or user uploads were evaluated.

**P2.** The V1 output and tested interface gate passed. All 60 unit tests and 3 real Edge browser runs passed. Each preset completed upload, canonical preview, V1 processing, page reload, difference preview, byte-identical download, saved pixel validation and deletion. The low preset also ran at a 375-pixel viewport. TypeScript and the production Vite build passed.

The table records separate CUDA smoke runs on the same geometric fixture, resized from 512 × 512 to 256 × 256. The goals are PSNR ≥ 35 dB, SSIM ≥ 0.95 and AlexNet LPIPS ≤ 0.05.

| Preset | Max channel change | PSNR (dB) | SSIM | LPIPS | Time (s) |
|---|---:|---:|---:|---:|---:|
| Low | 2/255 | 43.7601 | 0.9594 | 0.0444 | 1.445 |
| Standard | 4/255 | 38.0108 | 0.8655 | 0.1470 | 2.363 |
| High | 8/255 | 32.4053 | 0.6481 | 0.3101 | 3.228 |

All three met their pixel bounds. Only low met all three quality goals on this fixture. The standard baseline and preset configuration remain unchanged. Broader quality testing and controlled editing experiments are still needed. These measurements do not establish editing resistance.

The verification environment used Python 3.12.8 with system PyTorch 2.2.0+cu118 and torchvision 0.17.0+cu118 inherited by a project virtual environment. NumPy 1.26.4 and the missing ML and API packages were installed locally. The clean installation commands below are a separate setup path. A fresh machine install was not tested.

## Run locally

Use Python 3.12 and Node 24 from the repository root. These PowerShell commands set up a new environment. Skip creation and installation if the environment is already prepared. The V1 dependencies are separate from the original ML snapshots.

```powershell
py -3.12 -m venv .venv
$python = ".venv\Scripts\python.exe"
& $python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
& $python -m pip install -r requirements-v1.txt -r requirements-app.txt
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
& $python -m pytest tests/unit -q
```

For CPU tests substitute the PyTorch `cpu` index for `cu118`. The unit tests use synthetic inputs and require no pretrained weights. The executable GPU smoke commands below require CUDA. The app selects CPU when CUDA is absent.

Download the pinned VAE once with the following command. Only model setup needs network access. Review the model terms before use. No weights ship with the repository.

```powershell
& $python -c "import yaml; from ml.encoders import load_encoder; load_encoder(yaml.safe_load(open('configs/models.yaml', encoding='utf-8-sig'))['surrogate'], 'cpu')"
& $python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [the local workspace](http://127.0.0.1:8000). The server serves the built React app. Restart after the first build or after restoring missing model files. The worker loads only cached weights. Use a single local process and avoid concurrent GPU training. Stop the server with Ctrl+C.

## Interface and retention

- `GET /api/health` shows the worker, device and encoder readiness. A missing model leaves upload and deletion available.
- `POST /api/assets` accepts multipart field `file` with a still PNG, JPEG or WebP up to 10 MiB and 16 million pixels. The server corrects orientation, converts embedded color profiles to sRGB, composites transparency on white and strips metadata. The canonical RGB long edge is at most 256 pixels. Source dimensions follow orientation correction.
- `POST /api/jobs/protect` accepts `{"asset_id":"…","method":"conventional","preset":"standard"}`. Allowed presets are low, standard and high. Poll the returned job ID at `GET /api/jobs/{id}`. Progress comes from real iterations. A failed job exposes an error code. Interrupted jobs fail on restart and queued jobs resume.
- `GET /api/artifacts/{id}` accepts an asset ID for the canonical preview or a successful job ID for its PNG. SQLite stores PNG bytes under opaque IDs. The worker rereads the saved bytes, checks dimensions and the actual channel bound, then commits the result with metrics in the same transaction. SSIM is unavailable for dimensions below seven pixels. LPIPS is measured separately by the diagnostic command.
- `DELETE /api/jobs/{id}` removes a terminal result. `DELETE /api/assets/{id}` removes an unreferenced input. The browser's Delete files button performs both in order. Records live in ignored `runtime/app.sqlite`. On startup and at 15-minute intervals between jobs, cleanup removes terminal jobs older than 24 hours and unreferenced assets older than 24 hours. The browser remembers only the latest asset ID and reloads metadata and linked job IDs from `GET /api/assets/{id}`. When more than one job references an image, review and delete each job separately. Use only authorized, non-sensitive images.
- The proposed model registry, compression, evaluation and reporting routes belong to later milestones. No editor accepts user uploads. No change to the shared method identifiers or positional ML contracts is required.

## Reproduce the evidence

```powershell
& $python -m ml.encoder_smoke
& $python -m ml.cloak_smoke
& $python -m ml.quality_smoke
& $python -m ml.cloak_smoke --preset low
& $python -m ml.quality_smoke --preset low
& $python -m ml.cloak_smoke --preset high
& $python -m ml.quality_smoke --preset high
& $python -m ml.editor_smoke --secondary
$env:BROWSER_CHANNEL = "msedge"
& $python -m pytest tests/browser_smoke.py -q -s
```

Quality diagnostics download AlexNet on first use. The editor command downloads its own pinned model and uses only a predefined synthetic shape. Omit `--secondary` for the primary editor. Keep editor runs separate from live application jobs. The browser test uses a temporary database, the cached VAE and a real browser. On systems without Edge, install Chromium through `python -m playwright install chromium` and leave `BROWSER_CHANNEL` unset.
