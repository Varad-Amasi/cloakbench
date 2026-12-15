# CloakGuard synthetic-v1

**Status** — Local Phase 5 candidate. Member 1 must sign off on the sources and split policy before training. Both members must approve the [scoring protocol](phase5-scoring.md) before checkpoint selection. No training, checkpoint selection or held-out editing was performed during preparation.

## Inventory and purpose

| Split | Images | RGB size | Scene families |
|---|---:|---|---|
| Training | 200 | 256 × 256 | Tiles, hills, shelves, flowers, ribbons |
| Validation | 40 | 256 × 256 | Orbits, pennants |
| Development | 4 | 512 × 512 | Original disk and block scenes from Phase 3 |
| Locked test | 12 | 256 × 256 | Central object on a pedestal |
| Automated fixtures | 4 | 256 × 256 | Checkerboards |

The first 32 training IDs form the pilot. Their membership is recorded explicitly and they count only once in the 256-image inventory. There are 10 layout families, including only one locked-test family. Many images vary colour and geometry within one template. Split-specific layouts can induce distribution shift. The images offer limited texture and photographic realism. These counts cannot establish independent scene diversity or generalization to photographs.

## Sources and usage

[scripts/scenes.py](../scripts/scenes.py) draws procedural non-person scenes. Training seeds start at 51000, validation at 51200, locked test at 51244 and fixtures at 51256. Each split reserves a separate seed range for additions so expanding training preserves existing held-out scenes. Check the locked split digest against the prior lock before accepting any amendment.

[ml/generate_dev_dataset.py](../ml/generate_dev_dataset.py) recreates the development fixtures with seed 42 in a separate process using temporary storage. Their decoded hashes must match the Phase 3 allowlist. No uploads, external image collections, pretrained weights or network services are used. The project-generated label records origin. No external license grant or team sign-off is asserted. Keep the images local pending permission review. Do not redistribute them.

## Build and verify

Use the project's Python 3.12 environment. The measured build used Pillow 12.3.0, NumPy 1.26.4 and SciPy 1.15.3. Run from the repository root.

```powershell
# On a fresh checkout only
.venv\Scripts\python.exe -m scripts.phase5 build
# On any existing installation
.venv\Scripts\python.exe -m scripts.phase5 verify
```

The builder publishes under the ignored directory `data/synthetic-v1/` only after the audit and comparison with the [version lock](../configs/phase5-lock.json). It refuses to overwrite an existing dataset. A clean rebuild matched the lock on the same machine. Different codec builds can encode identical pixels differently. Investigate a mismatch before adopting any new version.

The full manifest records source family, generator and settings, usage status, paths, dimensions, encoded SHA-256 and decoded SHA-256 over big-endian width and height followed by RGB bytes. Its SHA-256 is `95d00c64029cf94616868b436bcc90d304e6f22f2c6d75c97dc9854b45426492`. The lock also records each split digest. PNGs occupy 1,484,378 bytes. The complete package occupies 1,662,046 bytes of the 64 MiB budget, excluding filesystem overhead.

## Overlap report

Verification rejects extra files, missing files, symbolic links, and discrepancies with the locked byte count or budget. Keep notes and derived artifacts outside the version directory. The loader checks the split digests before yielding samples.

On 15 December 2026, all 12,912 cross-split pairs were screened. There were zero shared family IDs, zero exact decoded duplicates and zero near-match flags. The per-build results are in `overlap.json`. Near matches trigger on either a Hamming distance of at most four for the median-thresholded 63 low-frequency grayscale DCT coefficients excluding DC, or RGB RMS at most six on 32 × 32 Lanczos thumbnails. This heuristic can miss crops, rotations and semantic similarities. It does not assess within-family independence.

## Member 1 handoff

```python
import json
from scripts.phase5 import ROOT, batches

lock = json.loads((ROOT / "configs/phase5-lock.json").read_bytes())
root = ROOT / "data" / lock["version"]
for ids, rgb in batches(root, "validation", lock, 16):
    print(len(ids), rgb.shape, rgb.dtype)
```

The loader accepts only `pilot`, `train` and `validation`. It checks the frozen manifest and protocol before reading the selected images. It verifies the bytes it decodes. The full audit reads every split separately for governance. Keep the repository lock as the trusted reference. Local users with filesystem permissions can still read the files directly.

At batch size 16, the pilot produced two batches, training 13 and validation three. The last eight examples in training and validation are retained. Arrays carry raw unsigned RGB bytes in batch, height, width, channel order. Member 1 owns the model tensor layout, normalization, sampling and reference pairing.

For amendments, retain the previous lock and data, increment the [policy version](../configs/phase5.json), generate a candidate in a new directory with `scripts.phase5.build`, and review the returned lock and overlap report before publishing the new lock. Preserve the locked IDs and protocol through selection. After seeing final outcomes, use a new independent held-out set for any subsequent evaluation.
