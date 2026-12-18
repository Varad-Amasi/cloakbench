# CloakGuard Learned Model (C5) Delivery Specification

This specification defines the handoff contract for integrating an independently trained learned protection model (`C5`) into CloakGuard. No specific neural architecture is assumed; the model is integrated through an explicit Python adapter registered in application code and validated by [backend/registry.py](../backend/registry.py).

## 1. Required Architecture Source Files
- Supply clean, self-contained Python module(s) defining the model architecture and an adapter class/object exposing:
  - `weights_sha256` (lowercase 64-hex SHA-256 of `model.safetensors`)
  - `config_digest` (lowercase 64-hex SHA-256 of the training/inference config)
  - `dataset_sha256` (required: lowercase 64-hex SHA-256 of the training dataset manifest, kept separate from the `configs/phase5-lock.json` evaluation dataset)
  - `preset` (`"low"`, `"standard"`, or `"high"`)
  - `shapes` (`dict[str, list[int]]` matching all inference tensor names and shapes)
  - `load(tensors, metadata)` returning a callable `predict(canonical, preset, progress)`
- Do not include training loops, optimizer state, or `pickle` / `torch.load` deserialization in the inference adapter.

## 2. Inference Weights Format
- File: `checkpoints/selected/model.safetensors`
- Inference tensors only (`safetensors` format; pickle files are unsupported and rejected).
- Every tensor must be non-empty, finite (`torch.isfinite`), and match `tensors` in `checkpoint_manifest.json` in exact name and shape.

## 3. Required Checkpoint Metadata
- File: `checkpoints/selected/checkpoint_manifest.json`
- Required JSON fields (`schema_version: 1`):
  - `run_id`, `checkpoint_id`, `architecture` (alphanumeric/`_.-`, max 96 chars)
  - `state`: `"selected"` (for local testing) or `"frozen"` (required for final study)
  - `preset`: `"low"`, `"standard"`, or `"high"`
  - `max_long_edge`: `256`
  - `dataset_sha256`, `config_digest`, `weights_sha256` (non-zero 64-hex lowercase SHA-256)
  - `tensors`: mapping of tensor names to integer dimension lists

## 4. Training History and Validation Summary
- `checkpoints/selected/training_summary.json`:
  - Matching `run_id`, `architecture`, `dataset_sha256`, `config_digest`
  - `best_checkpoint` matching `checkpoint_id`, and `last_checkpoint` (may match `best_checkpoint` when the final checkpoint was selected using `validation` or `development`)
  - `selection_split`: `"validation"` or `"development"`
  - `steps` (positive integer) and `stop_reason`
- `checkpoints/selected/training_history.csv`:
  - Header `step,train_loss,validation_loss`
  - Strictly increasing integer `step` values ending at `steps`, with finite numeric losses.

## 5. Input Dimensions, Channels, and Normalization
- `predict(canonical, preset, progress)` receives a `CanonicalImage` (`ml/contracts.py`):
  - `canonical.image`: `PIL.Image.Image` in `"RGB"` mode, sRGB color space, alpha composited on white, EXIF-transposed, metadata stripped, long edge `<= 256` px.
  - Any internal tensor conversion, normalization (e.g., `[0, 1]` or `[-1, 1]`), or padding (e.g., to multiples of 8) must be handled inside the adapter and cropped back to `canonical.image.size`.

## 6. Output Format and Supported Presets
- `predict` must call `progress("inference", ...)` and return `ProtectionResult` (`ml/contracts.py`):
  - `image`: `PIL.Image.Image` in `"RGB"` mode with exact size `canonical.image.size`
  - `method`: `"learned"`
  - `preset`: the passed `ProtectionPreset`
  - `model_revision`: equal to `weights_sha256`
  - `config_digest`: equal to `checkpoint_manifest.json` `config_digest`
  - `elapsed_seconds`: finite non-negative float
  - `device`: actual execution device (`"cuda"` or `"cpu"`)
  - `max_pixel_change`: integer satisfying `0 < max_pixel_change <= preset.max_pixel_change`
  - `status`: `"succeeded"`
- `backend/images.py` re-reads the saved PNG and verifies geometry and `0 < peak <= preset.max_pixel_change` before marking the job succeeded.

## 7. Device and Precision Requirements
- Target runtime: Python `3.13.3`, PyTorch `2.11.0+cu128`, RTX 3050 (`6 GiB` VRAM) with CPU fallback when CUDA is unavailable.
- Inference runs on a single serialized worker thread; avoid multi-GB peak allocations and release intermediate tensors.
- State the required dtype (`float32` / `float16` / `bfloat16`) in the adapter and `config_digest`.

## 8. Dataset Provenance and Usage Permissions
- Record the exact `dataset_sha256` of the training dataset, split isolation from the `configs/phase5-lock.json` held-out `locked_test` split, and licensing/usage permissions for all training data and any pretrained backbone weights.
- Training dataset provenance (`dataset_sha256`) is tracked independently from the synthetic evaluation dataset (`configs/phase5-lock.json`).

## 9. Known Limitations
- Document architecture-specific failure modes, input aspect-ratio or size sensitivities, compression robustness, and quality trade-offs (PSNR / SSIM / LPIPS).
- Successful processing does not imply verified deepfake prevention; `protection_verified` remains `false` until evaluated in the blinded matched study.

## 10. Integration Instructions
1. Place `checkpoint_manifest.json`, `model.safetensors`, `training_summary.json`, and `training_history.csv` under `checkpoints/selected/` (gitignored).
2. Register the approved adapter in `create_app(adapters={architecture: Adapter})` (distinct from any `v2=` compression-aware registration).
3. Run `python scripts/doctor.py`, `python -m pytest tests/unit -q`, and verify `GET /api/models` reports `learned.ready == true` without affecting `conventional` V1 or `compression_aware` V2.
