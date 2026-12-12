
# Conventional Cloak — Initial Development Baseline

## Configuration

- Algorithm: conventional-v1
- Surrogate: stabilityai/sd-vae-ft-mse
- Resolution: 256 x 256
- Precision: FP32
- Device: NVIDIA RTX 3050 6GB
- Preset: standard
- Maximum pixel change: 4/255
- Iterations: 20
- Fidelity weight: 10.0
- Seed: 42

## Measured Results

| Metric | Result | Target | Status |
|---|---:|---:|---|
| Maximum pixel change | 4 | <= 4 | Pass |
| PSNR | 38.0416 dB | >= 35 | Pass |
| SSIM | 0.8661 | >= 0.95 | Below target |
| LPIPS AlexNet | 0.1456 | <= 0.05 | Above target |
| Latent MSE | 28.6392 | Diagnostic | Measured |
| Runtime | 3.2803 s | <= 60 s | Pass |
| Peak allocated VRAM | 1126.47 MiB | - | Measured |
| Peak reserved VRAM | 1286 MiB | - | Measured |

## Additional Diagnostics

- Mean absolute pixel change: 2.9547
- Changed RGB channel percentage: 95.0068%
- Background patch SSIM: 0.8606
- Identical-image LPIPS: 0.0

## Engineering Verification

- Actual pretrained encoder execution successful.
- Model parameters remain frozen.
- Saved PNG satisfies the configured pixel bound.
- Output dimensions and RGB format preserved.
- All six CPU unit tests passed.

## Limitations

- Only one synthetic geometric fixture evaluated.
- SSIM and LPIPS quality targets were not achieved.
- Actual editing resistance remains unverified.
- Compression robustness remains unevaluated.
- Cross-model transferability remains unevaluated.
- This configuration is provisional, not the final
  frozen research configuration.

## Reproduction

python -m ml.cloak_smoke

python -m ml.quality_smoke

python -m pytest tests/unit/test_cloak.py -v
