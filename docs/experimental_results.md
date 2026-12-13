
# CloakGuard Experimental Results

## 1. ML Engine

- Core model: Pretrained DiffVax
- Parameters: 9,163,395
- Automatic and manual masking implemented
- CUDA inference verified
- Unit tests: 32/32 passed
- Combined dependency environment verified

## 2. Automatic Segmentation

- Validation samples: 12
- Valid masks: 12/12
- Mean mask IoU: 90.88%
- Minimum IoU: 78.33%
- Maximum IoU: 98.38%

High mask agreement does not guarantee protection.

## 3. Protection Effectiveness

Original DiffVax with supplied masks:
- Preliminary prevention rate: 57.9%
- Based on subjective scoring of 19 eligible pairs

Automatic masking:
- 48 generated outputs
- 24 matched pairs
- Zero clear prevention cases observed

These preliminary results require consistent
scoring and independent validation.

## 4. Compression Quality

Evaluated 12 images across four JPEG settings.

| JPEG Quality | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| 95 | 42.39 | 0.9889 | 0.0041 |
| 85 | 39.01 | 0.9781 | 0.0106 |
| 75 | 37.33 | 0.9695 | 0.0166 |
| 50 | 34.96 | 0.9516 | 0.0358 |

Metrics compare uncompressed processed images
against their JPEG-compressed versions.

Visual fidelity remains relatively high.
Protection retention after compression is unverified.

## 5. Limitations

- Small validation dataset
- Subjective protection effectiveness assessment
- Limited editor coverage
- Localized visual artifacts
- Automatic protection effectiveness not demonstrated
- Compression protection retention unverified
- No guaranteed deepfake prevention

## 6. Conclusion

The ML pipeline is operational and tested.
However, reliable protection against AI manipulation
has not yet been established.

CloakGuard should currently be presented as an
experimental image protection application.
