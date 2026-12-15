
# CloakGuard ML Engine Integration

## 1. Current implementation

The ML engine uses the pretrained DiffVax model.

Implemented components:
- Automatic semantic segmentation
- Manual mask support
- Image preprocessing
- DiffVax inference
- PSNR, SSIM and LPIPS assessment
- Localized artifact warnings
- JSON-compatible metadata

The original DiffVax suite comprised 32 tests. See [the V1 application report](phase-1-2.md) for current verification and scope.

## 2. Model setup

DiffVax must be available in a sibling directory
named DiffVax alongside Cloakbench_private.

Required checkpoint:
DiffVax/checkpoints/diffvax_trained.pth

The engine verifies the checkpoint SHA256 during
initialization.

## 3. Backend interface

Initialize the engine once and reuse it:

```python
from ml.engine import CloakEngine

engine = CloakEngine(device="cuda")
```

Serialize inference requests to avoid concurrent
GPU memory usage.

## 4. Automatic mode

```python
result = engine.protect(image)
```

## 5. Manual mode

```python
result = engine.protect(image, mask)
```

Both inputs must be PIL images with matching
dimensions.

White mask pixels represent the anticipated editing
region. Black pixels represent the surrounding context.

## 6. Output contract

The result dictionary contains:

- original: preprocessed PIL RGB image
- protected: processed PIL RGB image
- mask: PIL grayscale binary mask
- metadata: JSON-compatible dictionary

All output images are 512 x 512.

Metadata includes:
- Model name and checkpoint identifier
- Mask mode
- Device
- Output dimensions
- Processing time
- Quality report
- Processing status
- Protection verification status

## 7. Error handling

Handle invalid masks and dimensions as input errors.

Handle missing checkpoints, unavailable GPU resources
and inference failures as processing errors.

Do not expose internal exception traces to users.

## 8. Known limitations

- Automatic-mask protection effectiveness has not
  been demonstrated in preliminary evaluation.
- Manual-mask protection is not guaranteed.
- Compression robustness remains unverified.
- Localized visual artifacts may occur.
- Quality thresholds are provisional.
- Successful processing does not imply successful
  protection.

The application must not advertise guaranteed
deepfake prevention.

## 9. Integration requirements

- Initialize the engine once.
- Serialize GPU inference jobs.
- Display original and protected image previews.
- Display quality metrics and warnings.
- Support automatic and manual masking.
- Keep user images local.
- Accept only authorized images.
- Preserve protection_verified as false.

## 10. Model attribution

DiffVax is an existing third-party pretrained model.
CloakGuard integrates it with custom preprocessing,
masking, quality assessment and application components.
