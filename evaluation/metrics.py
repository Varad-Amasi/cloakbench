"""RGB fidelity at native resolution. LPIPS is optional for the browser worker."""

import math

import numpy as np
from skimage.metrics import structural_similarity


def measure(reference, candidate, *, perceptual=None):
    if reference.size != candidate.size:
        raise ValueError("Image dimensions must match")
    a, b = (np.asarray(image.convert("RGB")) for image in (reference, candidate))
    delta = np.abs(a.astype(np.float64) - b)
    mse = float(np.mean(delta**2))
    result = {
        "max_pixel_change": int(delta.max()),
        "mae": float(delta.mean()),
        "rms": math.sqrt(mse),
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else math.inf,
        "ssim": float(structural_similarity(a, b, channel_axis=2, data_range=255))
        if min(reference.size) >= 7
        else None,
    }
    if perceptual is not None:
        value = perceptual.evaluate(reference, candidate)["lpips"]
        if not math.isfinite(value):
            raise ValueError("Nonfinite LPIPS")
        result["lpips"] = value
    return result
