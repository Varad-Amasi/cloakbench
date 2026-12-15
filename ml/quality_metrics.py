
import math

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
)


class QualityMetrics:
    def __init__(self, device="cuda"):
        self.device = device
        self.lpips_model = (
            lpips.LPIPS(net="alex")
            .to(device)
            .eval()
        )

    def to_tensor(self, array):
        return (
            torch.from_numpy(array.astype(np.float32))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device) / 127.5 - 1
        )

    @torch.inference_mode()
    def evaluate(self, original, protected):
        original = original.convert("RGB")
        protected = protected.convert("RGB")

        if original.size != protected.size:
            raise ValueError("Image dimensions must match")

        a = np.array(original)
        b = np.array(protected)

        difference = np.abs(
            a.astype(np.int16) - b.astype(np.int16)
        )

        score = float(self.lpips_model(self.to_tensor(a), self.to_tensor(b)).item())
        if not math.isfinite(score):
            raise ValueError("LPIPS must be finite")

        return {
            "psnr_db": None if np.array_equal(a, b) else float(
                    peak_signal_noise_ratio(a, b, data_range=255)
            ),
            "ssim": float(
                structural_similarity(
                    a, b, channel_axis=2, data_range=255
                )
            ),
            "lpips": score,
            "max_pixel_change": int(difference.max()),
            "mean_pixel_change": float(difference.mean()),
        }


if __name__ == "__main__":
    metrics = QualityMetrics()

    original = Image.open(
        "runtime/auto_protection/clean.png"
    )
    protected = Image.open(
        "runtime/auto_protection/protected.png"
    )

    results = metrics.evaluate(original, protected)

    for name, value in results.items():
        print(f"{name}: {value}")
