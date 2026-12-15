
import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
)


def to_lpips_tensor(image):
    pixels = np.array(image, dtype=np.float32)

    return (
        torch.from_numpy(pixels)
        .permute(2, 0, 1)
        .unsqueeze(0)
        / 127.5 - 1.0
    )


def main(preset_name="standard"):
    folder = Path("runtime/cloak_smoke")
    if preset_name != "standard":
        folder /= preset_name

    original = Image.open(
        folder / "original.png"
    ).convert("RGB")

    protected = Image.open(
        folder / "protected.png"
    ).convert("RGB")

    assert original.size == protected.size

    x = np.array(original)
    y = np.array(protected)

    print("Loading LPIPS model...")

    metric = lpips.LPIPS(net="alex").eval().cpu()

    original_tensor = to_lpips_tensor(original)
    protected_tensor = to_lpips_tensor(protected)

    with torch.inference_mode():
        identical_lpips = metric(
            original_tensor,
            original_tensor,
        ).item()

        protected_lpips = metric(
            original_tensor,
            protected_tensor,
        ).item()

    assert abs(identical_lpips) < 1e-6
    assert np.isfinite(protected_lpips)

    psnr = peak_signal_noise_ratio(
        x, y, data_range=255
    )

    ssim = structural_similarity(
        x, y,
        channel_axis=2,
        data_range=255,
    )

    # Diagnostic measurement on the flat background.
    background_ssim = structural_similarity(
        x[:48, :48],
        y[:48, :48],
        channel_axis=2,
        data_range=255,
    )

    results = {
        "psnr_db": float(psnr),
        "ssim": float(ssim),
        "lpips_alex": float(protected_lpips),
        "identical_image_lpips": float(
            identical_lpips
        ),
        "background_patch_ssim": float(
            background_ssim
        ),
        "targets": {
            "psnr_pass": bool(psnr >= 35),
            "ssim_pass": bool(ssim >= 0.95),
            "lpips_pass": bool(
                protected_lpips <= 0.05
            ),
        },
    }

    (folder / "quality_metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n--- IMAGE QUALITY REPORT ---")
    print(json.dumps(results, indent=2))
    print("\nQUALITY MEASUREMENT COMPLETED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("low", "standard", "high"), default="standard")
    main(parser.parse_args().preset)
