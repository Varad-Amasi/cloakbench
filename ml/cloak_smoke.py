
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
)

from ml.cloak import (
    image_to_tensor,
    prepare_encoder_input,
    protect,
)
from ml.device import (
    get_peak_memory,
    reset_peak_memory,
)
from ml.encoders import load_encoder
from ml.preprocessing import prepare_image
from ml.presets import load_preset


def main(preset_name="standard"):
    output_dir = Path("runtime/cloak_smoke")
    if preset_name != "standard":
        output_dir /= preset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate a synthetic development fixture.
    image = Image.new("RGB", (512, 512), "#c8c8c8")
    draw = ImageDraw.Draw(image)

    draw.ellipse(
        (100, 100, 350, 350),
        fill="#b04040",
    )

    draw.rectangle(
        (250, 250, 450, 450),
        fill="#4060b0",
    )

    input_path = output_dir / "input.png"
    image.save(input_path)

    canonical = prepare_image(input_path)
    canonical.image.save(output_dir / "original.png")

    config = yaml.safe_load(
        Path("configs/models.yaml").read_text(
            encoding="utf-8-sig"
        )
    )

    print("Loading encoder...")

    encoder = load_encoder(
        config["surrogate"],
        device="cuda",
    )

    preset = load_preset(preset_name)

    print("Preset:", preset)
    print("Starting protection generation...\n")

    def progress(stage, current, total):
        print(f"{stage}: {current}/{total}")

    reset_peak_memory()

    result = protect(
        image=canonical,
        preset=preset,
        method="conventional",
        encoder=encoder,
        progress=progress,
    )

    torch.cuda.synchronize()
    peak_memory = get_peak_memory()

    protected_path = output_dir / "protected.png"
    result.image.save(protected_path)

    # Measure the actual saved PNG.
    with Image.open(protected_path) as saved:
        protected = saved.convert("RGB")

    original_pixels = np.array(canonical.image)
    protected_pixels = np.array(protected)

    delta = (
        protected_pixels.astype(np.int16)
        - original_pixels.astype(np.int16)
    )

    absolute_delta = np.abs(delta)
    max_change = int(absolute_delta.max())

    psnr = peak_signal_noise_ratio(
        original_pixels,
        protected_pixels,
        data_range=255,
    )

    ssim = structural_similarity(
        original_pixels,
        protected_pixels,
        channel_axis=2,
        data_range=255,
    )

    # Measure representation difference after saving.
    with torch.no_grad():
        z_original = encoder.encode(
            prepare_encoder_input(
                image_to_tensor(
                    canonical.image,
                    encoder.device,
                )
            )
        )

        z_protected = encoder.encode(
            prepare_encoder_input(
                image_to_tensor(
                    protected,
                    encoder.device,
                )
            )
        )

        latent_mse = (
            (z_original - z_protected)
            .square()
            .mean()
            .item()
        )

    # Amplified difference visualization.
    heatmap = np.clip(
        absolute_delta.max(axis=2) * 30,
        0,
        255,
    ).astype(np.uint8)

    Image.fromarray(heatmap).save(
        output_dir / "difference.png"
    )

    metrics = {
        "method": result.method,
        "preset": preset.name,
        "dimensions": list(protected.size),
        "configured_pixel_bound": preset.max_pixel_change,
        "actual_max_pixel_change": max_change,
        "mean_absolute_pixel_change": float(
            absolute_delta.mean()
        ),
        "changed_channel_percentage": float(
            (absolute_delta > 0).mean() * 100
        ),
        "psnr_db": float(psnr),
        "ssim": float(ssim),
        "latent_mse": latent_mse,
        "elapsed_seconds": result.elapsed_seconds,
        "config_digest": result.config_digest,
        "model_revision": result.model_revision,
        **peak_memory,
    }

    # Engineering acceptance checks.
    assert protected.size == canonical.image.size
    assert protected.mode == "RGB"
    assert 0 < max_change <= preset.max_pixel_change
    assert max_change == result.max_pixel_change
    assert encoder.parameters_frozen()
    assert np.isfinite(latent_mse)
    assert all(
        p.grad is None
        for p in encoder.model.parameters()
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\n--- CLOAK SMOKE TEST ---")
    print(json.dumps(metrics, indent=2))
    print("\nALL CLOAK SMOKE CHECKS PASSED")
    print("Output directory:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("low", "standard", "high"), default="standard")
    main(parser.parse_args().preset)
