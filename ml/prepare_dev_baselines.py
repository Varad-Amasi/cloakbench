
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
)

from ml.cloak import protect
from ml.contracts import PreprocessConfig
from ml.encoders import load_encoder
from ml.preprocessing import prepare_image
from ml.presets import load_preset


def main():
    source = Path("runtime/development")
    output = Path("runtime/dev_baselines")
    output.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(
        (source / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    config = yaml.safe_load(
        Path("configs/models.yaml").read_text(
            encoding="utf-8-sig"
        )
    )

    encoder = load_encoder(
        config["surrogate"],
        device="cuda",
    )

    preset = load_preset("standard")

    records = []

    for item in manifest:

        image_id = item["image_id"]
        print("\nProcessing:", image_id)

        folder = output / image_id
        folder.mkdir(parents=True, exist_ok=True)

        canonical = prepare_image(
            source / item["filename"],
            PreprocessConfig(max_long_edge=512),
        )

        canonical.image.save(folder / "clean.png")

        original = np.array(
            canonical.image,
            dtype=np.int16,
        )

        # Random-noise control.
        rng = np.random.default_rng(preset.seed)

        bound = preset.max_pixel_change

        noise = rng.integers(
            -bound,
            bound + 1,
            size=original.shape,
        )

        random_pixels = np.clip(
            original + noise, 0, 255
        ).astype(np.uint8)

        Image.fromarray(random_pixels).save(
            folder / "random_noise.png"
        )

        # Existing conventional baseline.
        result = protect(
            canonical,
            preset,
            "conventional",
            encoder,
        )

        result.image.save(folder / "conventional.png")

        for method in ("random_noise", "conventional"):

            with Image.open(folder / f"{method}.png") as saved:
                candidate = np.array(
                    saved.convert("RGB"),
                    dtype=np.int16,
                )

            delta = np.abs(candidate - original)

            record = {
                "image_id": image_id,
                "method": method,
                "pixel_hash": canonical.pixel_sha256,
                "candidate_rgb_sha256": hashlib.sha256(candidate.astype(np.uint8).tobytes()).hexdigest(),
                "preset": {k: v for k, v in asdict(preset).items() if k != "name"},
                "surrogate": config["surrogate"],
                "max_pixel_change": int(delta.max()),
                "mean_pixel_change": float(delta.mean()),
                "psnr": float(peak_signal_noise_ratio(
                    original,
                    candidate,
                    data_range=255,
                )),
                "ssim": float(structural_similarity(
                    original,
                    candidate,
                    channel_axis=2,
                    data_range=255,
                )),
            }

            assert delta.max() <= bound

            records.append(record)

            print(json.dumps(record, indent=2))

        print("Completed:", image_id)

    (output / "metrics.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )

    print("\nALL DEVELOPMENT BASELINES GENERATED")
    print("Total source images:", len(manifest))
    print("Total quality records:", len(records))
    print("Output directory:", output)


if __name__ == "__main__":
    main()
