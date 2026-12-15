
from pathlib import Path

import numpy as np
from PIL import Image

from ml.auto_protection import prepare_inputs
from ml.semantic_mask import SemanticMaskGenerator


def main():
    source = Path("../DiffVax/runtime/validation_protection")
    generator = SemanticMaskGenerator()

    scores = []

    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue

        image = Image.open(folder / "clean.png").convert("RGB")

        official = np.array(
            Image.open(folder / "mask.png").convert("L")
        ) >= 128

        try:
            _, auto_mask = prepare_inputs(image, generator)
        except ValueError as exc:
            print(f"{folder.name}: FAILED - {exc}")
            continue

        automatic = np.array(auto_mask) >= 128

        intersection = np.logical_and(official, automatic).sum()
        union = np.logical_or(official, automatic).sum()

        iou = intersection / union if union else 1.0
        scores.append(iou)

        print(
            f"{folder.name}: IoU={iou:.4f}, "
            f"Official={official.mean():.2%}, "
            f"Automatic={automatic.mean():.2%}"
        )

    print("\n--- SUMMARY ---")
    print("Valid masks:", len(scores))

    if scores:
        print("Average IoU:", np.mean(scores))
        print("Minimum IoU:", min(scores))
        print("Maximum IoU:", max(scores))


if __name__ == "__main__":
    main()
