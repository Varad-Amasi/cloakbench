from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def main(*, bounded=False):
    source = Path("../DiffVax/runtime/validation_protection")

    scores = []

    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue

        clean = np.array(Image.open(folder / "clean.png").convert("RGB"))
        protected = np.array(
            Image.open(
                Path("runtime/validation_bounded") / folder.name / "bounded.png"
                if bounded
                else folder / "diffvax.png"
            ).convert("RGB")
        )

        psnr = peak_signal_noise_ratio(clean, protected, data_range=255)
        ssim = structural_similarity(clean, protected, channel_axis=2, data_range=255)

        delta = np.abs(clean.astype(float) - protected.astype(float))

        scores.append([psnr, ssim, delta.max(), delta.mean()])

        print(
            f"{folder.name}: PSNR={psnr:.4f}, "
            f"SSIM={ssim:.4f}, Max={delta.max():.0f}, "
            f"Mean={delta.mean():.4f}"
        )

    scores = np.array(scores)

    if not len(scores):
        raise ValueError("No validation images found")

    print("\n--- SUMMARY ---")
    print("Images:", len(scores))
    print("Average PSNR:", scores[:, 0].mean())
    print("Average SSIM:", scores[:, 1].mean())
    print("Maximum pixel change:", scores[:, 2].max())
    print("Average pixel change:", scores[:, 3].mean())
    print("PSNR passed:", sum(scores[:, 0] >= 35))
    print("SSIM passed:", sum(scores[:, 1] >= 0.95))
    print("Pixel budget passed:", sum(scores[:, 2] <= 4))


if __name__ == "__main__":
    main()
