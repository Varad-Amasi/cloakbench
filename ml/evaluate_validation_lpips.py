from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image


def main(*, bounded=False):
    source = Path("../DiffVax/runtime/validation_protection")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = lpips.LPIPS(net="alex").to(device).eval()

    def load_image(path):
        x = np.array(Image.open(path).convert("RGB"))
        return (
            torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float().to(device) / 127.5
            - 1
        )

    scores = []

    with torch.inference_mode():
        for folder in sorted(source.iterdir()):
            if not folder.is_dir():
                continue

            clean = load_image(folder / "clean.png")
            protected = load_image(
                Path("runtime/validation_bounded") / folder.name / "bounded.png"
                if bounded
                else folder / "diffvax.png"
            )

            score = model(clean, protected).item()
            scores.append(score)

            print(f"{folder.name}: LPIPS={score:.6f}")

    if not len(scores):
        raise ValueError("No validation images found")

    print("\n--- SUMMARY ---")
    print("Images:", len(scores))
    print("Average LPIPS:", np.mean(scores))
    print("Maximum LPIPS:", max(scores))
    print("Passed:", sum(s <= 0.05 for s in scores))


if __name__ == "__main__":
    main()
