
from pathlib import Path

import numpy as np
from PIL import Image


def limit_pixel_change(original, candidate, budget=4):
    if type(budget) is not int or not 1 <= budget <= 8:
        raise ValueError("Invalid pixel budget")

    if original.size != candidate.size:
        raise ValueError("Image dimensions must match")

    clean = np.array(original.convert("RGB"), dtype=np.int16)
    protected = np.array(candidate.convert("RGB"), dtype=np.int16)

    delta = np.clip(protected - clean, -budget, budget)
    result = np.clip(clean + delta, 0, 255).astype(np.uint8)

    actual_max = int(
        np.abs(result.astype(np.int16) - clean).max()
    )

    assert actual_max <= budget

    return Image.fromarray(result), actual_max


if __name__ == "__main__":
    source = Path("../DiffVax/runtime/validation_protection")
    output = Path("runtime/validation_bounded")

    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue

        clean = Image.open(folder / "clean.png").convert("RGB")
        protected = Image.open(folder / "diffvax.png").convert("RGB")

        result, maximum = limit_pixel_change(
            clean, protected, budget=4
        )

        destination = output / folder.name
        destination.mkdir(parents=True, exist_ok=True)

        result.save(destination / "bounded.png")

        print(f"{folder.name}: Max change={maximum}")

    print("QUALITY LIMIT TEST COMPLETED")
