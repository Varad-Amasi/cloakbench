
from pathlib import Path

import numpy as np
from PIL import Image

from ml.diffvax_engine import DiffVaxEngine


def main():
    engine = DiffVaxEngine()
    source = Path("../DiffVax/runtime/validation_protection")

    passed = 0
    total = 0

    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue

        clean = Image.open(folder / "clean.png")
        mask = Image.open(folder / "mask.png")
        expected = np.array(Image.open(folder / "diffvax.png"))

        actual = np.array(engine.protect(clean, mask))

        identical = np.array_equal(expected, actual)

        total += 1
        passed += int(identical)

        print(f"{folder.name}: {'PASS' if identical else 'FAIL'}")

    print(f"\nBaseline consistency: {passed}/{total}")
    if not total or passed != total:
        raise SystemExit("Missing or mismatched DiffVax baselines")


if __name__ == "__main__":
    main()
