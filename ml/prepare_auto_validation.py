
from pathlib import Path

from PIL import Image

from ml.auto_protection import prepare_inputs
from ml.diffvax_engine import DiffVaxEngine
from ml.semantic_mask import SemanticMaskGenerator


def main():
    source = Path("../DiffVax/runtime/validation_protection")
    output = Path("runtime/auto_validation")

    generator = SemanticMaskGenerator()
    engine = DiffVaxEngine()

    ids = [1, 3, 5, 9, 13, 18, 23, 29, 32, 37, 47, 49]

    for i in ids:
        folder = source / f"image_{i}"

        image = Image.open(folder / "clean.png").convert("RGB")

        clean, auto_mask = prepare_inputs(image, generator)
        protected = engine.protect(clean, auto_mask)

        destination = output / folder.name
        destination.mkdir(parents=True, exist_ok=True)

        clean.save(destination / "clean.png")
        auto_mask.save(destination / "auto_mask.png")
        protected.save(destination / "diffvax.png")

        # Preserve the official editing mask for fair comparison.
        Image.open(folder / "mask.png").save(destination / "mask.png")

        print(f"{folder.name}: SUCCESS")

    print("AUTOMATIC VALIDATION PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
