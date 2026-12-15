
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ml.diffvax_engine import DiffVaxEngine
from ml.semantic_mask import SemanticMaskGenerator


def prepare_inputs(image, generator):
    image = image.convert("RGB")
    foreground = generator.generate(image).convert("L")
    # White denotes the expected editing region (background replacement).
    return prepare_masked_image(image, ImageOps.invert(foreground))


def prepare_masked_image(image, mask):
    if mask.size != image.size:
        raise ValueError("Image and mask dimensions must match")
    mask = mask.convert("L").point(lambda p: 255 if p >= 128 else 0)

    def validate(region):
        if not 0.01 < np.mean(np.asarray(region) > 0) < 0.99:
            raise ValueError("Unusable mask")

    validate(mask)
    resized = ImageOps.contain(
        image.convert("RGB"), (512, 512), Image.Resampling.LANCZOS
    )
    background = mask.resize(resized.size, Image.Resampling.NEAREST)
    # Padding cannot restore a foreground lost during nearest-neighbor sampling.
    validate(background)

    canvas = Image.new("RGB", (512, 512))
    mask = Image.new("L", (512, 512), 255)

    offset = (
        (512 - resized.width) // 2,
        (512 - resized.height) // 2,
    )

    canvas.paste(resized, offset)
    mask.paste(background, offset)

    return canvas, mask


if __name__ == "__main__":
    image = Image.open("runtime/mask_test.png")

    generator = SemanticMaskGenerator()
    engine = DiffVaxEngine()

    clean, mask = prepare_inputs(image, generator)
    protected = engine.protect(clean, mask)

    output = Path("runtime/auto_protection")
    output.mkdir(parents=True, exist_ok=True)

    clean.save(output / "clean.png")
    mask.save(output / "mask.png")
    protected.save(output / "protected.png")

    print("Image size:", protected.size)
    print("Mask values:", np.unique(np.array(mask)))
    print("AUTOMATIC PROTECTION TEST PASSED")
