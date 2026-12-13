
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ml.semantic_mask import SemanticMaskGenerator
from ml.diffvax_engine import DiffVaxEngine


def prepare_inputs(image, generator):
    image = image.convert("RGB")
    foreground = generator.generate(image)

    coverage = np.mean(np.array(foreground) > 0)

    if not 0.01 < coverage < 0.99:
        raise ValueError("Unusable segmentation mask")

    resized = ImageOps.contain(
        image, (512, 512), Image.Resampling.LANCZOS
    )

    foreground = foreground.resize(
        resized.size, Image.Resampling.NEAREST
    )

    # White identifies the anticipated editing region.
    # This prototype targets background replacement.
    background = ImageOps.invert(foreground)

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
