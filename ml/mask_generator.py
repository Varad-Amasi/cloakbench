
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def generate_mask(image):
    pixels = np.array(image.convert("RGB"))

    background = pixels[0, 0].astype(np.int16)
    difference = np.abs(
        pixels.astype(np.int16) - background
    ).max(axis=2)

    mask = (difference > 30).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    return Image.fromarray(mask)


if __name__ == "__main__":
    image = Image.new("RGB", (512, 512), "black")

    ImageDraw.Draw(image).ellipse(
        (128, 128, 384, 384),
        fill="white"
    )

    mask = generate_mask(image)

    output = Path("runtime/mask_smoke")
    output.mkdir(parents=True, exist_ok=True)

    image.save(output / "original.png")
    mask.save(output / "mask.png")

    print("Mask size:", mask.size)
    print("Mask mode:", mask.mode)
    print("Unique values:", np.unique(np.array(mask)))
    print("Mask coverage:", np.mean(np.array(mask) > 0))

    assert mask.size == image.size
    assert set(np.unique(np.array(mask))) == {0, 255}

    print("MASK SMOKE TEST PASSED")
