
import sys
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision.models.segmentation import (
    lraspp_mobilenet_v3_large,
    LRASPP_MobileNet_V3_Large_Weights,
)


class SemanticMaskGenerator:

    def __init__(self, device="cuda"):
        self.device = device
        self.weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
        self.transform = self.weights.transforms()

        self.model = lraspp_mobilenet_v3_large(
            weights=self.weights
        ).eval().to(device)

    @torch.inference_mode()
    def generate(self, image):
        image = image.convert("RGB")

        x = self.transform(image).unsqueeze(0).to(self.device)

        prediction = self.model(x)["out"][0].argmax(0)

        mask = (
            (prediction != 0).byte().cpu().numpy() * 255
        )

        return Image.fromarray(mask).resize(
            image.size, Image.Resampling.NEAREST
        )


if __name__ == "__main__":
    image = Image.open(sys.argv[1]).convert("RGB")

    generator = SemanticMaskGenerator()
    mask = generator.generate(image)

    output = Path("runtime/semantic_mask_smoke")
    output.mkdir(parents=True, exist_ok=True)

    image.save(output / "original.png")
    mask.save(output / "foreground_mask.png")

    coverage = np.mean(np.array(mask) > 0)

    print("Mask size:", mask.size)
    print("Mask coverage:", coverage)
    print("Unique values:", np.unique(np.array(mask)))

    if 0 < coverage < 1:
        print("SEGMENTATION TEST PASSED")
    else:
        print("No usable foreground separation")
