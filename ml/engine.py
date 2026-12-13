
import time
import json

import numpy as np
from PIL import Image, ImageOps

from ml.diffvax_engine import DiffVaxEngine
from ml.semantic_mask import SemanticMaskGenerator
from ml.auto_protection import prepare_inputs
from ml.quality_metrics import QualityMetrics
from ml.quality_report import build_quality_report


class CloakEngine:

    def __init__(self, device="cuda"):
        self.device = device
        self.protector = DiffVaxEngine(device=device)
        self.quality = QualityMetrics(device=device)
        self.segmenter = None

    def prepare_manual(self, image, mask):
        image = image.convert("RGB")
        mask = mask.convert("L")

        if image.size != mask.size:
            raise ValueError("Image and mask dimensions must match")

        mask = mask.point(lambda p: 255 if p >= 128 else 0)

        coverage = np.mean(np.array(mask) > 0)

        if not 0.01 < coverage < 0.99:
            raise ValueError("Unusable manual mask")

        resized = ImageOps.contain(
            image, (512, 512), Image.Resampling.LANCZOS
        )

        mask = mask.resize(
            resized.size, Image.Resampling.NEAREST
        )

        canvas = Image.new("RGB", (512, 512))
        mask_canvas = Image.new("L", (512, 512), 255)

        offset = (
            (512 - resized.width) // 2,
            (512 - resized.height) // 2,
        )

        canvas.paste(resized, offset)
        mask_canvas.paste(mask, offset)

        return canvas, mask_canvas

    def protect(self, image, mask=None):
        start = time.perf_counter()

        if mask is None:
            mode = "automatic"

            if self.segmenter is None:
                self.segmenter = SemanticMaskGenerator(
                    device=self.device
                )

            clean, mask = prepare_inputs(
                image, self.segmenter
            )

        else:
            mode = "manual"
            clean, mask = self.prepare_manual(image, mask)

        protected = self.protector.protect(clean, mask)

        metrics = self.quality.evaluate(clean, protected)
        report = build_quality_report(metrics)

        metadata = {
            "model": "DiffVax",
            "model_revision": self.protector.revision,
            "mask_mode": mode,
            "device": self.device,
            "output_width": protected.width,
            "output_height": protected.height,
            "elapsed_seconds": round(
                time.perf_counter() - start, 4
            ),
            "quality_report": report,
            "protection_verified": False,
            "status": "succeeded",
        }

        return {
            "original": clean,
            "protected": protected,
            "mask": mask,
            "metadata": metadata,
        }


if __name__ == "__main__":
    engine = CloakEngine()

    image = Image.open("runtime/mask_test.png")

    result = engine.protect(image)

    print(json.dumps(
        result["metadata"],
        indent=4,
        allow_nan=False,
    ))

    print("UNIFIED ENGINE TEST PASSED")
