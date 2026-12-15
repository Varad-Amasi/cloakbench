
import json
import time

from PIL import Image

from ml.auto_protection import prepare_inputs, prepare_masked_image
from ml.diffvax_engine import DiffVaxEngine
from ml.quality_metrics import QualityMetrics
from ml.quality_report import build_quality_report
from ml.semantic_mask import SemanticMaskGenerator


class CloakEngine:

    def __init__(self, device="cuda"):
        self.device = device
        self.protector = DiffVaxEngine(device=device)
        self.quality = QualityMetrics(device=device)
        self.segmenter = None

    def prepare_manual(self, image, mask):
        return prepare_masked_image(image, mask)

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
