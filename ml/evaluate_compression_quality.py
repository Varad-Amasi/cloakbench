
from pathlib import Path
import json
import numpy as np
from PIL import Image

from ml.compression_quality import compress_jpeg
from ml.quality_metrics import QualityMetrics

source = Path("runtime/auto_validation")
output = Path("runtime/compression_quality")
output.mkdir(parents=True, exist_ok=True)

evaluator = QualityMetrics()
summary = {}

for quality in [95, 85, 75, 50]:
    results = []

    for folder in sorted(source.glob("image_*")):
        image = Image.open(folder / "diffvax.png").convert("RGB")
        compressed = compress_jpeg(image, quality)

        metrics = evaluator.evaluate(image, compressed)
        results.append(metrics)

    if not results:
        raise ValueError("No validation images found")

    summary[str(quality)] = {
        "samples": len(results),
        "mean_psnr_db": float(np.mean([
            r["psnr_db"] for r in results
            if r["psnr_db"] is not None
        ])),
        "mean_ssim": float(np.mean([
            r["ssim"] for r in results
        ])),
        "mean_lpips": float(np.mean([
            r["lpips"] for r in results
        ])),
    }

    print(quality, summary[str(quality)])

(output / "summary.json").write_text(
    json.dumps(summary, indent=4, allow_nan=False),
    encoding="utf-8",
)

print("COMPRESSION ASSESSMENT COMPLETED")
