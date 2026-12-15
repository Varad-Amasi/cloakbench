
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.compression_quality import compress_jpeg
from ml.quality_metrics import QualityMetrics


def summarize(results):
    if not results:
        raise ValueError("No validation images found")
    psnr = [r["psnr_db"] for r in results if r["psnr_db"] is not None]
    return {
        "samples": len(results),
        "finite_psnr_samples": len(psnr),
        "mean_psnr_db": float(np.mean(psnr)) if psnr else None,
        "mean_ssim": float(np.mean([r["ssim"] for r in results])),
        "mean_lpips": float(np.mean([r["lpips"] for r in results])),
    }


def main():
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

        summary[str(quality)] = summarize(results)

        print(quality, summary[str(quality)])

    (output / "summary.json").write_text(
        json.dumps(summary, indent=4, allow_nan=False),
        encoding="utf-8",
    )

    print("COMPRESSION ASSESSMENT COMPLETED")


if __name__ == "__main__":
    main()
