
import json
import math

from PIL import Image

from ml.quality_metrics import QualityMetrics


def build_quality_report(metrics):
    warnings = []

    psnr = metrics["psnr_db"]
    ssim = metrics["ssim"]
    lpips = metrics["lpips"]
    maximum = metrics["max_pixel_change"]

    if any(not math.isfinite(value) for value in metrics.values() if value is not None):
        raise ValueError("Quality metrics must be finite")
    if (psnr is None) != (maximum == 0):
        raise ValueError("PSNR is null only for identical images")

    if psnr is not None and psnr < 35:
        warnings.append("Low pixel-level fidelity.")

    if ssim < 0.95:
        warnings.append("Structural differences detected.")

    if lpips > 0.05:
        warnings.append("Perceptual differences detected.")

    if maximum > 32:
        warnings.append("Potential localized visual artifacts.")

    if maximum == 0:
        status = "identical"
    elif not warnings:
        status = "high_fidelity"
    else:
        status = "review_required"

    return {
        "quality_status": status,
        "metrics": metrics,
        "warnings": warnings,
        "manual_review_recommended": bool(warnings),
        "protection_verified": False,
        "disclaimer": (
            "Visual quality does not guarantee "
            "protection against AI manipulation."
        ),
    }


if __name__ == "__main__":
    evaluator = QualityMetrics()

    original = Image.open(
        "runtime/auto_protection/clean.png"
    )
    protected = Image.open(
        "runtime/auto_protection/protected.png"
    )

    metrics = evaluator.evaluate(original, protected)
    report = build_quality_report(metrics)

    print(json.dumps(report, indent=4, allow_nan=False))
