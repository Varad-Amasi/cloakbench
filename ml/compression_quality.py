
from io import BytesIO

from PIL import Image

from ml.quality_metrics import QualityMetrics


def compress_jpeg(image, quality):
    buffer = BytesIO()
    image.convert("RGB").save(
        buffer, format="JPEG", quality=quality
    )
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


if __name__ == "__main__":
    image = Image.open(
        "runtime/auto_protection/protected.png"
    ).convert("RGB")

    evaluator = QualityMetrics()

    for quality in [95, 85, 75, 50]:
        compressed = compress_jpeg(image, quality)
        metrics = evaluator.evaluate(image, compressed)

        print(f"\nJPEG quality: {quality}")

        for name, value in metrics.items():
            print(f"{name}: {value}")

    print("\nCOMPRESSION QUALITY TEST COMPLETED")
