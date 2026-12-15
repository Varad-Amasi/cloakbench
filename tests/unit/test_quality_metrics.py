

import pytest
import torch
from PIL import Image

from ml.quality_metrics import QualityMetrics


@pytest.fixture
def metrics():
    instance = QualityMetrics.__new__(QualityMetrics)
    instance.device = "cpu"
    instance.lpips_model = lambda a, b: torch.mean(
        (a - b) ** 2
    )
    return instance


def test_identical_images(metrics):
    image = Image.new("RGB", (64, 64), "white")
    result = metrics.evaluate(image, image)

    assert result["psnr_db"] is None
    assert result["ssim"] == pytest.approx(1.0)
    assert result["lpips"] == pytest.approx(0.0)
    assert result["max_pixel_change"] == 0
    assert result["mean_pixel_change"] == 0


def test_modified_image(metrics):
    original = Image.new("RGB", (64, 64), (100, 100, 100))
    modified = Image.new("RGB", (64, 64), (104, 104, 104))

    result = metrics.evaluate(original, modified)

    assert result["max_pixel_change"] == 4
    assert result["mean_pixel_change"] == 4.0
    assert result["ssim"] < 1.0
    assert result["lpips"] > 0
    assert result["psnr_db"] == pytest.approx(36.09, abs=0.01)


def test_dimension_mismatch(metrics):
    original = Image.new("RGB", (64, 64))
    protected = Image.new("RGB", (128, 128))

    with pytest.raises(ValueError):
        metrics.evaluate(original, protected)


def test_invalid_perceptual_score_is_rejected(metrics):
    metrics.lpips_model = lambda a, b: torch.tensor(float("nan"))
    image = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError, match="LPIPS"):
        metrics.evaluate(image, image)
