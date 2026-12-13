
import json

import pytest
from PIL import Image, ImageDraw

from ml.engine import CloakEngine


class MockProtector:
    revision = "test-revision"

    def protect(self, image, mask):
        return image.copy()


class MockQuality:
    def evaluate(self, original, protected):
        return {
            "psnr_db": None,
            "ssim": 1.0,
            "lpips": 0.0,
            "max_pixel_change": 0,
            "mean_pixel_change": 0.0,
        }


class MockSegmenter:
    def generate(self, image):
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).rectangle(
            (32, 32, 96, 96), fill=255
        )
        return mask


@pytest.fixture
def engine():
    instance = CloakEngine.__new__(CloakEngine)
    instance.device = "cpu"
    instance.protector = MockProtector()
    instance.quality = MockQuality()
    instance.segmenter = MockSegmenter()
    return instance


def test_automatic_mode(engine):
    image = Image.new("RGB", (128, 128))
    result = engine.protect(image)

    assert result["metadata"]["mask_mode"] == "automatic"
    assert result["protected"].size == (512, 512)
    assert result["metadata"]["status"] == "succeeded"


def test_manual_mode(engine):
    image = Image.new("RGB", (128, 128))
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rectangle(
        (32, 32, 96, 96), fill=255
    )

    result = engine.protect(image, mask)

    assert result["metadata"]["mask_mode"] == "manual"
    assert result["protected"].size == (512, 512)


def test_invalid_mask_dimensions(engine):
    image = Image.new("RGB", (128, 128))
    mask = Image.new("L", (64, 64))

    with pytest.raises(ValueError):
        engine.protect(image, mask)


@pytest.mark.parametrize("value", [0, 255])
def test_unusable_manual_mask(engine, value):
    image = Image.new("RGB", (128, 128))
    mask = Image.new("L", image.size, value)

    with pytest.raises(ValueError):
        engine.protect(image, mask)


def test_metadata_json(engine):
    image = Image.new("RGB", (128, 128))
    result = engine.protect(image)

    json.dumps(result["metadata"], allow_nan=False)


def test_no_false_protection_claim(engine):
    image = Image.new("RGB", (128, 128))
    result = engine.protect(image)

    assert result["metadata"]["protection_verified"] is False
