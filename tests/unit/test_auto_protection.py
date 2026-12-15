
import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.auto_protection import prepare_inputs


class MockGenerator:
    def generate(self, image):
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).rectangle(
            (400, 300, 1200, 900), fill=255
        )
        return mask


def test_output_dimensions():
    image = Image.new("RGB", (1600, 1200))
    clean, mask = prepare_inputs(image, MockGenerator())

    assert clean.size == (512, 512)
    assert mask.size == (512, 512)


def test_binary_mask():
    image = Image.new("RGB", (1600, 1200))
    _, mask = prepare_inputs(image, MockGenerator())

    assert set(np.unique(np.array(mask))) == {0, 255}


def test_mask_orientation():
    image = Image.new("RGB", (1600, 1200))
    _, mask = prepare_inputs(image, MockGenerator())

    assert mask.getpixel((256, 256)) == 0
    assert mask.getpixel((10, 100)) == 255
    assert mask.getpixel((10, 10)) == 255


@pytest.mark.parametrize("value", [0, 255])
def test_unusable_mask(value):
    class InvalidGenerator:
        def generate(self, image):
            return Image.new("L", image.size, value)

    image = Image.new("RGB", (512, 512))

    with pytest.raises(ValueError):
        prepare_inputs(image, InvalidGenerator())
