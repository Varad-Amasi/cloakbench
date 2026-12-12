
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from ml.cloak import protect
from ml.contracts import ProtectionError
from ml.preprocessing import prepare_image
from ml.presets import load_preset


class TestEncoder:
    """Lightweight test double, not a real ML model."""

    __test__ = False

    model_id = "test-encoder"
    revision = "test-v1"
    device = "cpu"

    def encode(self, image):
        return F.avg_pool2d(image, kernel_size=8)


@pytest.fixture
def canonical(tmp_path):
    path = tmp_path / "input.png"

    Image.new(
        "RGB",
        (35, 27),
        (120, 140, 160),
    ).save(path)

    return prepare_image(path)


@pytest.fixture
def preset():
    return replace(
        load_preset("standard"),
        iterations=2,
        fidelity_weight=0.0,
    )


def test_output_dimensions(canonical, preset):
    result = protect(
        canonical,
        preset,
        "conventional",
        TestEncoder(),
    )

    assert result.image.size == canonical.image.size
    assert result.image.mode == "RGB"


def test_saved_pixel_bound(canonical, preset, tmp_path):
    result = protect(
        canonical,
        preset,
        "conventional",
        TestEncoder(),
    )

    path = tmp_path / "protected.png"
    result.image.save(path)

    original = np.array(
        canonical.image,
        dtype=np.int16,
    )

    with Image.open(path) as saved:
        protected = np.array(saved, dtype=np.int16)

    max_change = np.abs(
        protected - original
    ).max()

    assert 0 < max_change <= preset.max_pixel_change
    assert max_change == result.max_pixel_change


def test_reproducibility(canonical, preset):
    first = protect(
        canonical, preset,
        "conventional", TestEncoder(),
    )

    second = protect(
        canonical, preset,
        "conventional", TestEncoder(),
    )

    assert np.array_equal(
        np.array(first.image),
        np.array(second.image),
    )

    assert first.config_digest == second.config_digest


def test_invalid_method(canonical, preset):
    with pytest.raises(ProtectionError) as exc:
        protect(
            canonical,
            preset,
            "invalid",
            TestEncoder(),
        )

    assert exc.value.code == "UNSUPPORTED_METHOD"


def test_invalid_pixel_bound(canonical, preset):
    invalid = replace(
        preset,
        max_pixel_change=100,
    )

    with pytest.raises(ProtectionError) as exc:
        protect(
            canonical,
            invalid,
            "conventional",
            TestEncoder(),
        )

    assert exc.value.code == "INVALID_PRESET"


def test_progress_callback(canonical, preset):
    events = []

    def progress(stage, current, total):
        events.append((stage, current, total))

    protect(
        canonical,
        preset,
        "conventional",
        TestEncoder(),
        progress=progress,
    )

    assert len(events) == preset.iterations

    assert events[-1] == (
        "optimization",
        preset.iterations,
        preset.iterations,
    )
