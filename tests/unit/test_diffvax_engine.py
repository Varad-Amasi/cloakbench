
import pytest
import torch
from PIL import Image

from ml.diffvax_engine import DiffVaxEngine


@pytest.fixture
def engine():
    engine = DiffVaxEngine.__new__(DiffVaxEngine)
    engine.device = "cpu"
    engine.model = torch.nn.Identity()
    return engine


def test_invalid_image_size(engine):
    image = Image.new("RGB", (256, 256))
    mask = Image.new("L", (256, 256))

    with pytest.raises(ValueError):
        engine.protect(image, mask)


def test_invalid_mask_size(engine):
    image = Image.new("RGB", (512, 512))
    mask = Image.new("L", (256, 256))

    with pytest.raises(ValueError):
        engine.protect(image, mask)


def test_valid_output(engine):
    image = Image.new("RGB", (512, 512))
    mask = Image.new("L", (512, 512))

    result = engine.protect(image, mask)

    assert result.size == (512, 512)
    assert result.mode == "RGB"


def test_missing_repository(tmp_path):
    with pytest.raises(FileNotFoundError):
        DiffVaxEngine(repo_path=tmp_path, device="cpu")


def test_missing_checkpoint(tmp_path):
    model_path = tmp_path / "src/diffvax/model.py"
    model_path.parent.mkdir(parents=True)
    model_path.touch()

    with pytest.raises(FileNotFoundError):
        DiffVaxEngine(repo_path=tmp_path, device="cpu")
