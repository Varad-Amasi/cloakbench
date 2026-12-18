
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from PIL import Image
from torch import Tensor

ProtectionMethod = Literal[
    "conventional",
    "learned",
    "compression_aware",
]

PresetName = Literal["low", "standard", "high"]

ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True)
class PreprocessConfig:
    max_long_edge: int = 256


@dataclass(frozen=True)
class ImageGeometry:
    source_width: int
    source_height: int
    width: int
    height: int
    resized: bool


@dataclass(frozen=True)
class CanonicalImage:
    asset_id: str
    image: Image.Image
    pixel_sha256: str
    geometry: ImageGeometry
    path: str | None = None
    color_mode: str = "RGB"


@dataclass(frozen=True)
class ProtectionPreset:
    name: PresetName
    max_pixel_change: int
    iterations: int
    fidelity_weight: float
    seed: int = 42


class EncoderHandle(Protocol):
    model_id: str
    revision: str
    device: str

    def encode(self, image: Tensor) -> Tensor:
        ...


@dataclass(frozen=True)
class ProtectionResult:
    image: Image.Image
    method: ProtectionMethod
    preset: ProtectionPreset
    model_revision: str
    config_digest: str
    elapsed_seconds: float
    device: str
    max_pixel_change: int
    status: Literal["succeeded"] = "succeeded"


class ProtectionError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
