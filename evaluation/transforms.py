"""Exact development transforms. The decoded RGB image is the editor input."""

from dataclasses import dataclass
from io import BytesIO

import PIL
from PIL import Image, features

CONDITIONS = ("T0", "T1", "T2", "T3", "T4")


@dataclass(frozen=True)
class Transformed:
    image: Image.Image
    encoded: bytes
    settings: dict


def transform(source: Image.Image, condition: str) -> Transformed:
    if condition not in CONDITIONS:
        raise ValueError("Unknown transform")
    image = source.convert("RGB")
    settings = {
        "condition": condition,
        "size": list(image.size),
        "pillow": PIL.__version__,
    }
    if condition in ("T2", "T4"):
        half = [max(1, n // 2) for n in image.size]
        settings.update(intermediate_size=half, filter="LANCZOS")
        image = image.resize(half, Image.Resampling.LANCZOS).resize(
            image.size, Image.Resampling.LANCZOS
        )
    buffer = BytesIO()
    if condition in ("T1", "T3", "T4"):
        quality = 50 if condition == "T3" else 75
        settings.update(
            codec="JPEG",
            quality=quality,
            subsampling="4:2:0",
            jpeg_version=features.version_codec("jpg"),
            progressive=False,
            optimize=False,
        )
        image.save(
            buffer,
            "JPEG",
            quality=quality,
            subsampling=2,
            optimize=False,
            progressive=False,
        )
    else:
        settings.update(codec="PNG", zlib_version=features.version_codec("zlib"))
        image.save(buffer, "PNG")
    with Image.open(buffer) as decoded:
        return Transformed(decoded.convert("RGB"), buffer.getvalue(), settings)
