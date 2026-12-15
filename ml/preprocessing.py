
from __future__ import annotations

import hashlib
import struct
import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageCms, ImageOps

from ml.contracts import (
    CanonicalImage,
    ImageGeometry,
    PreprocessConfig,
    ProtectionError,
)

DEFAULT_CONFIG = PreprocessConfig()


def compute_pixel_hash(image: Image.Image) -> str:
    """Hash decoded RGB pixels and image dimensions."""

    digest = hashlib.sha256()
    digest.update(struct.pack(">II", image.width, image.height))
    digest.update(image.tobytes())

    return digest.hexdigest()


def prepare_image(
    input_path: str | Path,
    config: PreprocessConfig = DEFAULT_CONFIG,
) -> CanonicalImage:
    """Convert an input image into the canonical ML format."""

    input_path = Path(input_path)

    if not input_path.is_file():
        raise ProtectionError(
            "IMAGE_NOT_FOUND",
            "Input image does not exist.",
        )

    try:
        with Image.open(input_path) as source:
            return canonicalize(source, config)
    except (OSError, ValueError, Image.DecompressionBombError, ImageCms.PyCMSError) as exc:
        raise ProtectionError(
            "INVALID_IMAGE", "Unable to decode input image."
        ) from exc


def canonicalize(
    source: Image.Image,
    config: PreprocessConfig = DEFAULT_CONFIG,
) -> CanonicalImage:
    """Use identical orientation, color and resizing rules for files and uploads."""
    if config.max_long_edge <= 0:
        raise ProtectionError("INVALID_CONFIG", "Maximum image dimension must be positive.")
    if getattr(source, "is_animated", False):
        raise ProtectionError("UNSUPPORTED_IMAGE", "Animated images are not supported.")

    image = ImageOps.exif_transpose(source)
    alpha = None
    if "A" in image.getbands() or "transparency" in image.info:
        alpha = image.convert("RGBA").getchannel("A")
    profile = image.info.get("icc_profile")
    if profile:
        color = image if image.mode in ("CMYK", "L") else image.convert("RGB")
        image = ImageCms.profileToProfile(
            color, BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB"
        )
    else:
        image = image.convert("RGB")
    if alpha is not None:
        image = Image.composite(image, Image.new("RGB", image.size, "white"), alpha)

    source_width, source_height = image.size

    longest_edge = max(image.size)

    if longest_edge > config.max_long_edge:
        scale = config.max_long_edge / longest_edge

        new_width = max(1, round(image.width * scale))
        new_height = max(1, round(image.height * scale))

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS,
        )

    # Reconstruct without original metadata.
    image = Image.frombytes(
        "RGB", image.size, image.tobytes()
    )

    geometry = ImageGeometry(
        source_width=source_width,
        source_height=source_height,
        width=image.width,
        height=image.height,
        resized=image.size != (source_width, source_height),
    )

    return CanonicalImage(
        asset_id=str(uuid.uuid4()),
        image=image,
        pixel_sha256=compute_pixel_hash(image),
        geometry=geometry,
        color_mode="RGB",
    )
