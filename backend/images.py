"""Bounded upload decoding and lossless artifact verification."""

from dataclasses import asdict
from io import BytesIO

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from ml.contracts import ProtectionError
from ml.preprocessing import canonicalize

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000


def png(image):
    out = BytesIO()
    Image.frombytes("RGB", image.size, image.tobytes()).save(out, "PNG")
    return out.getvalue()


def decode(data):
    with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ProtectionError("TOO_LARGE", "Image exceeds 16 megapixels.")
        canonical = canonicalize(source)
        return png(canonical.image), {
            **asdict(canonical.geometry),
            "pixel_sha256": canonical.pixel_sha256,
            "color_mode": canonical.color_mode,
        }


def difference_map(source, result):
    """Match the V1 smoke diagnostic, amplifying the largest channel delta."""
    with Image.open(BytesIO(source)) as a, Image.open(BytesIO(result)) as b:
        delta = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))
    pixels = np.clip(delta.max(axis=2) * 30, 0, 255).astype(np.uint8)
    return png(Image.fromarray(pixels).convert("RGB"))


def verify(original, data, result, preset):
    with Image.open(BytesIO(data), formats=("PNG",)) as saved:
        if saved.mode != "RGB" or saved.size != original.size:
            raise ProtectionError("INVALID_OUTPUT", "Unexpected PNG geometry.")
        a, b = np.asarray(original), np.asarray(saved)
    delta = np.abs(a.astype(np.float64) - b)
    peak = int(delta.max())
    if not 0 < peak <= preset.max_pixel_change or peak != result.max_pixel_change:
        raise ProtectionError("INVALID_OUTPUT", "Unexpected pixel change.")
    mse = float(np.mean(delta**2))
    return {
        "method": result.method,
        "preset": asdict(preset),
        "model_revision": result.model_revision,
        "config_digest": result.config_digest,
        "elapsed_seconds": result.elapsed_seconds,
        "device": result.device,
        "max_pixel_change": peak,
        "mean_pixel_change": float(delta.mean()),
        "psnr_db": float(10 * np.log10(255**2 / mse)),
        "ssim": float(structural_similarity(a, b, channel_axis=2, data_range=255))
        if min(original.size) >= 7
        else None,
    }
