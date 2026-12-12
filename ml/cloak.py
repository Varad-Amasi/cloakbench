
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from ml.contracts import (
    CanonicalImage,
    EncoderHandle,
    ProtectionPreset,
    ProtectionResult,
    ProtectionMethod,
    ProgressCallback,
    ProtectionError,
)
from ml.losses import compute_loss


def image_to_tensor(
    image: Image.Image,
    device: str,
) -> Tensor:
    """Convert RGB image to a tensor in [0, 1]."""

    pixels = np.array(image, dtype=np.float32) / 255.0

    return (
        torch.from_numpy(pixels)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )


def prepare_encoder_input(image: Tensor) -> Tensor:
    """Pad dimensions and normalize to [-1, 1]."""

    height, width = image.shape[-2:]

    pad_height = (-height) % 8
    pad_width = (-width) % 8

    if pad_height or pad_width:
        image = F.pad(
            image,
            (0, pad_width, 0, pad_height),
            mode="replicate",
        )

    return image * 2.0 - 1.0


def configuration_digest(
    preset: ProtectionPreset,
    encoder: EncoderHandle,
    method: str,
) -> str:

    config = {
        "algorithm_version": "conventional-v1",
        "method": method,
        "preset": asdict(preset),
        "model_id": encoder.model_id,
        "model_revision": encoder.revision,
    }

    encoded = json.dumps(
        config,
        sort_keys=True,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def protect(
    image: CanonicalImage,
    preset: ProtectionPreset,
    method: ProtectionMethod,
    encoder: EncoderHandle,
    progress: ProgressCallback | None = None,
) -> ProtectionResult:
    """Generate a bounded experimental image cloak."""

    if method != "conventional":
        raise ProtectionError(
            "UNSUPPORTED_METHOD",
            f"Method not implemented: {method}",
        )

    if image.image.mode != "RGB":
        raise ProtectionError(
            "INVALID_IMAGE_MODE",
            "Expected canonical RGB image.",
        )

    if (
        type(preset.max_pixel_change) is not int
        or not 1 <= preset.max_pixel_change <= 8
        or type(preset.iterations) is not int
        or not 1 <= preset.iterations <= 200
        or not math.isfinite(preset.fidelity_weight)
        or preset.fidelity_weight < 0
    ):
        raise ProtectionError(
            "INVALID_PRESET",
            "Invalid protection configuration.",
        )

    start = time.perf_counter()

    original = image_to_tensor(
        image.image,
        encoder.device,
    )

    epsilon = preset.max_pixel_change / 255.0
    step_size = 1.0 / 255.0

    # Compute the original representation once.
    with torch.no_grad():
        original_latent = encoder.encode(
            prepare_encoder_input(original)
        ).detach()

    # Deterministic initialization.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(preset.seed)

    noise = torch.rand(
        original.shape,
        generator=generator,
        dtype=torch.float32,
    ).to(encoder.device)

    noise = (noise * 2.0 - 1.0) * epsilon

    candidate = (original + noise).clamp(0, 1)

    # Iterative bounded optimization.
    for iteration in range(preset.iterations):

        candidate = candidate.detach().requires_grad_(True)

        candidate_latent = encoder.encode(
            prepare_encoder_input(candidate)
        )

        losses = compute_loss(
            original=original,
            candidate=candidate,
            original_latent=original_latent,
            candidate_latent=candidate_latent,
            fidelity_weight=preset.fidelity_weight,
        )

        gradient = torch.autograd.grad(
            losses.total,
            candidate,
        )[0]

        if not torch.isfinite(gradient).all().item():
            raise ProtectionError(
                "NONFINITE_GRADIENT",
                "Optimization produced invalid gradients.",
            )

        with torch.no_grad():

            candidate = candidate - step_size * gradient.sign()

            # Enforce maximum permitted disturbance.
            delta = (candidate - original).clamp(
                -epsilon,
                epsilon,
            )

            # Keep RGB values in the valid range.
            candidate = (original + delta).clamp(0, 1)

        if progress is not None:
            progress(
                "optimization",
                iteration + 1,
                preset.iterations,
            )

    # Convert to actual 8-bit pixel values.
    original_pixels = np.array(
        image.image,
        dtype=np.int16,
    )

    protected_pixels = (
        candidate.detach()
        .squeeze(0)
        .permute(1, 2, 0)
        .mul(255)
        .round()
        .clamp(0, 255)
        .cpu()
        .numpy()
        .astype(np.int16)
    )

    # Verify integer pixel bounds after quantization.
    protected_pixels = np.clip(
        protected_pixels,
        original_pixels - preset.max_pixel_change,
        original_pixels + preset.max_pixel_change,
    )

    protected_pixels = np.clip(
        protected_pixels,
        0,
        255,
    ).astype(np.uint8)

    actual_max_change = int(
        np.abs(
            protected_pixels.astype(np.int16)
            - original_pixels
        ).max()
    )

    if actual_max_change > preset.max_pixel_change:
        raise ProtectionError(
            "PIXEL_BOUND_VIOLATION",
            "Output exceeds the configured pixel bound.",
        )

    if actual_max_change == 0:
        raise ProtectionError(
            "EMPTY_PERTURBATION",
            "Optimization produced no pixel changes.",
        )

    protected_image = Image.fromarray(protected_pixels)

    elapsed = time.perf_counter() - start

    return ProtectionResult(
        image=protected_image,
        method=method,
        preset=preset,
        model_revision=encoder.revision,
        config_digest=configuration_digest(
            preset,
            encoder,
            method,
        ),
        elapsed_seconds=elapsed,
        device=encoder.device,
        max_pixel_change=actual_max_change,
    )
