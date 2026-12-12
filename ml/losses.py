
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor

from ml.contracts import ProtectionError


@dataclass
class LossResult:
    total: Tensor
    latent_distance: Tensor
    fidelity_loss: Tensor


def latent_distance(
    original_latent: Tensor,
    candidate_latent: Tensor,
) -> Tensor:
    """Measure MSE between latent representations."""

    if original_latent.shape != candidate_latent.shape:
        raise ProtectionError(
            "LATENT_SHAPE_MISMATCH",
            "Latent dimensions must match.",
        )

    return F.mse_loss(
        candidate_latent,
        original_latent.detach(),
    )


def fidelity_loss(
    original: Tensor,
    candidate: Tensor,
) -> Tensor:
    """Measure pixel MSE on images in the [0, 1] range."""

    if original.shape != candidate.shape:
        raise ProtectionError(
            "IMAGE_SHAPE_MISMATCH",
            "Image dimensions must match.",
        )

    return F.mse_loss(
        candidate,
        original.detach(),
    )


def compute_loss(
    original: Tensor,
    candidate: Tensor,
    original_latent: Tensor,
    candidate_latent: Tensor,
    fidelity_weight: float,
) -> LossResult:
    """Calculate the combined research objective."""

    if (
        not math.isfinite(fidelity_weight)
        or fidelity_weight < 0
    ):
        raise ProtectionError(
            "INVALID_FIDELITY_WEIGHT",
            "Fidelity weight must be finite and nonnegative.",
        )

    distance = latent_distance(
        original_latent,
        candidate_latent,
    )

    fidelity = fidelity_loss(
        original,
        candidate,
    )

    total = -distance + fidelity_weight * fidelity

    if not torch.isfinite(total).item():
        raise ProtectionError(
            "NONFINITE_LOSS",
            "Loss calculation produced an invalid value.",
        )

    return LossResult(
        total=total,
        latent_distance=distance,
        fidelity_loss=fidelity,
    )
