
from __future__ import annotations

from collections.abc import Mapping

import torch
from diffusers import AutoencoderKL
from torch import Tensor

from ml.contracts import ProtectionError
from ml.device import resolve_device


class VAEEncoder:
    """Frozen pretrained VAE encoder."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        device: str = "cuda",
        *,
        local_files_only: bool = False,
    ):
        self.model_id = model_id
        self.revision = revision
        self.device = resolve_device(device)

        self.model = AutoencoderKL.from_pretrained(
            model_id,
            revision=revision,
            use_safetensors=True,
            local_files_only=local_files_only,
            torch_dtype=torch.float32,
        ).to(self.device)

        self.model.eval()
        self.model.requires_grad_(False)

    def encode(self, image: Tensor) -> Tensor:
        """Encode normalized RGB images into latent representations."""

        if image.ndim != 4 or image.shape[1] != 3:
            raise ProtectionError(
                "INVALID_TENSOR_SHAPE",
                "Expected image tensor with shape [B, 3, H, W].",
            )

        height, width = image.shape[-2:]

        if height < 8 or width < 8 or height % 8 or width % 8:
            raise ProtectionError(
                "INVALID_IMAGE_DIMENSIONS",
                "Image dimensions must be positive multiples of 8.",
            )

        image = image.to(
            device=self.device,
            dtype=torch.float32,
        )

        latent = self.model.encode(image).latent_dist.mean

        return latent

    def parameters_frozen(self) -> bool:
        return all(
            not parameter.requires_grad
            for parameter in self.model.parameters()
        )


def load_encoder(
    model_spec: Mapping,
    device: str = "cuda",
) -> VAEEncoder:
    """Load the configured pretrained encoder."""

    return VAEEncoder(
        model_id=model_spec["model_id"],
        revision=model_spec["revision"],
        device=device,
    )
