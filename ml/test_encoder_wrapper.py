
import time
from pathlib import Path

import torch
import yaml

from ml.device import (
    get_peak_memory,
    reset_peak_memory,
)
from ml.encoders import load_encoder


def main():
    config = yaml.safe_load(
        Path("configs/models.yaml").read_text(
            encoding="utf-8-sig"
        )
    )

    print("Loading configured encoder...")

    encoder = load_encoder(
        config["surrogate"],
        device="cuda",
    )

    print("Model:", encoder.model_id)
    print("Device:", encoder.device)
    print("Parameters frozen:", encoder.parameters_frozen())

    torch.manual_seed(42)

    image = torch.rand(
        1, 3, 192, 256,
        device=encoder.device,
    )

    image = (image * 2 - 1).requires_grad_(True)

    reset_peak_memory()
    torch.cuda.synchronize()

    start = time.perf_counter()

    latent = encoder.encode(image)

    loss = latent.square().mean()
    loss.backward()

    torch.cuda.synchronize()

    assert latent.shape == (1, 4, 24, 32)
    assert image.grad is not None
    assert torch.isfinite(image.grad).all().item()
    assert image.grad.abs().max().item() > 0
    assert encoder.parameters_frozen()
    assert all(
        p.grad is None
        for p in encoder.model.parameters()
    )

    print("Input shape:", image.shape)
    print("Latent shape:", latent.shape)
    print("Input gradients:", image.grad is not None)
    print("Finite gradients:", True)
    print("Nonzero gradients:", True)
    print("Execution time:", round(
        time.perf_counter() - start, 3
    ), "seconds")
    print("Peak memory:", get_peak_memory())
    print("ALL ENCODER TESTS PASSED")


if __name__ == "__main__":
    main()
