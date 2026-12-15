
import time

import torch
from diffusers import AutoencoderKL


def main():
    MODEL_ID = "stabilityai/sd-vae-ft-mse"
    REVISION = "2ab84b8f06cbdc4d3d487da262f7c20ba31ac16f"
    DEVICE = "cuda"

    torch.manual_seed(42)

    print("Loading pretrained VAE...")

    start = time.perf_counter()

    vae = AutoencoderKL.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        use_safetensors=True,
        torch_dtype=torch.float32
    ).to(DEVICE)

    vae.eval()
    vae.requires_grad_(False)

    torch.cuda.synchronize()

    print("Model loaded successfully")
    print("Loading time:", round(time.perf_counter() - start, 2), "seconds")

    # Synthetic input for testing
    image = torch.rand(1, 3, 512, 512, device=DEVICE)
    image = image * 2 - 1
    image.requires_grad_(True)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    # Encoder forward pass
    latent = vae.encode(image).latent_dist.mean

    # Basic differentiation test
    loss = latent.square().mean()
    loss.backward()

    torch.cuda.synchronize()

    print("\n--- Encoder Smoke Test ---")
    print("Input shape:", image.shape)
    print("Latent shape:", latent.shape)
    print("Input gradients available:", image.grad is not None)
    print("Finite gradients:", torch.isfinite(image.grad).all().item())
    print("Nonzero gradients:", image.grad.abs().max().item() > 0)
    print("Parameters frozen:", all(
        not p.requires_grad for p in vae.parameters()
    ))
    print("Model gradients absent:", all(
        p.grad is None for p in vae.parameters()
    ))
    print("Execution time:", round(time.perf_counter() - start, 3), "seconds")
    print("Peak allocated VRAM (MB):", round(
        torch.cuda.max_memory_allocated() / 1024**2, 2
    ))
    print("Peak reserved VRAM (MB):", round(
        torch.cuda.max_memory_reserved() / 1024**2, 2
    ))


if __name__ == "__main__":
    main()
