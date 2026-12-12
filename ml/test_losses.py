
import torch

from ml.losses import compute_loss


def main():
    original = torch.zeros(1, 3, 8, 8)

    candidate = torch.full_like(
        original, 0.02
    ).requires_grad_(True)

    original_latent = torch.zeros(1, 4, 1, 1)

    candidate_latent = torch.full_like(
        original_latent, 0.5
    ).requires_grad_(True)

    result = compute_loss(
        original=original,
        candidate=candidate,
        original_latent=original_latent,
        candidate_latent=candidate_latent,
        fidelity_weight=10.0,
    )

    result.total.backward()

    assert torch.isfinite(result.total)
    assert candidate.grad is not None
    assert candidate_latent.grad is not None

    assert abs(
        result.latent_distance.item() - 0.25
    ) < 1e-6

    assert abs(
        result.fidelity_loss.item() - 0.0004
    ) < 1e-6

    assert abs(
        result.total.item() - (-0.246)
    ) < 1e-6

    print("Latent distance:", result.latent_distance.item())
    print("Fidelity loss:", result.fidelity_loss.item())
    print("Total loss:", result.total.item())
    print("Image gradients:", candidate.grad is not None)
    print("Latent gradients:", candidate_latent.grad is not None)
    print("ALL LOSS TESTS PASSED")


if __name__ == "__main__":
    main()
