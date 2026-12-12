
from __future__ import annotations

import torch

from ml.contracts import ProtectionError


def resolve_device(requested: str = "auto") -> str:
    """Resolve the requested computation device."""

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ProtectionError(
                "CUDA_UNAVAILABLE",
                "CUDA was requested but is unavailable.",
            )
        return "cuda"

    if requested == "cpu":
        return "cpu"

    raise ProtectionError(
        "INVALID_DEVICE",
        f"Unsupported device: {requested}",
    )


def get_device_info() -> dict:
    """Return actual hardware and runtime information."""

    info = {
        "device": resolve_device(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()

        info.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "total_vram_mib": round(total / 1024**2, 2),
            "free_vram_mib": round(free / 1024**2, 2),
            "allocated_mib": round(
                torch.cuda.memory_allocated() / 1024**2, 2
            ),
            "reserved_mib": round(
                torch.cuda.memory_reserved() / 1024**2, 2
            ),
        })

    return info


def reset_peak_memory() -> None:
    """Reset GPU peak memory statistics."""

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_memory() -> dict:
    """Return peak PyTorch GPU memory measurements."""

    if not torch.cuda.is_available():
        return {
            "peak_allocated_mib": None,
            "peak_reserved_mib": None,
        }

    return {
        "peak_allocated_mib": round(
            torch.cuda.max_memory_allocated() / 1024**2, 2
        ),
        "peak_reserved_mib": round(
            torch.cuda.max_memory_reserved() / 1024**2, 2
        ),
    }


def clear_device_cache() -> None:
    """Release unused cached CUDA memory."""

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
