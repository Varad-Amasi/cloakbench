
from __future__ import annotations

import math
from pathlib import Path

import yaml

from ml.contracts import (
    ProtectionPreset,
    ProtectionError,
)


DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "protection.yaml"
)


def load_preset(
    name: str = "standard",
    config_path: str | Path = DEFAULT_CONFIG,
) -> ProtectionPreset:
    """Load and validate a protection preset."""

    if name not in ("low", "standard", "high"):
        raise ProtectionError(
            "INVALID_PRESET",
            f"Unknown protection preset: {name}",
        )

    try:
        config = yaml.safe_load(
            Path(config_path).read_text(
                encoding="utf-8-sig"
            )
        )

        values = config["presets"][name]

        max_change = values["max_pixel_change"]
        iterations = values["iterations"]
        weight = values["fidelity_weight"]
        seed = values["seed"]

        if type(max_change) is not int:
            raise ValueError("Pixel bound must be an integer.")

        if not 1 <= max_change <= 8:
            raise ValueError("Invalid pixel-change bound.")

        if type(iterations) is not int:
            raise ValueError("Iterations must be an integer.")

        if not 1 <= iterations <= 200:
            raise ValueError("Invalid iteration count.")

        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Invalid fidelity weight.")

        if type(seed) is not int or seed < 0:
            raise ValueError("Invalid random seed.")

        return ProtectionPreset(
            name=name,
            max_pixel_change=max_change,
            iterations=iterations,
            fidelity_weight=float(weight),
            seed=seed,
        )

    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        raise ProtectionError(
            "INVALID_PRESET_CONFIG",
            f"Unable to load preset: {exc}",
        ) from exc
