
from __future__ import annotations

import sys
from pathlib import Path

import yaml

from ml.contracts import (
    ProtectionError,
    ProtectionPreset,
)

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "protection.yaml"
)


def valid_preset(preset: ProtectionPreset) -> bool:
    weight = preset.fidelity_weight
    return (
        preset.name in ("low", "standard", "high")
        and type(preset.max_pixel_change) is int
        and 1 <= preset.max_pixel_change <= 8
        and type(preset.iterations) is int
        and 1 <= preset.iterations <= 200
        and type(weight) in (int, float)
        and 0 <= weight <= sys.float_info.max
        and type(preset.seed) is int
        and 0 <= preset.seed < 2**64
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

        if not valid_preset(ProtectionPreset(name, max_change, iterations, weight, seed)):
            raise ValueError("Invalid preset values")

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
