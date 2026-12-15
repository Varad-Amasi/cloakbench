"""Allowlist and deterministic trial identities for the development pilot."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import yaml
from PIL import Image

from evaluation.transforms import transform

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def plan(*, lpips=True, baselines=None):
    config = ROOT / "configs"
    spec = json.loads((config / "phase3.json").read_text(encoding="utf8"))
    models = yaml.safe_load((config / "models.yaml").read_text(encoding="utf-8-sig"))
    presets = yaml.safe_load(
        (config / "protection.yaml").read_text(encoding="utf-8-sig")
    )
    spec["preset"] = presets["presets"]["standard"]
    spec["editor"] = models["primary_editor"]
    spec["surrogate"] = models["surrogate"]
    if (
        spec["editor_id"] != "primary_editor"
        or spec["split"] != "development"
        or (
            spec["geometry"] != [spec["editor"]["resolution"]] * 2
            or spec["editor"].get("held_out")
            or spec["editor"]["model_id"] == models["secondary_editor"]["model_id"]
        )
    ):
        raise ValueError(
            "Only the primary development editor and native geometry are allowed"
        )
    spec["metrics"] = {
        "lpips": "alex" if lpips else None,
        "range": 255,
        "channels": "RGB",
        "ssim_window": 7,
        "lpips_range": [-1, 1],
    }
    spec["rubric_sha256"] = digest(
        (ROOT / "docs/phase3-rubric.md").read_text(encoding="utf8").encode()
    )
    spec["versions"] = {
        p: version(p)
        for p in (
            "numpy",
            "Pillow",
            "scikit-image",
            "lpips",
            "diffusers",
            "torch",
            "torchvision",
            "transformers",
            "accelerate",
        )
    }
    spec["code"] = {
        path.relative_to(ROOT).as_posix(): digest(
            path.read_text(encoding="utf-8-sig").encode()
        )
        for directory in ("ml", "evaluation")
        for path in sorted((ROOT / directory).glob("*.py"))
    }
    spec["transforms"] = {
        condition: transform(
            Image.new("RGB", tuple(spec["geometry"])), condition
        ).settings
        for condition in spec["conditions"]
    }
    if baselines is not None:
        spec["baselines"] = baselines
    return trial_grid(spec)


def trial_grid(spec):
    if (
        spec["conditions"] != ["T0", "T1"]
        or spec["methods"]
        != {"C1": "clean", "C2": "random_noise", "C3": "conventional"}
        or list(spec["pixel_sha256"]) != [f"DEV{i:03}" for i in range(1, 5)]
    ):
        raise ValueError("Unexpected development trial grid")
    config_digest = fingerprint(spec)
    trials = []
    for image_id in spec["pixel_sha256"]:
        for condition in spec["conditions"]:
            for method in spec["methods"]:
                row = {
                    key: spec[key]
                    for key in ("editor_id", "task_id", "seed_slot", "seed")
                }
                row.update(
                    image_id=image_id,
                    condition_id=condition,
                    method_id=method,
                    frozen_config_digest=config_digest,
                )
                trials.append({"trial_id": fingerprint(row), **row})
    if len({row["trial_id"] for row in trials}) != 24:
        raise ValueError("Expected a grid of 24 unique development trials")
    return {
        **spec,
        "frozen_config_digest": config_digest,
        "planned_trials": len(trials),
        "trials": trials,
    }
