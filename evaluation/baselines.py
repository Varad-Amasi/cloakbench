"""Prepare matched conditions from the three saved baseline PNGs."""

import json
import struct
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from evaluation.manifest import digest
from evaluation.metrics import measure
from evaluation.transforms import Transformed, transform


@dataclass
class Prepared:
    transformed: Transformed
    source_sha256: str
    residual: dict
    degradation: dict


def baseline_hashes(root, spec):
    records = json.loads((root / "metrics.json").read_bytes())
    expected = {
        (image, spec["methods"][arm])
        for image in spec["pixel_sha256"]
        for arm in ("C2", "C3")
    }
    hashes = {}
    for row in records:
        image, method = row["image_id"], row["method"]
        if (
            (image, method) not in expected
            or row.get("pixel_hash") != spec["pixel_sha256"][image]
            or row.get("preset") != spec["preset"]
            or row.get("surrogate") != spec["surrogate"]
            or not row.get("candidate_rgb_sha256")
        ):
            raise ValueError(
                "Stale or invalid baseline metadata. Regenerate with python -m ml.prepare_dev_baselines"
            )
        expected.remove((image, method))
        hashes.setdefault(image, {})[method] = row["candidate_rgb_sha256"]
    if expected:
        raise ValueError("Incomplete baseline metadata")
    return hashes


def prepare_group(root: Path, image_id: str, spec: dict, perceptual=None):
    expected = spec["pixel_sha256"][image_id]
    sources = {}
    for method, name in spec["methods"].items():
        path = root / image_id / (name + ".png")
        with Image.open(path, formats=("PNG",)) as image:
            if (
                image.mode != "RGB"
                or list(image.size) != spec["geometry"]
                or image.is_animated
            ):
                raise ValueError(
                    f"Unexpected saved geometry or mode for {image_id}/{method}"
                )
            if (
                method == "C1"
                and digest(struct.pack(">II", *image.size) + image.tobytes())
                != expected
            ):
                raise ValueError(f"Unapproved fixture hash for {image_id}")
            if (
                method != "C1"
                and "baselines" in spec
                and digest(image.tobytes()) != spec["baselines"][image_id][name]
            ):
                raise ValueError(f"Mismatched baseline for {image_id}/{method}")
            sources[method] = image.copy()
    if sources["C2"].tobytes() == sources["C3"].tobytes():
        raise ValueError(f"Duplicate baseline for {image_id}")
    clean = sources["C1"]
    for method in ("C2", "C3"):
        peak = measure(clean, sources[method])["max_pixel_change"]
        if not 0 < peak <= spec["preset"]["max_pixel_change"]:
            raise ValueError(f"Invalid pixel bound for {image_id}/{method}")

    result = {}
    for condition in spec["conditions"]:
        transformed = {k: transform(v, condition) for k, v in sources.items()}
        for method, item in transformed.items():
            result[condition, method] = Prepared(
                item,
                digest(sources[method].tobytes()),
                measure(transformed["C1"].image, item.image, perceptual=perceptual),
                measure(sources[method], item.image, perceptual=perceptual),
            )
    return result
