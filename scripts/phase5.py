"""Versioned local synthetic dataset preparation and disjointness checks."""

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
from collections import Counter
from io import BytesIO
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.fft import dctn

from scripts.scenes import scene

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/phase5.json").read_bytes())

# Preserve synthetic-v1 seeds independently of split order and later expansions.
# Each tuple gives the original offset, original count and expansion offset.
SEEDS = {
    "train": (0, 200, 10000),
    "validation": (200, 40, 20000),
    "locked_test": (244, 12, 30000),
    "fixtures": (256, 4, 40000),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def register(root, split, image_id, family, seed):
    if split not in CONFIG["counts"] or not re.fullmatch("[A-Za-z0-9_-]+", image_id):
        raise ValueError("Invalid split or ID")
    if not family.strip() or type(seed) is not int:
        raise ValueError("Missing provenance")
    name = f"{split}/{image_id}.png"
    path = root / name
    if path.resolve() != root.resolve() / name:
        raise ValueError("Unexpected image location")
    size = 512 if split == "development" else 256
    with Image.open(path, formats=("PNG",)) as image:
        if image.size != (size, size) or image.mode != "RGB" or image.is_animated:
            raise ValueError("Expected a single canonical RGB PNG")
        pixels = sha(struct.pack(">II", size, size) + image.tobytes())
    return {
        "image_id": image_id,
        "split": split,
        "source_family": family,
        "source_reference": "ml.generate_dev_dataset"
        if split == "development"
        else "scripts.scenes",
        "source_type": CONFIG["source_type"],
        "license": CONFIG["license"],
        "generation_settings": {"seed": seed},
        "width": size,
        "height": size,
        "relative_path": name,
        "pixel_sha256": pixels,
        "file_sha256": sha(path.read_bytes()),
        "bytes": path.stat().st_size,
    }


def verify_record(root, row):
    expected = register(
        root,
        row["split"],
        row["image_id"],
        row["source_family"],
        row["generation_settings"]["seed"],
    )
    if row != expected:
        raise ValueError("Manifest or file integrity failure")


def audit(root, rows):
    groups = {}
    signatures = {}
    exact, near = [], []
    pairs = 0
    for row in rows:
        key, split = row["image_id"], row["split"]
        if key in signatures:
            raise ValueError("Duplicate image ID")
        verify_record(root, row)
        groups.setdefault(row["source_family"], set()).add(split)
        with Image.open(root / row["relative_path"]) as image:
            small = image.resize((32, 32), Image.Resampling.LANCZOS)
            rgb = np.asarray(small, dtype=float)
            coeff = dctn(np.asarray(small.convert("L"), dtype=float), norm="ortho")[
                :8, :8
            ].flatten()[1:]
            bits = np.packbits(coeff > np.median(coeff))
            phash = int.from_bytes(bits.tobytes(), "big")
        for other, (previous, old_hash, old_rgb) in signatures.items():
            if split == previous["split"]:
                continue
            pairs += 1
            if previous["pixel_sha256"] == row["pixel_sha256"]:
                exact.append([other, key])
            elif (old_hash ^ phash).bit_count() <= 4 or np.mean(
                (rgb - old_rgb) ** 2
            ) <= 36:
                near.append([other, key])
        signatures[key] = (row, phash, rgb)
    return {
        "pairs": pairs,
        "families": sorted(k for k, v in groups.items() if len(v) > 1),
        "exact": exact,
        "near": near,
    }


def encode(value):
    return json.dumps(value, sort_keys=True, indent=2).encode()


def generate(root):
    development = json.loads((ROOT / "configs/phase3.json").read_bytes())
    rows = []
    for split, count in CONFIG["counts"].items():
        (root / split).mkdir()
        if split == "development":
            with TemporaryDirectory() as temp:
                subprocess.run(
                    [sys.executable, str(ROOT / "ml/generate_dev_dataset.py")],
                    cwd=temp,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                for key, expected in development["pixel_sha256"].items():
                    data = (Path(temp) / f"runtime/development/{key}.png").read_bytes()
                    (root / split / f"{key}.png").write_bytes(data)
                    row = register(
                        root,
                        split,
                        key,
                        "disk-and-block",
                        development["generator_seed"],
                    )
                    if row["pixel_sha256"] != expected:
                        raise ValueError("Development source changed")
                    rows.append(row)
            continue
        start, original, extra = SEEDS[split]
        if count > original + 10000:
            raise ValueError("Split exceeds reserved seed range")
        for i in range(count):
            seed = CONFIG["seed"] + (
                start + i if i < original else extra + i - original
            )
            key = f"{split}-{i + 1:03}"
            family, image = scene(split, seed)
            image.save(root / split / f"{key}.png")
            rows.append(register(root, split, key, family, seed))
    return rows


def summary(rows):
    counts = dict(Counter(row["split"] for row in rows))
    if counts != CONFIG["counts"]:
        raise ValueError("Unexpected split counts")
    return {
        "counts": counts,
        "split_sha256": {
            split: sha(encode([r for r in rows if r["split"] == split]))
            for split in counts
        },
        "image_bytes": sum(r["bytes"] for r in rows),
    }


def build(destination, expected=None):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "dataset"
        root.mkdir()
        rows = generate(root)
        report = audit(root, rows)
        if report["families"] or report["exact"] or report["near"]:
            raise ValueError(f"Unresolved cross-split overlap: {report}")
        protocol = (ROOT / CONFIG["protocol"]).read_text(encoding="utf8").encode()
        manifest = {
            "policy": CONFIG,
            "records": rows,
            "pilot": [r["image_id"] for r in rows if r["split"] == "train"][
                : CONFIG["pilot_size"]
            ],
            "locked_ids": [r["image_id"] for r in rows if r["split"] == "locked_test"],
            "scoring_sha256": sha(protocol),
            "overlap_sha256": sha(encode(report)),
            "generators": {
                p: sha((ROOT / p).read_text(encoding="utf-8-sig").encode())
                for p in ("ml/generate_dev_dataset.py", "scripts/scenes.py")
            },
        }
        (root / "scoring.md").write_bytes(protocol)
        (root / "overlap.json").write_bytes(encode(report))
        (root / "manifest.json").write_bytes(encode(manifest))
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        if size > CONFIG["storage_budget_bytes"]:
            raise ValueError("Storage budget exceeded")
        lock = {
            "version": CONFIG["version"],
            "manifest_sha256": sha(encode(manifest)),
            "total_bytes": size,
            **summary(rows),
        }
        if expected is not None and lock != expected:
            raise ValueError("Version differs from the published lock")
        root.rename(destination)
        return lock


def read_manifest(root, lock):
    data = (root / "manifest.json").read_bytes()
    if sha(data) != lock["manifest_sha256"]:
        raise ValueError("Manifest changed")
    manifest = json.loads(data)
    if manifest["policy"] != CONFIG or lock["version"] != CONFIG["version"]:
        raise ValueError("Policy or dataset version changed")
    stats = summary(manifest["records"])
    if any(lock.get(k) != v for k, v in stats.items()):
        raise ValueError("Split digest mismatch")
    protocol = (ROOT / CONFIG["protocol"]).read_text(encoding="utf8").encode()
    if (
        sha(protocol) != manifest["scoring_sha256"]
        or (root / "scoring.md").read_bytes() != protocol
    ):
        raise ValueError("Scoring protocol changed")
    return manifest


def verify(root, lock):
    manifest = read_manifest(root, lock)
    for name, expected in manifest["generators"].items():
        if sha((ROOT / name).read_text(encoding="utf-8-sig").encode()) != expected:
            raise ValueError("Generator changed")
    rows = manifest["records"]
    expected_files = {"manifest.json", "overlap.json", "scoring.md"} | {
        row["relative_path"] for row in rows
    }
    files = {
        p.relative_to(root).as_posix(): p
        for p in root.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    if files.keys() != expected_files or any(p.is_symlink() for p in files.values()):
        raise ValueError("Dataset inventory differs from manifest")
    size = sum(p.stat().st_size for p in files.values())
    if size != lock.get("total_bytes") or size > CONFIG["storage_budget_bytes"]:
        raise ValueError("Dataset size differs from lock or exceeds budget")
    report = audit(root, rows)
    if (
        sha(encode(report)) != manifest["overlap_sha256"]
        or encode(report) != (root / "overlap.json").read_bytes()
    ):
        raise ValueError("Overlap report changed")
    return summary(rows)


def load_split(root, split, lock):
    """Yield canonical RGB data only for the explicitly requested learning split."""
    if split not in ("pilot", "train", "validation"):
        raise ValueError("Unavailable learning split")
    manifest = read_manifest(root, lock)
    target = "train" if split == "pilot" else split
    for row in manifest["records"]:
        if row["split"] != target or (
            split == "pilot" and row["image_id"] not in manifest["pilot"]
        ):
            continue
        path = root / row["relative_path"]
        if path.resolve() != root.resolve() / target / (row["image_id"] + ".png"):
            raise ValueError("Invalid learning image path")
        data = path.read_bytes()
        if sha(data) != row["file_sha256"]:
            raise ValueError("Learning image changed")
        with Image.open(BytesIO(data)) as image:
            sample = image.copy()
        yield row["image_id"], sample


def batches(root, split, lock, batch_size):
    """Raw RGB transport batches. Model-specific normalization belongs to training."""
    for group in batched(load_split(root, split, lock), batch_size):
        ids, images = zip(*group, strict=True)
        yield ids, np.stack([np.asarray(image) for image in images])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "verify"])
    args = parser.parse_args()
    root = ROOT / "data" / CONFIG["version"]
    lock = json.loads((ROOT / "configs/phase5-lock.json").read_bytes())
    try:
        if args.action == "build":
            if root.exists():
                parser.error(
                    "Dataset already exists. Use verify or create a new version."
                )
            build(root, lock)
        print(json.dumps(verify(root, lock), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
