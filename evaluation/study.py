"""Offline handoff for frozen inputs and approved single-image editor callables."""

import math
import re
import struct
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
from PIL import Image

from evaluation.benchmark import (
    json_metrics,
    make_mask,
    measurements,
    png,
    process_rows,
    read,
    save,
    verified_rows,
    write,
)
from evaluation.final import grid, plan_study
from evaluation.manifest import ROOT, digest
from evaluation.metrics import measure
from evaluation.transforms import transform


def freeze(learned, v2_revision, inputs, performance=None):
    """Bind a separately reviewed set of PNG byte hashes to the proposed settings."""
    if not v2_revision or not learned or learned.get("preset") != "standard":
        raise ValueError(
            "Both frozen candidates and the matched standard preset are required"
        )
    proposal = plan_study(learned, v2_revision)
    spec = {
        k: v
        for k, v in proposal.items()
        if k not in ("planned_trials", "trials", "frozen_config_digest")
    }
    if set(inputs) != set(spec["images"]) or any(
        set(group) != set(spec["methods"])
        or any(not re.fullmatch("[0-9a-f]{64}", v) for v in group.values())
        for group in inputs.values()
    ):
        raise ValueError("Incomplete matched inputs")
    if performance is not None:
        if set(performance) != set(inputs):
            raise ValueError("Missing performance records")
        for image, arms in performance.items():
            if set(arms) != set(inputs[image]):
                raise ValueError("Missing performance arm")
            for record in arms.values():
                if set(record) != {"seconds", "peak_allocated_mib"} or any(
                    v is not None
                    and (type(v) not in (float, int) or not math.isfinite(v) or v < 0)
                    for v in record.values()
                ):
                    raise ValueError("Invalid performance measurement")
        spec["performance"] = performance
    return grid(spec | {"stage": "frozen", "sources": inputs})


def prepare(folder, spec, source, rubric, perceptual):
    if digest(rubric) != spec["rubric_sha256"]:
        raise ValueError("Scoring protocol mismatch")
    (folder / "inputs").mkdir()
    (folder / "blind").mkdir()
    rows = []
    for image_id, expected in spec["images"].items():
        candidates = {}
        for method in spec["methods"]:
            data = source(image_id, method)
            if digest(data) != spec["sources"][image_id][method]:
                raise ValueError("Source hash mismatch")
            with Image.open(BytesIO(data), formats=("PNG",)) as image:
                if image.mode != "RGB" or image.is_animated or image.size != (256, 256):
                    raise ValueError("Invalid saved input")
                candidates[method] = image.copy()
        clean = candidates["C1"]
        if digest(struct.pack(">II", *clean.size) + clean.tobytes()) != expected:
            raise ValueError("Unexpected clean source")
        for method, image in candidates.items():
            if (
                method != "C1"
                and not 0
                < measure(clean, image)["max_pixel_change"]
                <= spec["preset"]["max_pixel_change"]
            ):
                raise ValueError("Invalid candidate pixel bound")
        prepared = {}
        for condition in spec["conditions"]:
            variants = {k: transform(v, condition) for k, v in candidates.items()}
            for method, item in variants.items():
                if item.settings != spec["transforms"][condition]:
                    raise ValueError("Transform settings changed")
                name = (
                    "inputs/"
                    + digest(item.encoded)
                    + (".jpg" if item.settings["codec"] == "JPEG" else ".png")
                )
                write(folder / name, item.encoded)
                prepared[condition, method] = {
                    "input": name,
                    "input_sha256": digest(item.encoded),
                    "source_rgb_sha256": digest(candidates[method].tobytes()),
                    "residual": json_metrics(
                        measure(variants["C1"].image, item.image, perceptual=perceptual)
                    ),
                    "degradation": json_metrics(
                        measure(candidates[method], item.image, perceptual=perceptual)
                    ),
                }
        for trial in spec["trials"]:
            if trial["image_id"] != image_id:
                continue
            method = trial["method_id"]
            rows.append(
                trial
                | prepared[trial["condition_id"], method]
                | {
                    "checkpoint_id": spec["checkpoint"]["checkpoint_id"]
                    if method == "C5"
                    else None,
                    "status": "pending",
                    "attempts": [],
                    "reason": None,
                    "outcome": "unknown",
                }
            )
    write(folder / "mask.png", png(make_mask(spec)))
    write(folder / "rubric.md", rubric)
    save(folder / "ledger.json", rows)
    save(
        folder / "run_manifest.json",
        spec
        | {
            "measurements_sha256": measurements(rows),
            "inputs": {r["trial_id"]: r["input_sha256"] for r in rows},
        },
    )


def run_study(
    folder,
    spec,
    learned,
    source,
    editors,
    perceptual,
    *,
    approved_digest,
    limit=None,
    secondary_blocker=None,
):
    """Caller supplies the jointly approved digest and Member 1's trusted adapters."""
    if (
        spec.get("stage") != "frozen"
        or spec["frozen_config_digest"] != approved_digest
        or perceptual is None
    ):
        raise ValueError("Frozen approval and quality metric required")
    if (
        freeze(learned, spec["v2_revision"], spec["sources"], spec.get("performance"))
        != spec
    ):
        raise ValueError("Frozen study changed")
    missing = set(spec["editors"]) - set(editors)
    if missing and (
        missing != {"secondary_editor"}
        or not secondary_blocker
        or not secondary_blocker.strip()
    ):
        raise ValueError("Document secondary editor blocker")
    if set(editors) - set(spec["editors"]) or any(
        getattr(editors[k], "revision", None) != v["revision"]
        for k, v in spec["editors"].items()
        if k in editors
    ):
        raise ValueError("Editor revision mismatch")
    (ROOT / "runtime").mkdir(exist_ok=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(ROOT / "runtime/app.sqlite.lock", timeout=0),
        FileLock(folder.with_suffix(".prepare.lock"), timeout=0),
    ):
        if not (folder / "run_manifest.json").exists():
            if folder.exists() and any(folder.iterdir()):
                raise ValueError("Existing evidence without manifest")
            rubric = (
                (ROOT / "docs/phase5-scoring.md").read_text(encoding="utf8").encode()
            )
            with TemporaryDirectory(dir=folder.parent) as temp:
                staged = Path(temp) / "study"
                staged.mkdir()
                prepare(staged, spec, source, rubric, perceptual)
                verified_rows(staged)
                if folder.exists():
                    folder.rmdir()
                staged.rename(folder)
        if (
            read(folder / "run_manifest.json")["frozen_config_digest"]
            != approved_digest
        ):
            raise ValueError("Wrong study directory")
        with FileLock(folder / "run.lock", timeout=0):
            rows = verified_rows(folder)
            save(
                folder / "editor_blockers.json",
                {"secondary_editor": secondary_blocker} if missing else {},
            )
            return process_rows(folder, spec, rows, editors, limit)
