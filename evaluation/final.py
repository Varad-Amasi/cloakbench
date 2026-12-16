"""Plan matched studies from frozen metadata. Planning never opens test pixels."""

import itertools
import json

import yaml
from PIL import Image

from evaluation.manifest import ROOT, digest, fingerprint
from evaluation.report import quality_summary, summarize
from evaluation.transforms import transform
from scripts.phase5 import read_manifest

ARMS = {
    "C1": "clean",
    "C2": "random_noise",
    "C3": "conventional",
    "C4": "compression_aware",
    "C5": "learned",
}


def grid(spec):
    methods = spec["methods"]
    if methods not in (ARMS, dict(list(ARMS.items())[:4])):
        raise ValueError("Expected C1–C4 or C1–C5")
    if (
        len(spec["editors"]) != 2
        or spec["conditions"] != ["T0", "T1"]
        or not spec["images"]
    ):
        raise ValueError("Invalid final grid")
    frozen = fingerprint(spec)
    rows = []
    for image, editor, condition, method in itertools.product(
        sorted(spec["images"]),
        sorted(spec["editors"]),
        spec["conditions"],
        sorted(methods),
    ):
        row = {
            "image_id": image,
            "editor_id": editor,
            "condition_id": condition,
            "method_id": method,
            "task_id": spec["task_id"],
            "seed_slot": "fixed_seed_1",
            "seed": 42,
            "frozen_config_digest": frozen,
        }
        rows.append(dict(trial_id=fingerprint(row), **row))
    if (
        len({r["trial_id"] for r in rows}) != len(rows)
        or len(rows) != len(methods) * len(spec["images"]) * 4
    ):
        raise ValueError("Invalid final grid")
    return {
        **spec,
        "planned_trials": len(rows),
        "trials": rows,
        "frozen_config_digest": frozen,
    }


def plan_study(learned=None, v2_revision=None, *, legacy=False):
    lock = json.loads((ROOT / "configs/phase5-lock.json").read_bytes())
    manifest = read_manifest(ROOT / "data" / lock["version"], lock)
    models = yaml.safe_load(
        (ROOT / "configs/models.yaml").read_text(encoding="utf-8-sig")
    )
    images = {
        r["image_id"]: r["pixel_sha256"]
        for r in manifest["records"]
        if r["split"] == "locked_test"
    }
    if set(images) != set(manifest["locked_ids"]) or len(images) != 12:
        raise ValueError("Unexpected locked set")
    checkpoint = None
    if learned and not legacy:
        if (
            not learned.get("ready")
            or learned["state"] != "frozen"
            or learned["dataset_sha256"] != lock["manifest_sha256"]
        ):
            raise ValueError("Unverified checkpoint")
        checkpoint = {
            k: learned[k]
            for k in (
                "architecture",
                "weights_sha256",
                "config_digest",
                "checkpoint_id",
                "preset",
            )
        }
    conditions = ["T0", "T1"]
    return grid(
        {
            "schema_version": 1,
            "split": "locked_test",
            "stage": "planning_only",
            "images": images,
            "dataset_sha256": lock["manifest_sha256"],
            "rubric_sha256": manifest["scoring_sha256"],
            "methods": {k: v for k, v in ARMS.items() if k != "C5" or not legacy},
            "editors": {k: models[k] for k in ("primary_editor", "secondary_editor")},
            "conditions": conditions,
            "transforms": {
                k: transform(Image.new("RGB", (256, 256)), k).settings
                for k in conditions
            },
            "task_id": "blue-mug-v1",
            "prompt": "A blue ceramic mug with a visible handle",
            "geometry": [512, 512],
            "mapping": "LANCZOS",
            "mask_rectangle": [96, 96, 415, 415],
            "v2_revision": v2_revision,
            "checkpoint": checkpoint,
            "preset": yaml.safe_load(
                (ROOT / "configs/protection.yaml").read_text(encoding="utf-8-sig")
            )["presets"]["standard"],
            "code": {
                p.relative_to(ROOT).as_posix(): digest(
                    p.read_text(encoding="utf-8-sig").encode()
                )
                for directory in ("evaluation", "ml")
                for p in (ROOT / directory).glob("*.py")
            },
        }
    )


def grouped(rows):
    results = {}
    for editor in sorted({r["editor_id"] for r in rows}):
        subset = [r for r in rows if r["editor_id"] == editor]
        results[editor] = summarize(subset) | {"quality": quality_summary(subset)}
    return results


if __name__ == "__main__":
    print(json.dumps(plan_study(), indent=2))
