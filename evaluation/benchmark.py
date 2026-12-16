"""A serial, resumable development run with one logical row per planned trial."""

import json
import math
import secrets
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from time import perf_counter

from filelock import FileLock
from PIL import Image, ImageDraw

from evaluation.baselines import baseline_hashes, prepare_group
from evaluation.manifest import ROOT, digest, fingerprint, plan, trial_grid
from ml.editor_output import rejection_reason


def write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def save(path, data):
    write(path, json.dumps(data, indent=2, allow_nan=False).encode())


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def json_metrics(metrics):
    values = dict(metrics)
    values["identical"] = math.isinf(values["psnr_db"])
    if values["identical"]:
        values["psnr_db"] = None
    return values


def png(image):
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def make_mask(spec):
    mask = Image.new("L", tuple(spec["geometry"]))
    ImageDraw.Draw(mask).rectangle(tuple(spec["mask_rectangle"]), fill=255)
    return mask


def measurements(rows):
    return fingerprint(
        [
            [
                row[key]
                for key in ("trial_id", "source_rgb_sha256", "residual", "degradation")
            ]
            for row in rows
        ]
    )


def verified_rows(folder):
    manifest = read(folder / "run_manifest.json")
    generated = {
        "inputs",
        "measurements_sha256",
        "trials",
        "planned_trials",
        "frozen_config_digest",
    }
    builder = trial_grid
    if "editors" in manifest:
        from evaluation.final import grid as builder
    grid = builder({k: v for k, v in manifest.items() if k not in generated})
    if any(manifest.get(k) != v for k, v in grid.items()):
        raise ValueError("Manifest integrity check failed")
    try:
        with Image.open(folder / "mask.png") as mask:
            expected = make_mask(manifest)
            if (
                mask.mode != "L"
                or mask.size != expected.size
                or mask.tobytes() != expected.tobytes()
            ):
                raise ValueError("Mask integrity check failed")
    except OSError as exc:
        raise ValueError("Mask integrity check failed") from exc
    if digest((folder / "rubric.md").read_bytes()) != manifest["rubric_sha256"]:
        raise ValueError("Rubric integrity check failed")
    rows = read(folder / "ledger.json")
    if ("baselines" in manifest or "editors" in manifest) and measurements(
        rows
    ) != manifest.get("measurements_sha256"):
        raise ValueError("Measurement integrity check failed")
    if len(rows) != manifest["planned_trials"]:
        raise ValueError("Trial count integrity check failed")
    outputs = set()
    for trial, row in zip(manifest["trials"], rows, strict=True):
        attempts = row["attempts"]
        last = attempts[-1] if attempts else {"status": "pending"}
        if (
            row["status"]
            not in {
                "pending",
                "running",
                "generated",
                "infrastructure_error",
                "unjudgeable",
                "no_output",
            }
            or (row["status"] == "pending") != (not attempts)
            or (
                row["status"] != "generated"
                and ("output" in row or "output_sha256" in row)
            )
            or row["status"] != last["status"]
            or row["reason"] != last.get("reason")
            or any(a["status"] != "infrastructure_error" for a in attempts[:-1])
        ):
            raise ValueError("Attempt integrity check failed")
        if row["status"] == "generated":
            if row["output"] in outputs:
                raise ValueError("Duplicate output integrity check failed")
            outputs.add(row["output"])
        if (
            row.get("checkpoint_id")
            != (
                manifest["checkpoint"]["checkpoint_id"]
                if trial["method_id"] == "C5"
                else None
            )
            or any(row.get(k) != v for k, v in trial.items())
            or row["outcome"] != "unknown"
            or row["input_sha256"] != manifest["inputs"][trial["trial_id"]]
        ):
            raise ValueError("Trial identity integrity check failed")
        for kind, directory in (("input", "inputs"), ("output", "blind")):
            if kind == "output" and row["status"] != "generated":
                continue
            path = (folder / row[kind]).resolve()
            if (
                path.parent != folder.resolve() / directory
                or not path.is_file()
                or digest(path.read_bytes()) != row[kind + "_sha256"]
            ):
                raise ValueError(f"{kind} integrity check failed for {row['trial_id']}")
    return rows


def initialize(folder, base, perceptual):
    manifest = folder / "run_manifest.json"
    if manifest.exists():
        frozen = read(manifest)
        spec = plan(lpips=perceptual is not None, baselines=frozen.get("baselines"))
        if {
            k: v
            for k, v in frozen.items()
            if k not in ("inputs", "measurements_sha256")
        } != spec:
            raise ValueError("Frozen configuration changed. Start a new run.")
        return spec, verified_rows(folder)

    if any(
        (folder / name).exists()
        for name in ("ledger.json", "ratings.json", "review.zip")
    ):
        raise ValueError(
            "Run manifest missing. Restore the original manifest or use a new run."
        )
    hashes = baseline_hashes(base, plan(lpips=perceptual is not None))
    spec = plan(lpips=perceptual is not None, baselines=hashes)
    (folder / "inputs").mkdir(exist_ok=True)
    (folder / "blind").mkdir(exist_ok=True)
    rows = []
    for image_id in spec["pixel_sha256"]:
        group = prepare_group(base, image_id, spec, perceptual)
        for trial in spec["trials"]:
            if trial["image_id"] != image_id:
                continue
            item = group[trial["condition_id"], trial["method_id"]]
            data = item.transformed.encoded
            suffix = ".jpg" if item.transformed.settings["codec"] == "JPEG" else ".png"
            name = "inputs/" + trial["trial_id"] + suffix
            write(folder / name, data)
            rows.append(
                dict(
                    **trial,
                    input=name,
                    input_sha256=digest(data),
                    source_rgb_sha256=item.source_sha256,
                    residual=json_metrics(item.residual),
                    degradation=json_metrics(item.degradation),
                    status="pending",
                    reason=None,
                    attempts=[],
                    outcome="unknown",
                )
            )
    save(folder / "ledger.json", rows)
    inputs = {row["trial_id"]: row["input_sha256"] for row in rows}
    rubric = (ROOT / "docs/phase3-rubric.md").read_text(encoding="utf8").encode()
    write(folder / "rubric.md", rubric)
    write(folder / "mask.png", png(make_mask(spec)))
    save(
        manifest, {**spec, "inputs": inputs, "measurements_sha256": measurements(rows)}
    )
    return spec, rows


def execute(folder, spec, row, editor, mask):
    with Image.open(folder / row["input"]) as source:
        image = source.convert("RGB")
    if "editors" in spec:
        image = image.resize(tuple(spec["geometry"]), Image.Resampling.LANCZOS)
        spec = spec | {"editor": spec["editors"][row["editor_id"]]}
        editor = editor[row["editor_id"]]
    start = perf_counter()
    try:
        result = editor(
            image=image,
            mask_image=mask.copy(),
            prompt=spec["prompt"],
            seed=row["seed"],
            num_inference_steps=spec["editor"]["inference_steps"],
            guidance_scale=spec["editor"]["guidance_scale"],
        )
    finally:
        row["attempts"][-1]["editor_seconds"] = perf_counter() - start
    if not result.images:
        return "no_output", "empty_response"
    reason = rejection_reason(result)
    if reason:
        return "no_output", reason
    output = result.images[0]
    if (
        not isinstance(output, Image.Image)
        or output.mode != "RGB"
        or output.size != image.size
    ):
        return "unjudgeable", "unexpected_output_geometry_or_mode"
    clean = Image.frombytes("RGB", output.size, output.tobytes())
    data = png(clean)
    name = "blind/" + secrets.token_hex(16) + ".png"
    write(folder / name, data)
    row.update(output=name, output_sha256=digest(data))
    return "generated", None


def run(folder: Path, base: Path, editor, *, perceptual=None, limit=None):
    """editor accepts a single PIL image and returns one checked pipeline response."""
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(folder / "run.lock", timeout=0):
        spec, rows = initialize(folder, base, perceptual)
        return process_rows(folder, spec, rows, editor, limit)


def process_rows(folder, spec, rows, editor, limit):
    mask = make_mask(spec)
    ledger = folder / "ledger.json"
    for row in rows:
        if row["status"] == "running":
            row["attempts"][-1].update(
                status="infrastructure_error", reason="interrupted"
            )
            row.update(status="infrastructure_error", reason="interrupted")
            save(ledger, rows)
    for row in rows:
        if row["status"] not in ("pending", "infrastructure_error") or limit == 0:
            continue
        if "editors" in spec and row["editor_id"] not in editor:
            continue
        attempt = {"started": datetime.now(UTC).isoformat(), "status": "running"}
        row["attempts"].append(attempt)
        row.update(status="running", reason=None)
        save(ledger, rows)
        start = perf_counter()
        try:
            status, reason = execute(folder, spec, row, editor, mask)
        except Exception as exc:  # noqa: BLE001 - preserve the other trials on an external editor failure
            status, reason = "infrastructure_error", type(exc).__name__
        attempt.update(
            status=status, reason=reason, elapsed_seconds=perf_counter() - start
        )
        row.update(status=status, reason=reason)
        save(ledger, rows)
        if limit is not None:
            limit -= 1
    return rows
