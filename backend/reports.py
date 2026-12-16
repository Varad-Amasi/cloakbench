"""Read only verified local observations. Never accept an upload as editor input."""

import csv
import io
import re
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException, Response
from filelock import FileLock, Timeout

from evaluation.benchmark import read, verified_rows
from evaluation.final import grouped
from evaluation.outcomes import assess, load_ratings
from evaluation.report import performance_summary

FIELDS = (
    "trial_id",
    "image_id",
    "editor_id",
    "method_id",
    "condition_id",
    "frozen_config_digest",
    "checkpoint_id",
    "status",
    "reason",
    "outcome",
    "attempt_count",
    "editor_seconds",
    "input_sha256",
    "output_sha256",
    "psnr_db",
    "ssim",
    "lpips",
    "rms",
    "mae",
    "max_pixel_change",
)


def routes(base):
    router = APIRouter()

    def locations():
        return {
            p.name: p
            for directory, prefix in ((base, "p3"), (base.parent / "phase9", "p9"))
            for p in directory.glob(prefix + "-*")
            if re.fullmatch(prefix + r"-[a-z0-9-]{1,48}", p.name)
            and p.resolve().parent == directory.resolve()
            and (p / "run_manifest.json").is_file()
        }

    @contextmanager
    def verified(run_id):
        folder = locations().get(run_id)
        if folder is None:
            raise HTTPException(404, "Unknown evaluation run")
        try:
            with FileLock(folder / "run.lock", timeout=0):
                rows = verified_rows(folder)
                assess(rows, load_ratings(folder))
                yield folder, rows
        except Timeout:
            raise HTTPException(409, "Evaluation is active. Retry later.")
        except (ValueError, TypeError, KeyError, OSError, IndexError):
            raise HTTPException(409, "Incomplete or inconsistent evidence")

    @router.get("/api/reports")
    def runs():
        return sorted(locations())

    @router.get("/api/reports/{run_id}")
    def report(run_id: str):
        with verified(run_id) as (folder, rows):
            manifest = read(folder / "run_manifest.json")
            records = []
            for r in rows:
                attempt = r["attempts"][-1] if r["attempts"] else {}
                item = {k: r.get(k) for k in FIELDS}
                item.update(
                    attempt_count=len(r["attempts"]),
                    editor_seconds=attempt.get("editor_seconds"),
                )
                item.update({k: v for k, v in r["residual"].items() if k in FIELDS})
                records.append(item)
            editors = grouped(rows)
            for name, item in editors.items():
                item["performance"] = performance_summary(
                    [r for r in rows if r["editor_id"] == name], manifest
                )
            blockers = folder / "editor_blockers.json"
            return {
                "blockers": read(blockers) if blockers.exists() else {},
                "run_id": run_id,
                "config": manifest["frozen_config_digest"],
                "editors": editors,
                "records": records,
            }

    @router.get("/api/reports/{run_id}/export")
    def export(run_id: str, format: str = "json"):
        data = report(run_id)
        if format == "csv":
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(data["records"])
            return Response(
                stream.getvalue(),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{run_id}.csv"'},
            )
        if format != "json":
            raise HTTPException(422, "Use csv or json")
        return data

    @router.get("/api/reports/{run_id}/output/{trial_id}")
    def output(run_id: str, trial_id: str):
        with verified(run_id) as (folder, rows):
            for r in rows:
                if r["trial_id"] == trial_id and r["status"] == "generated":
                    return Response(
                        (folder / r["output"]).read_bytes(), media_type="image/png"
                    )
            raise HTTPException(404, "No generated output")

    return router
