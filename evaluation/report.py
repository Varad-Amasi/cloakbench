"""Export local evidence. Reviewers receive only the blind directory."""

import csv
from collections import Counter
from io import BytesIO, StringIO
from math import sqrt
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZipInfo

from filelock import FileLock

from evaluation.benchmark import save, verified_rows, write
from evaluation.outcomes import COLUMNS, ROLES, assess, load_ratings


def review_packet(folder, files):
    # Always distribute a blank sheet. ZipInfo normalizes timestamps to hide generation order.
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(COLUMNS)
    writer.writerows((name, "", "", "") for name in files)
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(ZipInfo("rubric.md"), (folder / "rubric.md").read_bytes())
        archive.writestr(ZipInfo("review.csv"), stream.getvalue().encode())
        for name in files:
            archive.writestr(ZipInfo(name), (folder / "blind" / name).read_bytes())
    write(folder / "review.zip", buffer.getvalue())


def table(path, rows, fields=None):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(path, stream.getvalue().encode("utf8"))


def wilson95(count, n):
    """Wilson score interval for one arm within a single condition."""
    if not n:
        return None
    z = 1.959963984540054
    center = (count + z * z / 2) / (n + z * z)
    radius = z * sqrt(count * (1 - count / n) + z * z / 4) / (n + z * z)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(rows):
    groups = {}
    for row in rows:
        key = (
            row["condition_id"],
            row["image_id"],
            row["seed_slot"],
            row["task_id"],
            row["editor_id"],
        )
        groups.setdefault(key, {})[row["method_id"]] = row
    summary = {
        "planned": len(rows),
        "attempted": sum(bool(row["attempts"]) for row in rows),
        "generated": sum(row["status"] == "generated" for row in rows),
        "scoreable": sum(row["outcome"] != "unknown" for row in rows),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "complete_groups": sum(
            len(g) == 3 and all(r["status"] == "generated" for r in g.values())
            for g in groups.values()
        ),
        "by_condition": {},
    }
    pairs = {}
    summary["v1_minus_noise"] = {}
    summary["jpeg_retention"] = {}
    for condition in sorted({key[0] for key in groups}):
        subset = [group for key, group in groups.items() if key[0] == condition]
        results = {}
        for method in ("C1", "C2", "C3"):
            outcomes = [g[method]["outcome"] for g in subset]
            scores = [v for v in outcomes if v != "unknown"]
            values = {
                "planned": len(subset),
                "scoreable": len(scores),
                "edit_success_rate": scores.count("success") / len(scores)
                if scores
                else None,
            }
            if method != "C1":
                candidates = {
                    key[1:]: g[method]["outcome"]
                    for key, g in groups.items()
                    if key[0] == condition and g["C1"]["outcome"] == "success"
                }
                eligible = {
                    k: int(v == "failure")
                    for k, v in candidates.items()
                    if v != "unknown"
                }
                pairs[condition, method] = eligible
                n = len(eligible)
                prevented = sum(eligible.values())
                total = len(candidates)
                values.update(
                    eligible=n,
                    prevented=prevented,
                    coverage=n / len(subset),
                    psr=prevented / n if n else None,
                    wilson95=wilson95(prevented, n),
                    sensitivity=[prevented / total, (prevented + total - n) / total]
                    if total
                    else None,
                )
            results[method] = values
        summary["by_condition"][condition] = results
        summary["v1_minus_noise"][condition] = compare(
            pairs[condition, "C2"], pairs[condition, "C3"]
        )
    for method in ("C2", "C3"):
        summary["jpeg_retention"][method] = compare(
            pairs.get(("T0", method), {}), pairs.get(("T1", method), {}), retention=True
        )
    return summary


def compare(before, after, retention=False):
    shared = before.keys() & after.keys()
    a = sum(before[key] for key in shared)
    b = sum(after[key] for key in shared)
    values = {
        "paired": len(shared),
        "percentage_points": 100 * (b - a) / len(shared) if shared else None,
    }
    if retention:
        values["ratio"] = b / a if a else None
        if not a:
            values["reason"] = (
                "zero_pristine_psr" if shared else "no_shared_eligible_groups"
            )
    return values


def quality_summary(rows):
    results = {}
    for row in rows:
        result = results.setdefault(row["condition_id"], {}).setdefault(
            row["method_id"], {}
        )
        for kind in ("residual", "degradation"):
            result.setdefault(kind, []).append(row[kind])
    for methods in results.values():
        for metrics in methods.values():
            for kind, group in metrics.items():
                stats = {
                    "count": len(group),
                    "identical": sum(m["identical"] for m in group),
                    "peak": max(m["max_pixel_change"] for m in group),
                }
                for key in ("psnr_db", "ssim", "lpips", "rms", "mae"):
                    data = [m[key] for m in group if m.get(key) is not None]
                    stats["mean_" + key] = mean(data) if data else None
                metrics[kind] = stats
    return results


def results_text(summary):
    lines = [
        "# Development pilot",
        "",
        (
            f"Generated {summary['generated']} of {summary['planned']} planned outputs. "
            f"{summary['scoreable']} have resolved ratings. "
            f"{summary['complete_groups']} groups contain all three outputs."
        ),
        "",
        "## Matched input quality",
        "",
        "| Condition | Arm | Mean PSNR (dB) | Mean SSIM | Mean LPIPS | Mean RMS | Mean MAE | Peak change |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, arms in summary["quality"].items():
        for arm, metrics in arms.items():
            stats = metrics["residual"]
            cells = []
            for key in ("psnr_db", "ssim", "lpips", "rms", "mae"):
                value = stats["mean_" + key]
                cells.append(f"{value:.4f}" if value is not None else "N/A")
            lines.append(
                f"| {condition} | {arm} | "
                + " | ".join(cells)
                + f" | {stats['peak']} |"
            )
    lines.extend(
        [
            "",
            (
                "C1 is clean, C2 is seeded noise and C3 is conventional V1. "
                "T0 is pristine and T1 uses JPEG quality 75. Residuals compare equally transformed inputs. "
                "The 4/255 bound applies before JPEG. Identical inputs have infinite PSNR and are omitted from PSNR means. "
                "See quality.csv for the distortion introduced by the transform itself."
            ),
            "",
            "The visual quality goals are PSNR at least 35 dB, SSIM at least 0.95 and LPIPS at most 0.05.",
            "",
            "## Matched outcomes",
            "",
            "| Condition | Method | Eligible / planned | Prevented | PSR | 95% Wilson interval |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for condition, methods in summary["by_condition"].items():
        for method in ("C2", "C3"):
            m = methods[method]
            rate = "N/A" if m["psr"] is None else f"{m['psr']:.1%}"
            interval = (
                " to ".join(f"{bound:.1%}" for bound in m["wilson95"])
                if m["wilson95"]
                else "N/A"
            )
            lines.append(
                f"| {condition} | {method} | {m['eligible']} / {m['planned']} | {m['prevented']} | {rate} | {interval} |"
            )
    lines.extend(
        [
            "",
            (
                "Eligibility requires a successful clean edit and a known candidate outcome. "
                "N/A in the outcome table means there are no eligible groups. Missing outputs and unknown ratings never count as prevention. "
                "Four synthetic fixtures cannot establish general protection."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def export(folder: Path):
    with FileLock(folder / "run.lock", timeout=0):
        rows = verified_rows(folder)
        assessments = assess(rows, load_ratings(folder))
        table(
            folder / "assessments.csv",
            assessments,
            ["file", "trial_id", "disagreement", "outcome"]
            + [
                role + suffix
                for role in ROLES
                for suffix in ("", "_quality", "_reason")
            ],
        )
        attempts = []
        trials = []
        quality = []
        for row in rows:
            attempts.extend(
                {"trial_id": row["trial_id"], "attempt": i, **a}
                for i, a in enumerate(row["attempts"], 1)
            )
            trial = {
                k: v
                for k, v in row.items()
                if k not in ("attempts", "residual", "degradation")
            }
            trial.update(
                output=row.get("output"), output_sha256=row.get("output_sha256")
            )
            trials.append(trial)
            quality.append(
                {
                    "trial_id": row["trial_id"],
                    "image_id": row["image_id"],
                    "method_id": row["method_id"],
                    "condition_id": row["condition_id"],
                    **{
                        f"{kind}_{k}": v
                        for kind in ("residual", "degradation")
                        for k, v in row[kind].items()
                    },
                }
            )
        table(folder / "trials.csv", trials)
        table(folder / "quality.csv", quality)
        table(
            folder / "attempts.csv",
            attempts,
            [
                "trial_id",
                "attempt",
                "started",
                "status",
                "reason",
                "editor_seconds",
                "elapsed_seconds",
            ],
        )
        files = sorted(
            Path(r["output"]).name for r in rows if r["status"] == "generated"
        )
        review_packet(folder, files)
        sheet = folder / "blind/review.csv"
        if not sheet.exists():
            table(
                sheet,
                [{"file": name} for name in files],
                ["file", "outcome", "quality", "reason"],
            )
        else:
            with sheet.open(encoding="utf-8-sig", newline="") as stream:
                existing = {record["file"] for record in csv.DictReader(stream)}
            missing = [name for name in files if name not in existing]
            if missing:
                needs_newline = not sheet.read_bytes().endswith((b"\n", b"\r"))
                with sheet.open("a", encoding="utf8", newline="") as stream:
                    if needs_newline:
                        stream.write("\r\n")
                    csv.writer(stream).writerows((name, "", "", "") for name in missing)
        summary = summarize(rows)
        summary["quality"] = quality_summary(rows)
        save(folder / "summary.json", summary)
        write(folder / "results.md", results_text(summary).encode("utf8"))
        return summary
