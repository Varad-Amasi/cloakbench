"""Recompute compression reports from a verified development pilot's saved T0 inputs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from evaluation.__main__ import RUNTIME, run_name
from evaluation.benchmark import save, verified_rows, write
from evaluation.compression import compare
from evaluation.report import quality_summary, table
from evaluation.transforms import CONDITIONS, transform


def reports(folder, destination, perceptual=None):
    if destination.exists():
        raise FileExistsError(destination)
    sources = verified_rows(folder)
    pristine = {
        (r["image_id"], r["method_id"]): r for r in sources if r["condition_id"] == "T0"
    }
    with Image.open(folder / next(iter(pristine.values()))["input"]) as sample:
        settings = {key: transform(sample, key).settings for key in CONDITIONS}
    rows = []
    for (image_id, method), source in pristine.items():
        clean = pristine[image_id, "C1"]
        with (
            Image.open(folder / clean["input"]) as a,
            Image.open(folder / source["input"]) as b,
        ):
            conditions = compare(a, b, perceptual)
        for condition, metrics in conditions.items():
            if metrics["settings"] != settings[condition]:
                raise ValueError("Transform settings changed during evaluation")
            rows.append(
                {
                    "image_id": image_id,
                    "method_id": method,
                    "condition_id": condition,
                    "source_trial": source["trial_id"],
                    "input_sha256": source["input_sha256"],
                    "clean_sha256": clean["input_sha256"],
                    **metrics,
                }
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "report"
        staging.mkdir()
        save(
            staging / "manifest.json",
            {
                "transforms": settings,
                "lpips": "alex" if perceptual is not None else None,
                "source_config": sources[0].get("frozen_config_digest"),
            },
        )
        summary = publish(staging, rows)
        staging.rename(destination)
    return summary


def method_views(summary):
    """Offline, self-contained views for the fixed development arms."""
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Compression Lab · Development results</title>",
        (
            "<style>body{max-width:56rem;margin:3rem auto;padding:0 1rem;font:16px/1.5 system-ui;"
            "color:#182d29}details{margin:1rem 0;overflow:auto}summary{cursor:pointer;"
            "font-weight:bold}table{width:100%;text-align:right}th,td{padding:.5rem;"
            "border-bottom:1px solid #ddd}th:first-child{text-align:left}</style>"
        ),
        (
            "<h1>Compression Lab</h1><p>Development inputs only. Each row gives the sample "
            "count and mean scores. PSNR averages exclude identical pairs. "
            "N/A indicates no finite observations. These metrics do not measure edit prevention.</p>"
        ),
    ]
    labels = ("PNG", "JPEG 75", "Resize", "JPEG 50", "Resize + JPEG 75")
    for method, name in (
        ("C1", "Clean"),
        ("C2", "Seeded noise"),
        ("C3", "Conventional V1"),
    ):
        parts.append(f"<details open><summary>{method} · {name}</summary>")
        for kind, title in (
            ("residual", "Against equally transformed clean"),
            ("degradation", "Against the same input before transformation"),
        ):
            parts.append(
                f"<h3>{title}</h3><table><thead><tr><th>Transform</th><th>Count</th>"
                "<th>PSNR (dB)</th><th>SSIM</th><th>LPIPS</th><th>RMS</th><th>MAE</th></tr></thead><tbody>"
            )
            for key, label in zip(CONDITIONS, labels, strict=True):
                stats = summary[key][method][kind]
                parts.append(f"<tr><th>{key} · {label}</th><td>{stats['count']}</td>")
                for metric in ("psnr_db", "ssim", "lpips", "rms", "mae"):
                    value = stats["mean_" + metric]
                    parts.append(
                        "<td>N/A</td>" if value is None else f"<td>{value:.4f}</td>"
                    )
                parts.append("</tr>")
            parts.append("</tbody></table>")
        parts.append("</details>")
    return "".join(parts + ["</html>"]).encode()


def publish(destination, rows):
    save(destination / "measurements.json", rows)
    summary = quality_summary(rows)
    save(destination / "summary.json", summary)
    write(destination / "report.html", method_views(summary))
    for method in ("C1", "C2", "C3"):
        table(
            destination / f"{method}.csv",
            [
                {
                    **{
                        k: v
                        for k, v in row.items()
                        if k not in ("settings", "residual", "degradation")
                    },
                    **{
                        f"{kind}_{name}": value
                        for kind in ("residual", "degradation")
                        for name, value in row[kind].items()
                    },
                }
                for row in rows
                if row["method_id"] == method
            ],
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=run_name, default="p3-shapes")
    args = parser.parse_args()
    from ml.quality_metrics import QualityMetrics

    destination = RUNTIME / "phase4" / args.run
    if destination.exists():
        parser.error("Report already exists for this pilot")
    source = RUNTIME / "phase3" / args.run
    if not (source / "run_manifest.json").is_file():
        parser.error("Pilot manifest missing. Check the run name.")
    try:
        reports(source, destination, QualityMetrics(device="cpu"))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(destination)


if __name__ == "__main__":
    main()
