"""Run the fixed four-shape development benchmark with local model files."""

import argparse
import re
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, time_ns

from filelock import FileLock, Timeout

from evaluation.benchmark import run, save
from evaluation.manifest import ROOT, plan
from evaluation.outcomes import ROLES, submit
from evaluation.report import export

RUNTIME = ROOT / "runtime"


def run_name(value):
    if not re.fullmatch(r"p[39]-[a-z0-9-]{1,48}", value):
        raise argparse.ArgumentTypeError(
            "Use p3- or p9- followed by letters, digits or hyphens"
        )
    return value


def execute(args, spec, folder, *, worker_locked=False):
    import torch

    from ml.device import get_peak_memory, reset_peak_memory
    from ml.quality_metrics import QualityMetrics

    if args.command == "run" and not torch.cuda.is_available():
        raise RuntimeError("The development pilot requires CUDA.")
    # Keep the live browser worker and offline GPU benchmark mutually exclusive.
    RUNTIME.mkdir(exist_ok=True)
    with (
        nullcontext()
        if worker_locked
        else FileLock(RUNTIME / "app.sqlite.lock", timeout=0)
    ):
        start = perf_counter()
        metric = QualityMetrics(device="cpu")
        timings = {"lpips_load_seconds": perf_counter() - start}
        pipeline = None

        def edit(*, seed, **kwargs):
            with torch.inference_mode():
                result = pipeline(
                    **kwargs,
                    height=512,
                    width=512,
                    generator=torch.Generator("cpu").manual_seed(seed),
                )
            torch.cuda.synchronize()
            return result

        base = RUNTIME / "dev_baselines"
        prepared = run(folder, base, edit, perceptual=metric, limit=0)
        print("Frozen run digest", prepared[0]["frozen_config_digest"], flush=True)
        timings["preparation_with_loading_seconds"] = perf_counter() - start
        if args.command == "prepare" or not any(
            row["status"] in ("pending", "infrastructure_error") for row in prepared
        ):
            return
        from diffusers import StableDiffusionInpaintPipeline

        config = spec["editor"]
        reset_peak_memory()
        loading = perf_counter()
        pipeline = StableDiffusionInpaintPipeline.from_pretrained(
            config["model_id"],
            revision=config["revision"],
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
            local_files_only=True,
        )
        if pipeline.safety_checker is None:
            raise RuntimeError("The primary editor requires a safety checker")
        pipeline.enable_model_cpu_offload()
        timings["editor_load_seconds"] = perf_counter() - loading
        run(folder, base, edit, perceptual=metric, limit=args.limit)
        timings.update(get_peak_memory(), elapsed_seconds=perf_counter() - start)
        save(folder / f"session-{time_ns()}.json", timings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("plan")
    for command in ("prepare", "run", "rate", "export"):
        sub = actions.add_parser(command)
        sub.add_argument("--run", type=run_name, default="p3-shapes")
        if command == "run":
            sub.add_argument("--limit", type=int, choices=range(1, 25))
        if command == "rate":
            sub.add_argument("role", choices=ROLES)
            sub.add_argument("sheet", type=Path)
    args = parser.parse_args(argv)
    if args.command in ("plan", "prepare", "run"):
        spec = plan()
        print(
            f"{spec['split']} · {spec['editor_id']} · {spec['planned_trials']} trials "
            f"· plan digest {spec['frozen_config_digest']}",
            flush=True,
        )
        if args.command == "plan":
            return
    final = args.run.startswith("p9-")
    if final and args.command in ("prepare", "run"):
        parser.error("Final runs require offline approval")
    folder = RUNTIME / ("phase9" if final else "phase3") / args.run
    try:
        if args.command in ("prepare", "run"):
            execute(args, spec, folder)
        elif not (folder / "run_manifest.json").is_file():
            parser.error("Run manifest missing. Check the run name.")
        elif args.command == "rate":
            submit(folder, args.role, args.sheet)
        summary = export(folder)
        if "editors" in summary:
            for name, item in summary["editors"].items():
                print(
                    name, item["generated"], "generated,", item["scoreable"], "scored"
                )
            return
    except Timeout:
        parser.error(
            "Stop the local app or other active pilot before starting this run"
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(
        f"{summary['generated']} generated, {summary['scoreable']} scored, "
        f"{summary['complete_groups']} complete groups. See {folder.name}/results.md"
    )
    if args.command == "run" and summary["statuses"].get("infrastructure_error"):
        raise SystemExit("Some trials failed. See attempts.csv and resume this run.")


if __name__ == "__main__":
    main()
