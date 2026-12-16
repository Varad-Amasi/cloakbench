"""Offline environment checks. Missing optional artifacts are reported separately."""

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    errors = []
    print("Python", sys.version.split()[0])
    if sys.version_info[:2] != (3, 12):
        errors.append("Use Python 3.12")
    for file in ("requirements-app.txt", "requirements-v1.txt"):
        for line in (ROOT / file).read_text(encoding="utf-8-sig").splitlines():
            if "==" not in line or line.startswith("#"):
                continue
            package, wanted = line.split("==")
            try:
                actual = version(package)
            except PackageNotFoundError:
                actual = "missing"
            if actual != wanted:
                errors.append(f"{package} {actual}, expected {wanted}")
    if not (ROOT / "frontend/dist/index.html").is_file():
        errors.append("Build the frontend")
    if errors:
        raise SystemExit("\n".join(errors))
    import torch
    import yaml
    from huggingface_hub import try_to_load_from_cache

    from backend.registry import inspect_model
    from evaluation.manifest import plan

    model = yaml.safe_load(
        (ROOT / "configs/models.yaml").read_text(encoding="utf-8-sig")
    )["surrogate"]
    cached = try_to_load_from_cache(
        model["model_id"],
        "diffusion_pytorch_model.safetensors",
        revision=model["revision"],
    )
    print("Torch", torch.__version__, "CUDA", torch.cuda.is_available())
    print("VAE weight file cached", isinstance(cached, str))
    print("Pilot trials", plan()["planned_trials"])
    print("Learned", inspect_model(ROOT / "checkpoints/selected", {})[0]["reason"])
    print("Dataset present", (ROOT / "data/synthetic-v1/manifest.json").is_file())


if __name__ == "__main__":
    main()
