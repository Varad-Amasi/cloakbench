"""Offline environment checks. Missing optional artifacts are reported separately."""

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    errors = []
    print("Python", sys.version.split()[0])
    py_ver = sys.version_info[:2]
    if py_ver == (3, 13):
        req_files = ("requirements-combined.txt",)
        torch_expected = {"torch": "2.11.0", "torchvision": "0.26.0"}
    elif py_ver == (3, 12):
        req_files = ("requirements-app.txt", "requirements-v1.txt")
        torch_expected = {"torch": "2.2.0", "torchvision": "0.17.0"}
    else:
        req_files = ()
        torch_expected = {}
        errors.append("Use Python 3.13 (canonical) or Python 3.12 (legacy V1)")
    for package, wanted in torch_expected.items():
        try:
            actual = version(package).split("+", 1)[0]
        except PackageNotFoundError:
            actual = "missing"
        if actual != wanted:
            errors.append(f"{package} {actual}, expected {wanted}")
    for file in req_files:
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
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "none"
    print("Torch", torch.__version__, "CUDA", cuda_ok, "Device", gpu_name)
    print("VAE weight file cached", isinstance(cached, str))
    print("Pilot trials", plan()["planned_trials"])
    print("Learned", inspect_model(ROOT / "checkpoints/selected", {})[0]["reason"])
    print("Dataset present", (ROOT / "data/synthetic-v1/manifest.json").is_file())


if __name__ == "__main__":
    main()
