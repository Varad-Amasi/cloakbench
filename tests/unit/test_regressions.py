import importlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image

from ml.cloak import protect
from ml.contracts import ProtectionError
from ml.diffvax_engine import DiffVaxEngine
from ml.engine import CloakEngine
from ml.preprocessing import prepare_image
from ml.presets import load_preset
from ml.quality_report import build_quality_report


def test_imports_do_not_start_experiments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    importlib.import_module("ml.generate_dev_dataset")
    assert not list(tmp_path.iterdir())


def test_identical_compression(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.MonkeyPatch.context() as patch:
        import ml.quality_metrics as metrics

        patch.setattr(
            metrics.QualityMetrics,
            "__init__",
            lambda self: pytest.fail("Loaded weights during import"),
        )
        evaluation = importlib.import_module("ml.evaluate_compression_quality")
    summary = evaluation.summarize([{"psnr_db": None, "ssim": 1.0, "lpips": 0.0}])
    assert summary["mean_psnr_db"] is None
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("changes", [{"psnr_db": 33.0}, {"max_pixel_change": 55}])
def test_inconsistent_review_status(changes):
    values = {"psnr_db": 40, "ssim": 0.99, "lpips": 0.01, "max_pixel_change": 4}
    report = build_quality_report(values | changes)
    assert report["quality_status"] == "review_required"
    assert report["manual_review_recommended"] and report["warnings"]


def test_nonfinite_metric_rejected():
    with pytest.raises(ValueError):
        build_quality_report(
            {"psnr_db": 40, "ssim": 0.99, "lpips": float("nan"), "max_pixel_change": 3}
        )


@pytest.mark.parametrize("invalid", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_residual(invalid):
    engine = DiffVaxEngine.__new__(DiffVaxEngine)
    engine.device = "cpu"
    engine.model = lambda x: torch.full_like(x, invalid)
    image = Image.new("RGB", (512, 512))
    with pytest.raises(RuntimeError, match="Invalid model output"):
        engine.protect(image, Image.new("L", image.size))


def test_mask_disappears_during_resize():
    image = Image.new("RGB", (1024, 1024))
    mask = Image.new("L", image.size)
    mask.putdata([255, 0] * (1024 * 512))
    with pytest.raises(ValueError):
        CloakEngine.__new__(CloakEngine).prepare_manual(image, mask)


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "unknown"},
        {"seed": -1},
        {"seed": 2**64},
        {"seed": True},
        {"fidelity_weight": "bad"},
        {"fidelity_weight": True},
    ],
)
def test_invalid_v1_preset_fails_before_inference(tmp_path, overrides):
    path = tmp_path / "input.png"
    Image.new("RGB", (32, 32)).save(path)
    with pytest.raises(ProtectionError) as error:
        protect(
            prepare_image(path),
            replace(load_preset(), **overrides),
            "conventional",
            None,
        )
    assert error.value.code == "INVALID_PRESET"


def test_script_imports_are_inert(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for module in (Path(__file__).resolve().parents[2] / "ml").glob("*.py"):
        if module.stem != "__init__":
            importlib.import_module("ml." + module.stem)
    assert not list(tmp_path.iterdir())


def test_bounded_trial_verifies_actual_input(tmp_path, monkeypatch):
    from ml.evaluate_validation_full import trial_image

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source"
    (source / "sample").mkdir(parents=True)
    Image.new("RGB", (16, 16)).save(source / "sample/clean.png")
    folder = Path("runtime/validation_bounded/sample")
    folder.mkdir(parents=True)
    Image.new("RGB", (16, 16), (5, 0, 0)).save(folder / "bounded.png")
    with pytest.raises(ValueError, match="budget"):
        trial_image(source, "sample", "diffvax", "bounded")
    Image.new("RGB", (16, 16), (4, 0, 0)).save(folder / "bounded.png")
    assert trial_image(source, "sample", "diffvax", "bounded").getpixel((0, 0)) == (
        4,
        0,
        0,
    )


def test_baseline_verification_exit_status(tmp_path, monkeypatch):
    from ml import verify_diffvax_engine as verify

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    root = tmp_path / "DiffVax/runtime/validation_protection"
    root.mkdir(parents=True)

    class Identity:
        def protect(self, image, mask):
            return image.copy()

    monkeypatch.setattr(verify, "DiffVaxEngine", Identity)
    with pytest.raises(SystemExit):
        verify.main()
    folder = root / "sample"
    folder.mkdir()
    Image.new("RGB", (8, 8)).save(folder / "clean.png")
    Image.new("L", (8, 8)).save(folder / "mask.png")
    Image.new("RGB", (8, 8), "white").save(folder / "diffvax.png")
    with pytest.raises(SystemExit):
        verify.main()
    Image.new("RGB", (8, 8)).save(folder / "diffvax.png")
    verify.main()


def test_invalid_automatic_mask_is_not_rescued_by_padding():
    from ml.auto_protection import prepare_inputs

    class Generator:
        def generate(self, image):
            mask = Image.new("L", image.size)
            mask.putdata([255, 0] * (image.width * image.height // 2))
            return mask

    with pytest.raises(ValueError):
        prepare_inputs(Image.new("RGB", (1024, 512)), Generator())


def test_worker_missing_encoder_without_error_sets_model_unavailable(tmp_path):
    from backend.worker import Worker
    from ml.contracts import ProtectionError

    worker = Worker(tmp_path / "w.sqlite", lambda: None)
    worker.start()
    try:
        with pytest.raises(ProtectionError) as exc:
            worker.process({"id": "j1", "asset_id": "a1", "method": "conventional", "preset": "standard"})
        assert exc.value.code == "MODEL_UNAVAILABLE"
    finally:
        worker.close()


def test_worker_missing_asset_sets_asset_not_found(tmp_path):
    from backend.worker import Worker
    from ml.contracts import ProtectionError

    worker = Worker(tmp_path / "w.sqlite", lambda: object())
    worker.start()
    try:
        worker.encoder = object()
        with pytest.raises(ProtectionError) as exc:
            worker.process({"id": "j1", "asset_id": "missing", "method": "conventional", "preset": "standard"})
        assert exc.value.code == "ASSET_NOT_FOUND"
    finally:
        worker.close()


def test_concurrent_submissions_and_empty_reports_contract(tmp_path):
    import time
    from io import BytesIO
    import torch
    from fastapi.testclient import TestClient
    from backend.app import create_app

    class _FakeEncoder:
        model_id = "fake/vae"
        revision = "rev-1"
        device = "cpu"

        def encode(self, tensor):
            return tensor.mean(dim=1, keepdim=True) * torch.tensor(1.0)

    def _sample_png():
        img = Image.new("RGB", (32, 32), "#c8c8c8")
        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    app = create_app(tmp_path / "concurrent.sqlite", _FakeEncoder)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        for _ in range(40):
            if client.get("/api/health").json()["ready"]:
                break
            time.sleep(0.05)

        models = client.get("/api/models").json()
        assert models["conventional"]["ready"] is True
        assert models["learned"]["ready"] is False
        assert models["compression_aware"]["ready"] is False
        assert client.get("/api/reports").json() == []
        assert client.get("/api/reports/p3-nonexistent").status_code == 404

        asset_id = client.post(
            "/api/assets",
            files={"file": ("sample.png", _sample_png(), "image/png")},
        ).json()["asset_id"]

        j1 = client.post(
            "/api/jobs/protect",
            json={"asset_id": asset_id, "method": "conventional", "preset": "low"},
        ).json()["job_id"]
        j2 = client.post(
            "/api/jobs/protect",
            json={"asset_id": asset_id, "method": "conventional", "preset": "high"},
        ).json()["job_id"]

        for jid in (j1, j2):
            for _ in range(60):
                if client.get(f"/api/jobs/{jid}").json()["state"] == "succeeded":
                    break
                time.sleep(0.05)
            assert client.get(f"/api/jobs/{jid}").json()["state"] == "succeeded"

        assert client.delete(f"/api/assets/{asset_id}").status_code == 409
        assert client.delete(f"/api/jobs/{j1}").status_code == 204
        assert client.delete(f"/api/assets/{asset_id}").status_code == 409
        assert client.delete(f"/api/jobs/{j2}").status_code == 204
        assert client.delete(f"/api/assets/{asset_id}").status_code == 204


def test_registry_separates_training_provenance_and_reports_clear_reasons(tmp_path):
    import hashlib
    import json
    from typing import ClassVar

    import torch
    from safetensors.torch import save

    from backend.registry import inspect_model
    from ml.contracts import ProtectionResult

    training_dataset_sha = "a" * 64
    data = save({"delta": torch.ones(1)})
    weights_sha = hashlib.sha256(data).hexdigest()

    class ExternalDatasetAdapter:
        shapes: ClassVar = {"delta": [1]}
        config_digest = "b" * 64
        dataset_sha256 = training_dataset_sha
        weights_sha256 = weights_sha
        preset = "standard"

        @staticmethod
        def load(tensors, meta):
            return lambda canonical, preset, progress: ProtectionResult(
                canonical.image.point(lambda x: x + 1),
                "learned",
                preset,
                meta.weights_sha256,
                meta.config_digest,
                0.01,
                "cpu",
                1,
            )

    adapters = {"ext-arch": ExternalDatasetAdapter}
    common = {
        "run_id": "ext-run",
        "architecture": "ext-arch",
        "dataset_sha256": training_dataset_sha,
        "config_digest": ExternalDatasetAdapter.config_digest,
    }
    meta = common | {
        "schema_version": 1,
        "checkpoint_id": "ext-best",
        "state": "selected",
        "preset": "standard",
        "max_long_edge": 256,
        "weights_sha256": weights_sha,
        "tensors": ExternalDatasetAdapter.shapes,
    }
    (tmp_path / "checkpoint_manifest.json").write_text(json.dumps(meta))
    assert inspect_model(tmp_path, adapters)[0]["reason"] == "Missing training_summary.json"

    (tmp_path / "training_summary.json").write_text(
        json.dumps(
            common
            | {
                "best_checkpoint": "ext-best",
                "last_checkpoint": "ext-last",
                "selection_split": "validation",
                "steps": 1,
                "stop_reason": "converged",
            }
        )
    )
    (tmp_path / "training_history.csv").write_text(
        "step,train_loss,validation_loss\n1,0.2,0.25\n"
    )
    assert inspect_model(tmp_path, adapters)[0]["reason"] == "Missing model.safetensors"

    (tmp_path / "model.safetensors").write_bytes(data)
    status, predict = inspect_model(tmp_path, adapters)
    assert status["ready"] is True
    assert status["dataset_sha256"] == training_dataset_sha
    assert status["evaluation_dataset_sha256"] != training_dataset_sha
    assert callable(predict)

    # Mismatched training dataset digest against adapter provenance is rejected.
    ExternalDatasetAdapter.dataset_sha256 = "c" * 64
    bad_status, bad_predict = inspect_model(tmp_path, adapters)
    assert bad_status["ready"] is False
    assert bad_status["reason"] == "Dataset mismatch"
    assert bad_predict is None

    # Missing or invalid adapter training dataset digest is rejected.
    ExternalDatasetAdapter.dataset_sha256 = None
    missing_ds, _ = inspect_model(tmp_path, adapters)
    assert missing_ds["ready"] is False
    assert missing_ds["reason"] == "Adapter missing valid training dataset digest"

    # Identical best_checkpoint and last_checkpoint is valid when selected on validation/development.
    ExternalDatasetAdapter.dataset_sha256 = training_dataset_sha
    (tmp_path / "training_summary.json").write_text(
        json.dumps(
            common
            | {
                "best_checkpoint": "ext-best",
                "last_checkpoint": "ext-best",
                "selection_split": "validation",
                "steps": 1,
                "stop_reason": "converged",
            }
        )
    )
    same_ckpt_status, same_ckpt_predict = inspect_model(tmp_path, adapters)
    assert same_ckpt_status["ready"] is True
    assert callable(same_ckpt_predict)

    # Invalid checkpoint selection (best_checkpoint != checkpoint_id) is still rejected.
    (tmp_path / "training_summary.json").write_text(
        json.dumps(
            common
            | {
                "best_checkpoint": "other-ckpt",
                "last_checkpoint": "ext-best",
                "selection_split": "validation",
                "steps": 1,
                "stop_reason": "converged",
            }
        )
    )
    invalid_sel, _ = inspect_model(tmp_path, adapters)
    assert invalid_sel["ready"] is False
    assert invalid_sel["reason"] == "Checkpoint selection mismatch"
