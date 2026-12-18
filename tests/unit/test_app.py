import sqlite3
import time
from io import BytesIO
from threading import Event

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageCms

from backend.app import create_app
from backend.images import MAX_BYTES


class Encoder:
    model_id = "fixture"
    revision = "cpu-test"
    device = "cpu"

    def encode(self, image):
        return torch.nn.functional.avg_pool2d(image, 8)


def client(path, loader=Encoder):
    return TestClient(create_app(path, loader), base_url="http://localhost")


def upload(c, size=(64, 64)):
    data = BytesIO()
    image = Image.new("RGBA", size, (120, 100, 130, 128))
    exif = Image.Exif()
    exif[274] = 6
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    image.save(data, "PNG", exif=exif, icc_profile=profile.tobytes())
    response = c.post("/api/assets", files={"file": ("../input.png", data.getvalue())})
    assert response.status_code == 201
    return response.json()


def submit(c, asset):
    response = c.post(
        "/api/jobs/protect",
        json={"method": "conventional", "preset": "low", "asset_id": asset["asset_id"]},
    )
    assert response.status_code == 202
    return response.json()["job_id"]


def terminal(c, key):
    for _ in range(500):
        job = c.get("/api/jobs/" + key).json()
        if job["state"] in ("failed", "succeeded"):
            return job
        time.sleep(0.02)
    pytest.fail("Worker timeout")


def test_roundtrip(tmp_path):
    path = tmp_path / "jobs.db"
    with client(path) as c:
        assert c.get("/api/health").json()["worker"]
        asset = upload(c, (300, 600))
        assert (asset["source_width"], asset["source_height"]) == (600, 300)
        assert (asset["width"], asset["height"]) == (256, 128)
        preview = c.get("/api/artifacts/" + asset["asset_id"])
        original = Image.open(BytesIO(preview.content))
        assert original.mode == "RGB" and not original.info
        key = submit(c, asset)
        job = terminal(c, key)
        assert job["state"] == "succeeded", job
        assert job["completed"] == job["total"] == 10
        assert job["result"]["model_revision"] == "cpu-test"
        assert 0 < job["result"]["max_pixel_change"] <= 2
        assert job["result"]["mean_pixel_change"] <= job["result"]["rms"] <= 2
        assert job["result"]["protection_verified"] is False
        saved = c.get("/api/artifacts/" + key).content
        diff = c.get("/api/artifacts/" + key + "?view=difference")
        measured = job["result"]["max_pixel_change"]
        assert Image.open(BytesIO(diff.content)).getextrema()[0][1] == 30 * measured
        assert Image.open(BytesIO(saved)).size == original.size
        methods = c.get("/api/capabilities").json()
        assert methods["conventional"]["ready"]
        assert not methods["compression_aware"]["ready"]
        assert not methods["learned"]["ready"]
        assert (
            c.post("/api/jobs/evaluate", json={"manifest": "locked_test"}).status_code
            == 422
        )
        assert (
            c.post(
                "/api/jobs/evaluate",
                json={"manifest": "p3-shapes-v1", "asset_id": asset["asset_id"]},
            ).status_code
            == 422
        )
        url = f"/api/jobs/{key}/compression"
        report = c.get(url).json()
        assert report["method"] == "conventional"
        rows = report["conditions"]
        assert list(rows) == ["T0", "T1", "T2", "T3", "T4"]
        assert rows["T0"]["residual"]["rms"] == job["result"]["rms"]
        assert rows["T0"]["degradation"]["identical"]
        assert rows["T4"]["settings"]["intermediate_size"] == [128, 64]
        assert rows["T4"]["settings"]["quality"] == 75
        assert rows["T3"]["settings"]["quality"] == 50
        assert rows["T1"]["degradation"]["rms"] > 0
        jpeg = c.get(url + "/T1/protected")
        assert jpeg.headers["content-type"] == "image/jpeg"
        from evaluation.metrics import measure

        assert (
            measure(Image.open(BytesIO(saved)), Image.open(BytesIO(jpeg.content)))[
                "rms"
            ]
            == rows["T1"]["degradation"]["rms"]
        )
        assert c.get(url + "/unknown/clean").status_code == 422
    with client(path) as c:
        assert c.get("/api/artifacts/" + key).content == saved
        assert c.delete("/api/assets/" + asset["asset_id"]).status_code == 409
        assert c.delete("/api/jobs/" + key).status_code == 204
        assert c.get(url).status_code == 404
        assert c.get(url + "/T1/protected").status_code == 404
        assert c.get("/api/artifacts/" + key).status_code == 404
        assert c.delete("/api/assets/" + asset["asset_id"]).status_code == 204
        assert c.get("/api/artifacts/" + asset["asset_id"]).status_code == 404


def test_learned_test_adapter_roundtrip(tmp_path):
    import hashlib
    import json
    from typing import ClassVar

    from safetensors.torch import save

    from backend.registry import ROOT, inspect_model
    from ml.contracts import ProtectionResult

    class TestAdapter:
        shapes: ClassVar = {"delta": [1]}
        config_digest = "1" * 64
        preset = "standard"

        @staticmethod
        def load(tensors, meta):
            def predict(canonical, preset, progress):
                delta = int(tensors["delta"].item())
                image = canonical.image.point(lambda x: x + delta)
                return ProtectionResult(
                    image,
                    "learned",
                    preset,
                    meta.weights_sha256,
                    meta.config_digest,
                    0.01,
                    "cpu",
                    delta,
                )

            return predict

    adapters = {"test-only": TestAdapter}
    path = tmp_path / "checkpoint_manifest.json"
    path.write_text("broken")
    assert not inspect_model(tmp_path, adapters)[0]["ready"]
    data = save({"delta": torch.ones(1)})
    TestAdapter.weights_sha256 = hashlib.sha256(data).hexdigest()
    (tmp_path / "model.safetensors").write_bytes(data)
    lock = json.loads((ROOT / "configs/phase5-lock.json").read_bytes())
    TestAdapter.dataset_sha256 = lock["manifest_sha256"]
    common = {
        "run_id": "test-run",
        "architecture": "test-only",
        "dataset_sha256": lock["manifest_sha256"],
        "config_digest": TestAdapter.config_digest,
    }
    meta = common | {
        "schema_version": 1,
        "checkpoint_id": "test-best",
        "state": "selected",
        "preset": "standard",
        "max_long_edge": 256,
        "weights_sha256": hashlib.sha256(data).hexdigest(),
        "tensors": TestAdapter.shapes,
    }
    (tmp_path / "training_summary.json").write_text(
        json.dumps(
            common
            | {
                "best_checkpoint": "test-best",
                "last_checkpoint": "test-last",
                "selection_split": "validation",
                "steps": 1,
                "stop_reason": "test",
            }
        )
    )
    (tmp_path / "training_history.csv").write_text(
        "step,train_loss,validation_loss\n1,0.2,0.3\n"
    )
    for bad in (
        {"state": "initialization"},
        {"weights_sha256": "0" * 64},
        {"tensors": {"delta": [2]}},
        {"architecture": "other"},
        {"dataset_sha256": "0" * 64},
    ):
        path.write_text(json.dumps(meta | bad))
        assert not inspect_model(tmp_path, adapters)[0]["ready"]
    for value in (float("nan"), 2.0):
        replacement = save({"delta": torch.tensor([value])})
        (tmp_path / "model.safetensors").write_bytes(replacement)
        path.write_text(
            json.dumps(
                meta | {"weights_sha256": hashlib.sha256(replacement).hexdigest()}
            )
        )
        assert not inspect_model(tmp_path, adapters)[0]["ready"]
    (tmp_path / "model.safetensors").write_bytes(data)
    path.write_text(json.dumps(meta))
    assert not inspect_model(tmp_path, {})[0]["ready"]
    app = create_app(
        tmp_path / "jobs.db", Encoder, checkpoint=tmp_path, adapters=adapters
    )
    with TestClient(app, base_url="http://localhost") as c:
        assert c.get("/api/models").json()["learned"]["ready"]
        asset = upload(c, (52, 61))
        body = {
            "method": "learned",
            "asset_id": asset["asset_id"],
            "preset": "standard",
        }
        assert (
            c.post("/api/jobs/protect", json=body | {"preset": "high"}).status_code
            == 422
        )
        key = c.post("/api/jobs/protect", json=body).json()["job_id"]
        job = terminal(c, key)
        assert job["result"]["checkpoint_id"] == "test-best"
        assert job["result"]["max_pixel_change"] == 1
        assert Image.open(BytesIO(c.get("/api/artifacts/" + key).content)).size == (
            61,
            52,
        )
        assert c.get("/api/jobs/" + key + "/compression").json()["method"] == "learned"
        assert c.delete("/api/jobs/" + key).status_code == 204
        assert c.delete("/api/assets/" + asset["asset_id"]).status_code == 204
        assert c.get("/api/artifacts/" + asset["asset_id"]).status_code == 404


def test_registered_v2_is_independent(tmp_path):
    from ml.contracts import ProtectionResult

    def predict(image, preset, progress):
        return ProtectionResult(
            image.image.point(lambda x: x + 1),
            "compression_aware",
            preset,
            "fixture-v2",
            "2" * 64,
            0.01,
            "cpu",
            1,
        )

    app = create_app(
        tmp_path / "jobs.db", Encoder, v2=("fixture-v2", "standard", predict)
    )
    with TestClient(app, base_url="http://localhost") as c:
        assert c.get("/api/models").json()["compression_aware"]["ready"]
        body = {
            "method": "compression_aware",
            "preset": "standard",
            "asset_id": upload(c)["asset_id"],
        }
        assert (
            c.post("/api/jobs/protect", json=body | {"preset": "high"}).status_code
            == 422
        )
        result = terminal(c, c.post("/api/jobs/protect", json=body).json()["job_id"])[
            "result"
        ]
        assert (
            result["method"] == "compression_aware"
            and result["model_revision"] == "fixture-v2"
        )


def test_validation(tmp_path):
    with client(tmp_path / "jobs.db") as c:
        assert c.post("/api/assets", files={"file": b"invalid"}).status_code == 422
        assert (
            c.post("/api/assets", files={"file": bytes(MAX_BYTES + 1)}).status_code
            == 413
        )
        assert (
            c.get("/api/health", headers={"origin": "https://example.org"}).status_code
            == 403
        )
        body = {"asset_id": "missing", "method": "conventional", "preset": "low"}
        assert c.post("/api/jobs/protect", json=body).status_code == 404
        for override in ({"preset": "other"}, {"method": "learned"}, {"path": "x"}):
            assert c.post("/api/jobs/protect", json=body | override).status_code == 422


def test_serial_failure_recovery(tmp_path):
    started, release = Event(), Event()

    class FailOnce(Encoder):
        def encode(self, image):
            if not started.is_set():
                started.set()
                release.wait(5)
                raise RuntimeError("private internal details")
            return super().encode(image)

    with client(tmp_path / "jobs.db", FailOnce) as c:
        asset = upload(c)
        first = submit(c, asset)
        assert started.wait(5)
        second = submit(c, asset)
        assert c.get("/api/jobs/" + second).json()["state"] == "queued"
        assert c.delete("/api/jobs/" + first).status_code == 409
        assert c.delete("/api/assets/" + asset["asset_id"]).status_code == 409
        release.set()
        assert terminal(c, first)["error"] == {"code": "PROCESSING_FAILED"}
        assert c.get("/api/artifacts/" + first).status_code == 404
        assert terminal(c, second)["state"] == "succeeded"
        info = c.get("/api/assets/" + asset["asset_id"])
        assert info.status_code == 200
        assert info.json()["job_ids"] == [second, first]


def test_reopen_app_lifespan(tmp_path):
    app = create_app(tmp_path / "jobs.db", Encoder)
    for _ in range(2):
        with TestClient(app, base_url="http://localhost") as c:
            assert c.get("/api/health").json()["worker"]


def test_restart(tmp_path):
    path = tmp_path / "jobs.db"
    with client(path) as c:
        asset = upload(c)
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT INTO jobs(id,asset_id,state) VALUES('old',?,'running')",
            (asset["asset_id"],),
        )
        db.execute(
            "INSERT INTO jobs(id,asset_id,preset) VALUES('waiting',?,'low')",
            (asset["asset_id"],),
        )
    db.close()
    with client(path) as c:
        assert terminal(c, "old")["error"]["code"] == "INTERRUPTED"
        assert terminal(c, "waiting")["state"] == "succeeded"


def test_expiry_preserves_active_references(tmp_path):
    path = tmp_path / "jobs.db"
    with client(path) as c:
        old, active = upload(c), upload(c)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE assets SET created=0")
        db.execute(
            "INSERT INTO jobs(id,asset_id,state,updated) VALUES('expired',?,'failed',0)",
            (old["asset_id"],),
        )
        db.execute(
            "INSERT INTO jobs(id,asset_id,preset,updated) VALUES('active',?,'low',0)",
            (active["asset_id"],),
        )
    db.close()
    with client(path) as c:
        assert c.get("/api/jobs/expired").status_code == 404
        assert c.get("/api/artifacts/" + old["asset_id"]).status_code == 404
        assert terminal(c, "active")["state"] == "succeeded"


def test_loading_encoder_rejects_jobs_until_ready(tmp_path):
    ready = Event()

    def load():
        ready.wait(timeout=10)
        return Encoder()

    with client(tmp_path / "jobs.db", load) as c:
        try:
            asset = upload(c)
            assert not c.get("/api/health").json()["ready"]
            response = c.post(
                "/api/jobs/protect",
                json={
                    "method": "conventional",
                    "preset": "low",
                    "asset_id": asset["asset_id"],
                },
            )
            assert response.status_code == 503
            assert c.get("/api/assets/" + asset["asset_id"]).json()["job_ids"] == []
        finally:
            ready.set()


def test_missing_encoder(tmp_path):
    def missing():
        raise FileNotFoundError("private path")

    with client(tmp_path / "jobs.db", missing) as c:
        asset = upload(c)
        health = c.get("/api/health").json()
        assert not health["ready"] and health["error"] == "MODEL_UNAVAILABLE"
        response = c.post(
            "/api/jobs/protect",
            json={
                "method": "conventional",
                "preset": "standard",
                "asset_id": asset["asset_id"],
            },
        )
        assert response.status_code == 503 and "private" not in response.text


def test_no_invalid_output_published(tmp_path, monkeypatch):
    from backend import worker
    from backend.images import png

    monkeypatch.setattr(
        worker, "png", lambda image: png(Image.new("RGB", image.size, "black"))
    )
    with client(tmp_path / "jobs.db") as c:
        key = submit(c, upload(c))
        assert terminal(c, key)["error"]["code"] == "INVALID_OUTPUT"
        assert c.get("/api/artifacts/" + key).status_code == 404


def test_upload_limits_and_animation(tmp_path):
    data = BytesIO()
    image = Image.new("RGB", (32, 32))
    image.save(
        data,
        "PNG",
        save_all=True,
        append_images=[image.convert("RGB").point(lambda _: 255)],
    )
    with client(tmp_path / "jobs.db") as c:
        assert c.post("/api/assets", files={"file": data.getvalue()}).status_code == 422
        data = BytesIO()
        Image.new("1", (4001, 4000)).save(data, "PNG")
        assert c.post("/api/assets", files={"file": data.getvalue()}).status_code == 413


def test_second_worker_cannot_interrupt_first(tmp_path):
    from filelock import Timeout

    path = tmp_path / "jobs.db"
    with client(path) as first:
        with pytest.raises(Timeout), client(path):
            pass
        assert first.get("/api/health").json()["worker"]
