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
        saved = c.get("/api/artifacts/" + key).content
        diff = c.get("/api/artifacts/" + key + "?view=difference")
        measured = job["result"]["max_pixel_change"]
        assert Image.open(BytesIO(diff.content)).getextrema()[0][1] == 30 * measured
        assert Image.open(BytesIO(saved)).size == original.size
    with client(path) as c:
        assert c.get("/api/artifacts/" + key).content == saved
        assert c.delete("/api/assets/" + asset["asset_id"]).status_code == 409
        assert c.delete("/api/jobs/" + key).status_code == 204
        assert c.get("/api/artifacts/" + key).status_code == 404
        assert c.delete("/api/assets/" + asset["asset_id"]).status_code == 204
        assert c.get("/api/artifacts/" + asset["asset_id"]).status_code == 404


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
