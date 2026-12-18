"""Opt-in Phase 6 release verification: formats, privacy, restart recovery, and 5-run CUDA stability."""

import sqlite3
import time
from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, PngImagePlugin

from backend.app import create_app


def _make_img(size, fmt, meta=False):
    im = Image.new("RGB", size, "#c8c8c8")
    d = ImageDraw.Draw(im)
    d.ellipse((20, 20, size[0] - 20, size[1] - 20), fill="#b04040")
    d.rectangle((size[0] // 3, size[1] // 3, size[0] - 30, size[1] - 30), fill="#4060b0")
    buf = BytesIO()
    if fmt == "PNG" and meta:
        info = PngImagePlugin.PngInfo()
        info.add_text("Author", "SyntheticAuthor")
        im.save(buf, format=fmt, pnginfo=info)
    else:
        im.save(buf, format=fmt)
    return buf.getvalue()


def test_release_e2e_privacy_recovery_and_cuda_stability(tmp_path):
    db_path = tmp_path / "phase6.sqlite"
    with TestClient(create_app(db_path), base_url="http://127.0.0.1") as c:
        for _ in range(150):
            if c.get("/api/health").json()["ready"]:
                break
            time.sleep(0.2)
        assert c.get("/api/health").json()["ready"]

        for label, size, fmt, expected_canon in [
            ("png_square", (512, 512), "PNG", (256, 256)),
            ("jpeg_portrait", (400, 600), "JPEG", (171, 256)),
            ("webp_landscape", (600, 400), "WEBP", (256, 171)),
        ]:
            raw = _make_img(size, fmt, meta=(fmt == "PNG"))
            r = c.post(
                "/api/assets",
                files={"file": (f"{label}.{fmt.lower()}", raw, f"image/{fmt.lower()}")},
            )
            assert r.status_code == 201
            j = r.json()
            assert (j["width"], j["height"]) == expected_canon
            art = c.get(f"/api/artifacts/{j['asset_id']}").content
            with Image.open(BytesIO(art)) as canon_im:
                assert "Author" not in canon_im.info
            assert c.delete(f"/api/assets/{j['asset_id']}").status_code == 204

        assert c.post("/api/assets", files={"file": ("bad.png", b"not-an-image", "image/png")}).status_code == 422
        assert c.post("/api/assets", files={"file": ("big.png", b"0" * (10 * 1024 * 1024 + 1), "image/png")}).status_code == 413
        assert c.post("/api/assets", files={"file": ("txt.txt", b"hello", "text/plain")}).status_code == 422
        assert c.get("/api/assets/../../etc/passwd").status_code == 404
        assert c.get("/api/jobs/nonexistent-id").status_code == 404
        assert c.post("/api/jobs/protect", json={"asset_id": "x", "method": "invalid", "preset": "standard"}).status_code == 422
        assert (
            c.post(
                "/api/assets",
                headers={"Origin": "https://evil.example"},
                files={"file": ("a.png", _make_img((64, 64), "PNG"), "image/png")},
            ).status_code
            == 403
        )

        aid = c.post(
            "/api/assets",
            files={"file": ("bench.png", _make_img((512, 512), "PNG"), "image/png")},
        ).json()["asset_id"]
        canon_arr = np.asarray(
            Image.open(BytesIO(c.get(f"/api/artifacts/{aid}").content)),
            dtype=np.int16,
        )
        for idx in range(1, 6):
            jid = c.post(
                "/api/jobs/protect",
                json={"asset_id": aid, "method": "conventional", "preset": "standard"},
            ).json()["job_id"]
            for _ in range(120):
                st = c.get(f"/api/jobs/{jid}").json()
                if st["state"] == "succeeded":
                    break
                time.sleep(0.1)
            assert st["state"] == "succeeded"
            res = st["result"]
            h = c.get("/api/health").json()
            assert res["device"] == h["device"]
            assert res["elapsed_seconds"] > 0
            prot_resp = c.get(f"/api/artifacts/{jid}")
            assert prot_resp.status_code == 200
            prot_arr = np.asarray(Image.open(BytesIO(prot_resp.content)), dtype=np.int16)
            actual_max = int(np.abs(prot_arr - canon_arr).max())
            assert 0 < actual_max <= 4 and actual_max == res["max_pixel_change"]
            if h["cuda_available"]:
                assert h["allocated_mib"] >= 0 and h["reserved_mib"] >= 0
                print(
                    f"RUN_{idx}: device={res['device']} elapsed={res['elapsed_seconds']:.3f}s "
                    f"max={actual_max}/4 alloc_mib={h['allocated_mib']} resv_mib={h['reserved_mib']}"
                )
            else:
                print(
                    f"RUN_{idx}: device={res['device']} elapsed={res['elapsed_seconds']:.3f}s max={actual_max}/4"
                )
            assert c.delete(f"/api/jobs/{jid}").status_code == 204
            assert c.get(f"/api/artifacts/{jid}").status_code == 404
            assert c.get(f"/api/jobs/{jid}").status_code == 404
        assert c.delete(f"/api/assets/{aid}").status_code == 204
        assert c.get(f"/api/artifacts/{aid}").status_code == 404
        assert c.get(f"/api/assets/{aid}").status_code == 404

    db = sqlite3.connect(db_path)
    try:
        with db:
            db.execute("INSERT INTO assets(id, metadata, png, created) VALUES ('old_asset', '{}', zeroblob(4), unixepoch() - 90000)")
            db.execute("INSERT INTO jobs(id, asset_id, preset, method, state, stage, updated) VALUES ('old_job', 'old_asset', 'standard', 'conventional', 'succeeded', 'succeeded', unixepoch() - 90000)")
            db.execute("INSERT INTO assets(id, metadata, png, created) VALUES ('live_asset', '{}', zeroblob(4), unixepoch())")
            db.execute("INSERT INTO jobs(id, asset_id, preset, method, state, stage, updated) VALUES ('int_job', 'live_asset', 'standard', 'conventional', 'running', 'optimization', unixepoch())")
    finally:
        db.close()

    with TestClient(create_app(db_path), base_url="http://127.0.0.1") as c2:
        assert c2.get("/api/jobs/old_job").status_code == 404
        assert c2.get("/api/assets/old_asset").status_code == 404
        int_st = c2.get("/api/jobs/int_job").json()
        assert int_st["state"] == "failed" and int_st["error"]["code"] == "INTERRUPTED"
        assert c2.delete("/api/jobs/int_job").status_code == 204
        assert c2.delete("/api/assets/live_asset").status_code == 204
