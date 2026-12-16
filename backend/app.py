"""Local API. Run one uvicorn process on loopback."""

import json
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Literal, get_args
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock
from PIL import Image, ImageCms
from pydantic import BaseModel, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.images import MAX_BYTES, decode, difference_map
from backend.reports import routes
from backend.worker import ROOT, Worker, load_local
from evaluation.compression import saved_pair
from evaluation.transforms import CONDITIONS, transform
from ml.contracts import PreprocessConfig, PresetName, ProtectionError
from ml.device import get_device_info


class ProtectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    asset_id: str
    method: Literal["conventional", "learned", "compression_aware"]
    preset: PresetName


class PilotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    manifest: Literal["p3-shapes-v1"]


def create_app(
    path: Path = ROOT / "runtime/app.sqlite",
    loader=load_local,
    *,
    checkpoint=ROOT / "checkpoints/selected",
    adapters=None,
    v2=None,
):
    if v2 is not None and (
        not isinstance(v2[0], str)
        or not v2[0].strip()
        or v2[1] not in get_args(PresetName)
        or not callable(v2[2])
    ):
        raise ValueError("Invalid V2 registration")
    worker: Worker

    @asynccontextmanager
    async def lifespan(app):
        nonlocal worker
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=0):
            worker = Worker(path, loader, checkpoint, adapters, v2)
            worker.start()
            try:
                yield
            finally:
                worker.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
    app.include_router(routes(path.parent / "phase3"))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def local(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Foreign origin"}, 403)
        if request.method == "POST":
            size = request.headers.get("content-length", "")
            if not size.isdecimal() or "transfer-encoding" in request.headers:
                return JSONResponse({"detail": "Content-Length required"}, 411)
            if int(size) > MAX_BYTES + 65536:
                return JSONResponse({"detail": "Upload exceeds 10 MiB"}, 413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'"
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            {"detail": "Invalid request or unsupported method/preset"}, 422
        )

    @app.exception_handler(Exception)
    async def failure(request, exc):
        return JSONResponse({"detail": "Local processing failed"}, 500)

    @app.get("/api/health")
    def health():
        return {
            "worker": worker.thread.is_alive(),
            "ready": worker.ready,
            "error": worker.error,
            **get_device_info(),
        }

    @app.get("/api/capabilities")
    @app.get("/api/models")
    def capabilities():
        return {
            "learned": worker.learned
            | {"ready": worker.thread.is_alive() and worker.predict is not None},
            "conventional": {
                "version": "V1",
                "ready": worker.ready,
                "model_revision": getattr(worker.encoder, "revision", None),
                "max_long_edge": PreprocessConfig().max_long_edge,
                "presets": get_args(PresetName),
                "reason": None
                if worker.ready
                else worker.error or "Encoder unavailable or loading",
            },
            "compression_aware": {
                "version": "V2",
                "ready": worker.thread.is_alive() and v2 is not None,
                "presets": [v2[1]] if v2 else [],
                "model_revision": v2[0] if v2 else None,
                "reason": None if v2 else "Compression-aware adapter unavailable",
            },
        }

    @app.post("/api/assets", status_code=201)
    def upload(file: UploadFile):
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Upload exceeds 10 MiB")
        try:
            content, meta = decode(data)
        except ProtectionError as exc:
            raise HTTPException(413 if exc.code == "TOO_LARGE" else 422, str(exc))
        except Image.DecompressionBombError:
            raise HTTPException(413, "Image exceeds 16 megapixels")
        except (ValueError, OSError, SyntaxError, ImageCms.PyCMSError):
            raise HTTPException(
                422, "Use a valid still PNG, JPEG or WebP with a valid color profile"
            )
        key = uuid4().hex
        with worker.transaction() as db:
            db.execute(
                "INSERT INTO assets(id,metadata,png) VALUES(?,?,?)",
                (key, json.dumps(meta), content),
            )
        return {"asset_id": key, **meta}

    @app.get("/api/assets/{key}")
    def asset_info(key: str):
        with worker.transaction() as db:
            row = db.execute(
                "SELECT metadata FROM assets WHERE id=?", (key,)
            ).fetchone()
            if not row:
                raise HTTPException(404, "Unknown asset")
            jobs = db.execute(
                "SELECT id FROM jobs WHERE asset_id=? ORDER BY rowid DESC", (key,)
            ).fetchall()
        return {
            "asset_id": key,
            **json.loads(row["metadata"]),
            "job_ids": [job["id"] for job in jobs],
        }

    @app.post("/api/jobs/protect", status_code=202)
    def submit(body: ProtectionRequest):
        key = uuid4().hex
        model = capabilities()[body.method]
        if body.method != "conventional" and not model["ready"]:
            raise HTTPException(422, model["reason"] or "Learned method unavailable")
        if body.preset not in model["presets"]:
            raise HTTPException(422, "Unsupported preset")
        with worker.transaction() as db:
            if not db.execute(
                "SELECT 1 FROM assets WHERE id=?", (body.asset_id,)
            ).fetchone():
                raise HTTPException(404, "Unknown asset")
            if not model["ready"]:
                raise HTTPException(
                    503, worker.error or "Worker unavailable or loading"
                )
            db.execute(
                "INSERT INTO jobs(id,asset_id,preset,method,weights) VALUES(?,?,?,?,?)",
                (
                    key,
                    body.asset_id,
                    body.preset,
                    body.method,
                    model["model_revision"]
                    if body.method == "compression_aware"
                    else model.get("weights_sha256"),
                ),
            )
        worker.wake.set()
        return {"job_id": key, "state": "queued"}

    @app.post("/api/jobs/evaluate", status_code=202)
    def evaluate(body: PilotRequest):
        if path != ROOT / "runtime/app.sqlite" or not worker.thread.is_alive():
            raise HTTPException(503, "Development worker unavailable")
        key = uuid4().hex
        with worker.transaction() as db:
            if db.execute(
                "SELECT 1 FROM jobs WHERE method='evaluation' AND state IN ('queued','running')"
            ).fetchone():
                raise HTTPException(409, "Pilot already active")
            db.execute("INSERT INTO jobs(id,method) VALUES(?,'evaluation')", (key,))
        worker.wake.set()
        return {"job_id": key, "state": "queued"}

    @app.get("/api/jobs/{key}")
    def status(key: str):
        with worker.transaction() as db:
            row = db.execute(
                """SELECT id AS job_id,asset_id,preset,method,state,stage,completed,
                                total,result,error FROM jobs WHERE id=?""",
                (key,),
            ).fetchone()
        if not row:
            raise HTTPException(404, "Unknown job")
        return {
            **row,
            "result": json.loads(row["result"]) if row["result"] else None,
            "error": {"code": row["error"]} if row["error"] else None,
        }

    def completed_pair(key: str):
        with worker.transaction() as db:
            row = db.execute(
                """SELECT a.png AS original, j.png, j.result FROM jobs j
                   JOIN assets a ON a.id=j.asset_id
                   WHERE j.id=? AND j.state='succeeded'""",
                (key,),
            ).fetchone()
        if not row:
            raise HTTPException(404, "No completed result")
        return row

    @app.get("/api/jobs/{key}/compression/{condition}/{side}")
    def preview(key: str, condition: str, side: Literal["clean", "protected"]):
        if condition not in CONDITIONS:
            raise HTTPException(422, "Unknown transform")
        row = completed_pair(key)
        with Image.open(
            BytesIO(row["original" if side == "clean" else "png"])
        ) as image:
            transformed = transform(image, condition)
        return Response(
            transformed.encoded,
            media_type="image/" + transformed.settings["codec"].lower(),
        )

    @app.get("/api/jobs/{key}/compression")
    def compression(key: str):
        row = completed_pair(key)
        result = json.loads(row["result"])
        return {
            "job_id": key,
            "method": result["method"],
            "preset": result["preset"],
            "model_revision": result["model_revision"],
            "config_digest": result["config_digest"],
            "checkpoint_id": result.get("checkpoint_id"),
            "conditions": saved_pair(row["original"], row["png"]),
        }

    @app.get("/api/artifacts/{key}")
    def artifact(key: str, view: Literal["image", "difference"] = "image"):
        with worker.transaction() as db:
            if view == "difference":
                row = db.execute(
                    """SELECT a.png AS original, j.png FROM jobs j
                       JOIN assets a ON a.id=j.asset_id
                       WHERE j.id=? AND j.state='succeeded'""",
                    (key,),
                ).fetchone()
            else:
                row = db.execute(
                    """SELECT png FROM assets WHERE id=? UNION ALL
                       SELECT png FROM jobs WHERE id=? AND state='succeeded' AND png IS NOT NULL""",
                    (key, key),
                ).fetchone()
        if not row:
            raise HTTPException(404, "Unknown artifact")
        data = row["png"]
        if view == "difference":
            data = difference_map(row["original"], data)
        return Response(data, media_type="image/png")

    @app.delete("/api/jobs/{key}", status_code=204)
    def delete_job(key: str):
        with worker.transaction() as db:
            row = db.execute("SELECT state FROM jobs WHERE id=?", (key,)).fetchone()
            if not row:
                raise HTTPException(404, "Unknown job")
            if row["state"] in ("queued", "running"):
                raise HTTPException(409, "Job still active")
            db.execute("DELETE FROM jobs WHERE id=?", (key,))

    @app.delete("/api/assets/{key}", status_code=204)
    def delete_asset(key: str):
        with worker.transaction() as db:
            if db.execute("SELECT 1 FROM jobs WHERE asset_id=?", (key,)).fetchone():
                raise HTTPException(409, "Delete associated jobs first")
            if not db.execute("DELETE FROM assets WHERE id=?", (key,)).rowcount:
                raise HTTPException(404, "Unknown asset")

    dist = ROOT / "frontend/dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app


app = create_app()
