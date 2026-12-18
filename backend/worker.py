"""One durable queue and one inference thread per local application."""

import json
import math
import sqlite3
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace

import torch
import yaml
from PIL import Image

from backend.images import png, verify
from backend.registry import inspect_model
from ml.cloak import protect
from ml.contracts import CanonicalImage, ImageGeometry, ProtectionError
from ml.device import resolve_device
from ml.presets import load_preset

ROOT = Path(__file__).resolve().parents[1]


def load_local():
    from ml.encoders import VAEEncoder

    spec = yaml.safe_load(
        (ROOT / "configs/models.yaml").read_text(encoding="utf-8-sig")
    )
    return VAEEncoder(
        spec["surrogate"]["model_id"],
        spec["surrogate"]["revision"],
        resolve_device(),
        local_files_only=True,
    )


class Worker:
    def __init__(
        self,
        path,
        loader,
        checkpoint=ROOT / "checkpoints/selected",
        adapters=None,
        v2=None,
    ):
        self.learned, self.predict = inspect_model(checkpoint, adapters or {})
        self.v2 = v2
        self.path = path
        self.loader = loader
        self.encoder = None
        self.error = None
        self.stop = Event()
        self.wake = Event()
        self.thread = Thread(target=self.run, name="protection")

    @property
    def ready(self):
        return self.thread.is_alive() and self.encoder is not None and not self.error

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def start(self):
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS assets(
                id TEXT PRIMARY KEY, metadata TEXT, png BLOB,
                created INTEGER DEFAULT (unixepoch()))""")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, asset_id TEXT, preset TEXT,
                state TEXT DEFAULT 'queued', stage TEXT DEFAULT 'queued',
                completed INTEGER DEFAULT 0, total INTEGER DEFAULT 0,
                result TEXT, error TEXT, png BLOB,
                updated INTEGER DEFAULT (unixepoch()))""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
            if "method" not in columns:
                db.execute(
                    "ALTER TABLE jobs ADD COLUMN method TEXT NOT NULL DEFAULT 'conventional'"
                )
            if "weights" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN weights TEXT")
            db.execute("""UPDATE jobs SET state='failed', stage='failed', png=NULL,
                error='INTERRUPTED',updated=unixepoch() WHERE state='running'""")
            self.cleanup(db)
        self.thread.start()

    @staticmethod
    def cleanup(db):
        db.execute("""DELETE FROM jobs WHERE state IN ('failed','succeeded','cancelled')
                      AND updated < unixepoch()-86400""")
        db.execute("""DELETE FROM assets WHERE created < unixepoch()-86400
                      AND NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.asset_id=assets.id)""")

    def close(self):
        self.stop.set()
        self.wake.set()
        self.thread.join()

    def run(self):
        try:
            self.encoder = self.loader()
        except torch.cuda.OutOfMemoryError:
            self.error = "OUT_OF_MEMORY"
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            yaml.YAMLError,
        ):
            self.error = "MODEL_UNAVAILABLE"
        next_cleanup = monotonic() + 900
        while not self.stop.is_set():
            self.wake.clear()
            with self.transaction() as db:
                if monotonic() >= next_cleanup:
                    self.cleanup(db)
                    next_cleanup = monotonic() + 900
                job = db.execute("""SELECT * FROM jobs WHERE state='queued'
                                    ORDER BY rowid LIMIT 1""").fetchone()
                if job:
                    db.execute(
                        """UPDATE jobs SET state='running',stage='preparing'
                                  WHERE id=?""",
                        (job["id"],),
                    )
            if not job:
                self.wake.wait(timeout=max(0, next_cleanup - monotonic()))
                continue
            try:
                if job["method"] == "evaluation":
                    self.evaluate(job["id"])
                else:
                    self.process(job)
                continue
            except ProtectionError as exc:
                code = exc.code
            except torch.cuda.OutOfMemoryError:
                code = "OUT_OF_MEMORY"
            except Exception:  # noqa: BLE001 - isolate failures at the per-job boundary
                code = "PROCESSING_FAILED"
            with self.transaction() as db:
                db.execute(
                    """UPDATE jobs SET state='failed',stage='failed',
                              error=?,png=NULL,updated=unixepoch() WHERE id=?""",
                    (code, job["id"]),
                )

    def evaluate(self, key):
        from evaluation.__main__ import execute
        from evaluation.baselines import baseline_hashes
        from evaluation.manifest import plan
        from evaluation.report import export

        if not torch.cuda.is_available():
            raise ProtectionError("CUDA_UNAVAILABLE", "GPU required")
        try:
            spec = plan(
                baselines=baseline_hashes(ROOT / "runtime/dev_baselines", plan())
            )
        except (ValueError, OSError, KeyError) as exc:
            raise ProtectionError(
                "BASELINES_REQUIRED", "Regenerate synthetic inputs"
            ) from exc
        if spec["experiment_id"] != "p3-shapes-v1":
            raise ProtectionError("INVALID_MANIFEST", "Unknown pilot")
        if not (
            Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
        ).is_file():
            raise ProtectionError("METRICS_UNAVAILABLE", "Cache LPIPS first")
        folder = (
            ROOT / "runtime/phase3" / ("p3-lab-" + spec["frozen_config_digest"][:16])
        )
        with self.transaction() as db:
            db.execute("UPDATE jobs SET stage='evaluating' WHERE id=?", (key,))
        execute(
            SimpleNamespace(command="run", limit=None), spec, folder, worker_locked=True
        )
        summary = export(folder)
        if summary["statuses"].get("infrastructure_error"):
            raise ProtectionError("PILOT_INCOMPLETE", "Retry failed trials")
        with self.transaction() as db:
            db.execute(
                "UPDATE jobs SET state='succeeded',stage='succeeded',result=?,updated=unixepoch() WHERE id=?",
                (json.dumps({"run_id": folder.name}), key),
            )

    def process(self, job):
        if job["method"] == "conventional" and not self.encoder:
            raise ProtectionError(self.error or "MODEL_UNAVAILABLE", "Encoder unavailable")
        key = job["id"]
        with self.transaction() as db:
            asset = db.execute(
                "SELECT * FROM assets WHERE id=?", (job["asset_id"],)
            ).fetchone()
        if not asset:
            raise ProtectionError("ASSET_NOT_FOUND", "Asset missing")
        meta = json.loads(asset["metadata"])
        geometry = ImageGeometry(**{k: meta[k] for k in ImageGeometry.__annotations__})
        with Image.open(BytesIO(asset["png"])) as source:
            original = source.copy()
        canonical = CanonicalImage(
            asset["id"], original.copy(), meta["pixel_sha256"], geometry
        )
        preset = load_preset(job["preset"])

        def progress(stage, completed, total):
            with self.transaction() as db:
                db.execute(
                    "UPDATE jobs SET stage=?,completed=?,total=? WHERE id=?",
                    (stage, completed, total, key),
                )

        learned = job["method"] == "learned"
        if learned:
            if (
                not self.predict
                or job["weights"] != self.learned["weights_sha256"]
                or job["preset"] != self.learned["preset"]
            ):
                raise ProtectionError("CHECKPOINT_UNAVAILABLE", "Checkpoint changed")
            progress("inference", 0, 1)
            result = self.predict(canonical, preset, progress)
            if (
                result.model_revision != job["weights"]
                or result.config_digest != self.learned["config_digest"]
            ):
                raise ProtectionError("INVALID_OUTPUT", "Wrong model revision")
        elif job["method"] == "compression_aware":
            if not self.v2 or self.v2[:2] != (job["weights"], job["preset"]):
                raise ProtectionError("MODEL_UNAVAILABLE", "V2 adapter changed")
            result = self.v2[2](canonical, preset, progress)
            if result.model_revision != job["weights"]:
                raise ProtectionError("INVALID_OUTPUT", "Wrong V2 revision")
        elif job["method"] == "conventional":
            result = protect(canonical, preset, "conventional", self.encoder, progress)
        else:
            raise ProtectionError("UNSUPPORTED_METHOD", "Unknown method")
        if (
            result.method != job["method"]
            or result.preset != preset
            or result.status != "succeeded"
            or not math.isfinite(result.elapsed_seconds)
            or result.elapsed_seconds < 0
        ):
            raise ProtectionError("INVALID_OUTPUT", "Wrong inference result")
        total = 1 if learned else preset.iterations
        progress("verifying", total, total)
        if result.image.mode != "RGB" or result.image.size != original.size:
            raise ProtectionError("INVALID_OUTPUT", "Unexpected output format")
        with self.transaction() as db:
            db.execute("UPDATE jobs SET png=? WHERE id=?", (png(result.image), key))
            saved = db.execute("SELECT png FROM jobs WHERE id=?", (key,)).fetchone()[0]
            metrics = verify(original, saved, result, preset)
            if learned:
                metrics.update(
                    checkpoint_id=self.learned["checkpoint_id"],
                    architecture=self.learned["architecture"],
                )
            db.execute(
                """UPDATE jobs SET state='succeeded',stage='succeeded',
                          result=?,updated=unixepoch() WHERE id=?""",
                (json.dumps(metrics, allow_nan=False), key),
            )
