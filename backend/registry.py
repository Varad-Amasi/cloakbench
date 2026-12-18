"""Local artifact contract. Executable adapters come only from application code."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Annotated, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors import SafetensorError
from safetensors.torch import load

from ml.contracts import PresetName

ROOT = Path(__file__).resolve().parents[1]
Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")]
Digest = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]


class Checkpoint(BaseModel):
    model_config = ConfigDict(strict=True)
    schema_version: Literal[1]
    run_id: Name
    checkpoint_id: Name
    architecture: Name
    state: Literal["initialization", "intermediate", "selected", "frozen"]
    preset: PresetName
    max_long_edge: Literal[256]
    dataset_sha256: Digest
    config_digest: Digest
    weights_sha256: Digest
    tensors: dict[Name, list[int]] = Field(min_length=1)


class Training(BaseModel):
    model_config = ConfigDict(strict=True)
    run_id: Name
    architecture: Name
    dataset_sha256: Digest
    config_digest: Digest
    best_checkpoint: Name
    last_checkpoint: Name
    selection_split: Literal["validation", "development"]
    steps: int = Field(gt=0)
    stop_reason: Name


class RegistryValidationError(ValueError):
    """Safe, user-facing checkpoint or training validation failure."""


def _check_digest(value: str, label: str) -> None:
    if set(value) == {"0"}:
        raise RegistryValidationError(f"Invalid {label} placeholder digest")


def read_training(folder, checkpoint):
    summary_path = folder / "training_summary.json"
    if not summary_path.is_file():
        raise RegistryValidationError("Missing training_summary.json")
    summary = Training.model_validate_json(summary_path.read_bytes())
    if any(
        getattr(summary, k) != getattr(checkpoint, k)
        for k in ("run_id", "architecture", "dataset_sha256", "config_digest")
    ):
        raise RegistryValidationError("Run mismatch")
    if summary.best_checkpoint != checkpoint.checkpoint_id:
        raise RegistryValidationError("Checkpoint selection mismatch")
    history_path = folder / "training_history.csv"
    if not history_path.is_file():
        raise RegistryValidationError("Missing training_history.csv")
    history = []
    with history_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            step = int(row["step"])
            losses = [float(row[k]) for k in ("train_loss", "validation_loss")]
            if step <= (history[-1]["step"] if history else 0) or not all(
                map(math.isfinite, losses)
            ):
                raise RegistryValidationError("Invalid history")
            history.append(
                {"step": step, "train_loss": losses[0], "validation_loss": losses[1]}
            )
    if not history or history[-1]["step"] != summary.steps:
        raise RegistryValidationError("Incomplete history")
    return summary.model_dump() | {"history": history}


def inspect_model(folder, adapters):
    status = {
        "version": "C5",
        "ready": False,
        "presets": [],
        "reason": "Checkpoint missing",
    }
    path = folder / "checkpoint_manifest.json"
    if not path.is_file():
        return status, None
    try:
        meta = Checkpoint.model_validate_json(path.read_bytes())
        status.update(meta.model_dump(exclude={"tensors"}))
        _check_digest(meta.dataset_sha256, "dataset")
        _check_digest(meta.config_digest, "config")
        _check_digest(meta.weights_sha256, "weights")
        if meta.state not in ("selected", "frozen"):
            return status | {"reason": "Checkpoint has not been selected"}, None
        lock = json.loads((ROOT / "configs/phase5-lock.json").read_bytes())
        status["evaluation_dataset_sha256"] = lock["manifest_sha256"]
        status["training"] = read_training(folder, meta)
        weights_path = folder / "model.safetensors"
        if not weights_path.is_file():
            raise RegistryValidationError("Missing model.safetensors")
        data = weights_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != meta.weights_sha256:
            raise RegistryValidationError("Digest mismatch")
        tensors = load(data)
        if {k: list(v.shape) for k, v in tensors.items()} != meta.tensors or any(
            not v.numel() or not torch.isfinite(v).all() for v in tensors.values()
        ):
            raise RegistryValidationError("Invalid tensors")
        status.update(
            weight_bytes=len(data), parameters=sum(v.numel() for v in tensors.values())
        )
        adapter = adapters.get(meta.architecture)
        if adapter is None:
            return status | {
                "reason": "No approved adapter for this architecture"
            }, None
        expected_dataset = getattr(adapter, "dataset_sha256", None)
        if (
            not isinstance(expected_dataset, str)
            or not re.fullmatch(r"[a-f0-9]{64}", expected_dataset)
            or set(expected_dataset) == {"0"}
        ):
            raise RegistryValidationError(
                "Adapter missing valid training dataset digest"
            )
        if meta.dataset_sha256 != expected_dataset:
            raise RegistryValidationError("Dataset mismatch")
        if (
            adapter.shapes != meta.tensors
            or adapter.weights_sha256 != meta.weights_sha256
            or adapter.config_digest != meta.config_digest
            or adapter.preset != meta.preset
        ):
            raise RegistryValidationError("Incompatible adapter")
        predict = adapter.load(tensors, meta)
        if not callable(predict):
            raise TypeError("Missing inference callable")
        return status | {
            "ready": True,
            "reason": None,
            "presets": [meta.preset],
            "model_revision": meta.weights_sha256,
        }, predict
    except RegistryValidationError as exc:
        return status | {"reason": str(exc)}, None
    except (
        AttributeError,
        ImportError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        OverflowError,
        csv.Error,
        SafetensorError,
    ):
        return status | {"reason": "Invalid checkpoint or training records"}, None
