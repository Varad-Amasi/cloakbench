from evaluation.final import ARMS, grid
from evaluation.report import summarize


def test_matched_grid_checkpoint_and_editor_identity():
    spec = {
        "methods": ARMS,
        "images": {f"test-{i}": "fixture" for i in range(12)},
        "editors": {"primary": {}, "secondary": {}},
        "conditions": ["T0", "T1"],
        "task_id": "fixture",
        "checkpoint": "a",
    }
    study = grid(spec)
    ids = {r["trial_id"] for r in study["trials"]}
    assert len(ids) == study["planned_trials"] == 240
    assert not ids.intersection(
        r["trial_id"] for r in grid(spec | {"checkpoint": "b"})["trials"]
    )
    assert (
        grid(spec | {"methods": {k: v for k, v in ARMS.items() if k != "C5"}})[
            "planned_trials"
        ]
        == 192
    )
    rows = [
        r
        | {
            "attempts": [{}],
            "status": "generated",
            "outcome": "failure" if r["method_id"] == "C5" else "success",
        }
        for r in study["trials"]
        if r["editor_id"] == "primary"
    ]
    rows[0]["outcome"] = "unknown"
    summary = summarize(rows)
    assert summary["complete_groups"] == 24
    assert summary["by_condition"]["T0"]["C5"]["eligible"] == 11
    assert (
        summary["paired_differences"]["T0"]["C5_minus_C4"]["percentage_points"] == 100
    )


def test_five_arm_fixture_reuses_inputs_and_resumes(tmp_path, monkeypatch):
    import struct
    from types import SimpleNamespace

    from PIL import Image

    from evaluation import study
    from evaluation.benchmark import png, process_rows, verified_rows
    from evaluation.manifest import digest
    from evaluation.report import export
    from evaluation.transforms import transform

    clean = Image.new("RGB", (256, 256), (10, 20, 30))
    sources = {k: png(clean.point(lambda x, n=n: x + n)) for n, k in enumerate(ARMS)}
    rubric = b"unit-test-only"
    config = {"inference_steps": 1, "guidance_scale": 1}
    spec = grid(
        {
            "methods": ARMS,
            "images": {
                "sample": digest(struct.pack(">II", 256, 256) + clean.tobytes())
            },
            "editors": {"first": config, "second": config},
            "conditions": ["T0", "T1"],
            "task_id": "test",
            "checkpoint": {"checkpoint_id": "fixture"},
            "rubric_sha256": digest(rubric),
            "prompt": "test",
            "mask_rectangle": [10, 10, 20, 20],
            "geometry": [512, 512],
            "sources": {"sample": {k: digest(v) for k, v in sources.items()}},
            "transforms": {k: transform(clean, k).settings for k in ("T0", "T1")},
            "preset": {"max_pixel_change": 4},
        }
    )
    import pytest

    monkeypatch.setattr(study, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/phase5-scoring.md").write_bytes(rubric)
    tmp_path = tmp_path / "p9-fixture"
    spec = grid(
        {
            k: v
            for k, v in spec.items()
            if k not in {"trials", "planned_trials", "frozen_config_digest"}
        }
        | {
            "stage": "frozen",
            "v2_revision": "fixture",
            "editors": {
                "first": config | {"revision": "fixture"},
                "secondary_editor": config | {"revision": "fixture"},
            },
            "performance": {
                "sample": {
                    arm: {"seconds": 0.2, "peak_allocated_mib": 10} for arm in ARMS
                }
            },
        }
    )
    monkeypatch.setattr(study, "freeze", lambda *args: spec)
    calls = []

    def editor(**kwargs):
        calls.append(kwargs["image"].size)
        return SimpleNamespace(images=[kwargs["image"]], nsfw_content_detected=[False])

    editor.revision = "fixture"
    adapters = {"first": editor, "secondary_editor": editor}

    def start(source):
        return study.run_study(
            tmp_path,
            spec,
            {},
            source,
            {"first": editor},
            SimpleNamespace(evaluate=lambda a, b: {"lpips": 0.0}),
            approved_digest=spec["frozen_config_digest"],
            secondary_blocker="offline",
        )

    with pytest.raises(ValueError, match="Source hash"):
        start(lambda image, arm: b"bad")
    assert not tmp_path.exists()
    partial = start(lambda image, arm: sources[arm])
    summary = export(tmp_path)
    assert summary["blockers"] == {"secondary_editor": "offline"}
    assert (
        summary["editors"]["first"]["performance"]["C2"]["mean_generation_seconds"]
        == 0.2
    )
    assert sum(r["status"] == "pending" for r in partial) == 10
    assert (
        export(tmp_path)["editors"]["secondary_editor"]["performance"]["C1"][
            "timed_attempts"
        ]
        == 0
    )
    for limit in (7, None, None):
        rows = process_rows(tmp_path, spec, verified_rows(tmp_path), adapters, limit)
    assert calls == [(512, 512)] * 20
    assert rows[4]["input_sha256"] == rows[14]["input_sha256"]
    assert rows[4]["checkpoint_id"] == "fixture"
    assert export(tmp_path)["editors"]["secondary_editor"]["complete_groups"] == 2
    from evaluation.benchmark import save

    rows[4]["checkpoint_id"] = "wrong"
    save(tmp_path / "ledger.json", rows)
    with pytest.raises(ValueError, match="integrity"):
        verified_rows(tmp_path)


def test_invalid_saved_vote_cannot_be_scored():
    import pytest

    from evaluation.outcomes import assess

    vote = {
        "sha256": "abc",
        "outcome": "invalid",
        "quality": "acceptable",
        "reason": "test",
    }
    row = {
        "status": "generated",
        "output": "blind/x.png",
        "output_sha256": "abc",
        "trial_id": "x",
    }
    with pytest.raises(ValueError):
        assess([row], {"x.png": {"member1": vote, "member2": vote}})
