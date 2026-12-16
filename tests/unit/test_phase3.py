import math

import pytest
from PIL import Image


def test_distortion_measures_signed_rgb_deltas_and_identical_pixels():
    from evaluation.metrics import measure

    a = Image.new("RGB", (8, 8), (255, 0, 64))
    b = Image.new("RGB", (8, 8), (252, 4, 64))
    same = measure(a, a)
    assert same["psnr_db"] == math.inf
    assert same["ssim"] == 1 and same["rms"] == 0
    changed = measure(a, b)
    assert changed["max_pixel_change"] == 4
    assert changed["mae"] == pytest.approx(7 / 3)
    assert changed["rms"] == pytest.approx(math.sqrt(25 / 3))
    assert changed["psnr_db"] == pytest.approx(38.9226, abs=0.001)
    assert measure(a.crop((0, 0, 1, 1)), b.crop((0, 0, 1, 1)))["ssim"] is None
    with pytest.raises(ValueError):
        measure(a, b.resize((2, 2)))


def test_codec_conditions_use_real_jpeg_and_restore_geometry():
    from io import BytesIO

    from PIL.JpegImagePlugin import get_sampling

    from evaluation.transforms import transform

    source = Image.new("RGB", (17, 9), "blue")
    source.putpixel((8, 4), (255, 0, 0))
    assert transform(source, "T0").image.tobytes() == source.tobytes()
    half = transform(source, "T2")
    assert half.settings["intermediate_size"] == [8, 4]
    assert half.image.size == source.size and half.image.tobytes() != source.tobytes()
    for condition, dc in (("T1", 8), ("T3", 16), ("T4", 8)):
        output = transform(source, condition)
        with Image.open(BytesIO(output.encoded)) as decoded:
            assert decoded.format == "JPEG" and decoded.size == source.size
            assert get_sampling(decoded) == 2
            assert decoded.quantization[0][0] == dc
            assert decoded.convert("RGB").tobytes() == output.image.tobytes()
    with pytest.raises(ValueError):
        transform(source, "unknown")


def test_manifest_plans_four_complete_groups_per_condition():
    from evaluation.manifest import plan

    manifest = plan()
    assert manifest["split"] == "development"
    assert manifest["planned_trials"] == 24
    assert manifest["editor"]["resolution"] == 512
    assert manifest["transforms"]["T1"]["subsampling"] == "4:2:0"
    assert manifest["metrics"]["lpips"] == "alex"
    assert len(manifest["rubric_sha256"]) == 64
    rows = manifest["trials"]
    assert rows == plan()["trials"]
    assert len({r["trial_id"] for r in rows}) == 24
    for image_id in ("DEV001", "DEV002", "DEV003", "DEV004"):
        for condition in ("T0", "T1"):
            group = [
                r
                for r in rows
                if (r["image_id"], r["condition_id"]) == (image_id, condition)
            ]
            assert sorted(r["method_id"] for r in group) == ["C1", "C2", "C3"]
            assert {r["seed"] for r in group} == {42}
            assert {r["editor_id"] for r in group} == {"primary_editor"}


def test_duplicate_condition_rejected(monkeypatch):
    from evaluation import manifest

    loads = manifest.json.loads

    def duplicate(data, **kwargs):
        value = loads(data, **kwargs)
        if isinstance(value, dict) and "conditions" in value:
            value["conditions"] = ["T0", "T0"]
        return value

    monkeypatch.setattr(manifest.json, "loads", duplicate)
    with pytest.raises(ValueError, match="grid"):
        manifest.plan()


def test_prepare_reopens_saved_rgb_and_separates_codec_loss(tmp_path):
    # Use the actual project fixture generator in a temporary working directory.
    from contextlib import chdir

    from evaluation.baselines import prepare_group
    from evaluation.manifest import plan
    from ml.generate_dev_dataset import main

    with chdir(tmp_path):
        main()
    folder = tmp_path / "DEV001"
    folder.mkdir()
    image = Image.open(tmp_path / "runtime/development/DEV001.png")
    image.save(folder / "clean.png")
    with pytest.raises(ValueError, match="hash"):
        prepare_group(tmp_path, "DEV001", plan() | {"pixel_sha256": {"DEV001": "bad"}})
    for name, offset in (("random_noise", 1), ("conventional", 4)):
        image.point(lambda n, change=offset: n + change).save(folder / (name + ".png"))
    rows = prepare_group(tmp_path, "DEV001", plan())
    assert len(rows) == 6
    pristine = rows["T0", "C3"]
    assert pristine.residual["rms"] == 4
    assert pristine.degradation["rms"] == 0
    assert rows["T1", "C1"].residual["rms"] == 0
    assert rows["T1", "C1"].degradation["rms"] > 0
    image.point(lambda n: n + 5).save(folder / "conventional.png")
    with pytest.raises(ValueError, match="bound"):
        prepare_group(tmp_path, "DEV001", plan())


@pytest.fixture
def base(tmp_path):
    from contextlib import chdir

    from ml.generate_dev_dataset import main

    with chdir(tmp_path):
        main()
    base = tmp_path / "baselines"
    for path in (tmp_path / "runtime/development").glob("*.png"):
        folder = base / path.stem
        folder.mkdir(parents=True)
        with Image.open(path) as image:
            for method, n in (("clean", 0), ("random_noise", 1), ("conventional", 4)):
                image.point(lambda v, offset=n: v + offset).save(
                    folder / (method + ".png")
                )

    from evaluation.benchmark import save
    from evaluation.manifest import digest, plan

    config = plan()
    records = []
    for image_id, clean in config["pixel_sha256"].items():
        for method in ("random_noise", "conventional"):
            with Image.open(base / image_id / (method + ".png")) as candidate:
                records.append(
                    {
                        "image_id": image_id,
                        "method": method,
                        "pixel_hash": clean,
                        "candidate_rgb_sha256": digest(candidate.tobytes()),
                        "preset": config["preset"],
                        "surrogate": config["surrogate"],
                    }
                )
    save(base / "metrics.json", records)
    return base


def test_mislabeled_baseline_rejected(tmp_path, base):
    from evaluation.benchmark import run

    sample = base / "DEV001"
    (sample / "conventional.png").write_bytes(
        (sample / "random_noise.png").read_bytes()
    )
    with pytest.raises(ValueError, match="baseline"):
        run(tmp_path / "pilot", base, None, limit=0)


def test_runner_persists_every_planned_row_and_retries_only_missing_outputs(
    tmp_path, base
):
    from types import SimpleNamespace

    from evaluation.benchmark import run

    calls = []

    def editor(**kwargs):
        calls.append(kwargs["seed"])
        if len(calls) == 2:
            raise TimeoutError("private failure")
        return SimpleNamespace(images=[kwargs["image"]], nsfw_content_detected=[False])

    folder = tmp_path / "pilot"
    rows = run(folder, base, editor, limit=3)
    assert len(rows) == 24
    assert [r["status"] for r in rows[:4]] == [
        "generated",
        "infrastructure_error",
        "generated",
        "pending",
    ]
    assert rows[1]["reason"] == "TimeoutError"
    resumed = run(folder, base, editor, limit=1)
    assert len(calls) == 4 and set(calls) == {42}
    assert resumed[0] == rows[0]
    assert resumed[1]["status"] == "generated" and len(resumed[1]["attempts"]) == 2
    assert resumed[1]["input_sha256"] == rows[1]["input_sha256"]
    assert resumed[3]["status"] == "pending"
    assert (folder / resumed[1]["output"]).is_file()
    assert resumed[1]["outcome"] == "unknown"
    (folder / resumed[1]["output"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        run(folder, base, editor, limit=1)


def test_runner_rejects_unverified_or_unusable_editor_responses(tmp_path, base):
    from types import SimpleNamespace

    from evaluation.benchmark import run

    example = Image.new("RGB", (512, 512))
    responses = iter(
        [
            ([example], None),
            ([example], [True]),
            ([], []),
            ([example.resize((1, 1))], [False]),
            ([example], [False]),
            ([example], [0]),
        ]
    )

    def editor(**kwargs):
        images, flags = next(responses)
        return SimpleNamespace(images=images, nsfw_content_detected=flags)

    folder = tmp_path / "pilot"
    rows = run(folder, base, editor, limit=6)
    assert rows[5]["reason"] == "unverified_safety"
    assert [r["status"] for r in rows[:5]] == ["no_output"] * 3 + [
        "unjudgeable",
        "generated",
    ]
    assert len(list((folder / "blind").glob("*.png"))) == 1
    assert rows[0]["reason"] == "unverified_safety"
    assert rows[1]["reason"] == "safety_rejected"
    assert rows[4]["attempts"][0]["editor_seconds"] >= 0
    assert (
        rows[4]["attempts"][0]["elapsed_seconds"]
        >= rows[4]["attempts"][0]["editor_seconds"]
    )


def test_exports_preserve_coverage_and_blind_the_reviewers(tmp_path, base):
    import csv
    import json
    from types import SimpleNamespace

    from evaluation.benchmark import run
    from evaluation.report import export

    def editor(**request):
        return SimpleNamespace(images=[request["image"]], nsfw_content_detected=[False])

    folder = tmp_path / "phase3/p3-test"
    run(folder, base, editor, limit=3)
    export(folder)
    from fastapi.testclient import TestClient

    from backend.app import create_app

    with TestClient(
        create_app(tmp_path / "test.db", object), base_url="http://localhost"
    ) as c:
        assert c.get("/api/reports").json() == ["p3-test"]
        url = "/api/reports/p3-test"
        report = c.get(url).json()
        assert report["editors"]["primary_editor"]["generated"] == 3
        assert len(c.get(url + "/export?format=csv").text.splitlines()) == 25
        assert (
            c.get(url + "/output/" + report["records"][0]["trial_id"]).headers[
                "content-type"
            ]
            == "image/png"
        )
        assert (
            c.get(url + "/output/" + report["records"][-1]["trial_id"]).status_code
            == 404
        )
        assert c.get("/api/reports/locked_test").status_code == 404

    def rows(name):
        with (folder / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    assert len(rows("trials.csv")) == 24
    assert len(rows("quality.csv")) == 24
    assert len(rows("attempts.csv")) == 3
    assert len(rows("blind/review.csv")) == 3
    assert set(rows("blind/review.csv")[0]) == {"file", "outcome", "quality", "reason"}
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["planned"] == 24 and summary["generated"] == 3
    assert summary["complete_groups"] == 1 and summary["scoreable"] == 0
    assert summary["by_condition"]["T0"]["C3"]["psr"] is None
    assert summary["by_condition"]["T0"]["C3"]["coverage"] == 0
    assert summary["jpeg_retention"]["C3"]["reason"] == "no_shared_eligible_groups"
    assert summary["quality"]["T0"]["C3"]["residual"]["mean_mae"] == 4
    assert summary["quality"]["T0"]["C1"]["residual"]["mean_psnr_db"] is None
    assert summary["quality"]["T1"]["C1"]["degradation"]["mean_mae"] > 0
    assert "SSIM" in (folder / "results.md").read_text()
    assert "Infinity" not in (folder / "summary.json").read_text()
    from zipfile import ZipFile

    with ZipFile(folder / "review.zip") as archive:
        assert len({entry.date_time for entry in archive.infolist()}) == 1
        assert set(archive.namelist()) == {
            "rubric.md",
            "review.csv",
            *(r["file"] for r in rows("blind/review.csv")),
        }
        assert b"C3" not in archive.read("review.csv")
    # A second export must not erase a reviewer who filled in the supplied sheet.
    sheet = folder / "blind/review.csv"
    edited = sheet.read_text().replace(",,,", ",unknown,artifacts,unclear")
    sheet.write_text(edited)
    export(folder)
    assert sheet.read_text() == edited
    sheet.write_text(edited.rstrip())
    run(folder, base, editor, limit=1)
    export(folder)
    assert len(rows("blind/review.csv")) == 4
    assert rows("blind/review.csv")[2]["reason"] == "unclear"
    first = next((folder / "blind").glob("*.png"))
    first.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        export(folder)


def test_missing_manifest_cannot_reset_attempts(tmp_path):
    from evaluation.benchmark import run

    ledger = tmp_path / "ledger.json"
    ledger.write_text('[{"attempts":[{}]}]')
    with pytest.raises(ValueError, match="manifest"):
        run(tmp_path, tmp_path, None, limit=0)
    assert ledger.read_text() == '[{"attempts":[{}]}]'


def test_frozen_evidence_checked_on_rating_and_export(tmp_path, base):
    from types import SimpleNamespace

    from evaluation.benchmark import read, run, save
    from evaluation.outcomes import submit
    from evaluation.report import export

    def edit(**kw):
        return SimpleNamespace(images=[kw["image"]], nsfw_content_detected=[False])

    folder = tmp_path / "pilot"
    run(folder, base, edit, limit=1)
    export(folder)
    manifest = folder / "run_manifest.json"
    original = read(manifest)
    save(manifest, original | {"prompt": "changed"})
    with pytest.raises(ValueError, match="integrity"):
        submit(folder, "member1", folder / "blind/review.csv")
    assert not (folder / "ratings.json").exists()
    with pytest.raises(ValueError, match="integrity"):
        export(folder)
    save(manifest, original)
    mask = folder / "mask.png"
    data = mask.read_bytes()
    mask.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        export(folder)
    mask.write_bytes(data)
    ledger = read(folder / "ledger.json")
    ledger[0]["residual"]["rms"] = 20
    save(folder / "ledger.json", ledger)
    with pytest.raises(ValueError, match="integrity"):
        export(folder)


def test_independent_ratings_keep_disagreements_unknown_until_resolved(tmp_path, base):
    import csv
    from types import SimpleNamespace

    from evaluation.benchmark import run
    from evaluation.outcomes import submit
    from evaluation.report import export

    folder = tmp_path / "pilot"

    def editor(**request):
        return SimpleNamespace(images=[request["image"]], nsfw_content_detected=[False])

    generated = run(folder, base, editor, limit=3)[:3]
    files = [r["output"].split("/")[-1] for r in generated]

    def rate(role, ratings):
        path = tmp_path / (role + ".csv")
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["file", "outcome", "quality", "reason"])
            for name, outcome in zip(files, ratings, strict=True):
                writer.writerow([name, outcome, "acceptable", "visible evidence"])
        submit(folder, role, path)

    rate("member1", ["success", "success", "failure"])
    assert export(folder)["scoreable"] == 0
    rate("member2", ["success", "success", "success"])
    assert export(folder)["scoreable"] == 2
    with pytest.raises(ValueError):
        rate("member2", ["success", "failure", "failure"])
    rate("resolution", ["", "", "failure"])
    results = export(folder)
    assert results["scoreable"] == 3
    assert results["by_condition"]["T0"]["C3"]["psr"] == 1
    assert results["by_condition"]["T0"]["C3"]["coverage"] == 0.25
    with (folder / "assessments.csv").open() as stream:
        ratings = {row["file"]: row for row in csv.DictReader(stream)}
    assert ratings[files[2]]["member1"] == "failure"
    assert ratings[files[2]]["member2"] == "success"
    assert ratings[files[2]]["resolution"] == "failure"


def test_paired_comparisons_require_shared_successful_clean_groups():
    from evaluation.report import summarize

    rows = []

    def group(image, condition, *outcomes):
        for method, outcome in zip(("C1", "C2", "C3"), outcomes, strict=True):
            rows.append(
                {
                    "condition_id": condition,
                    "image_id": image,
                    "method_id": method,
                    "task_id": "sphere",
                    "seed_slot": "s1",
                    "editor_id": "primary_editor",
                    "outcome": outcome,
                    "attempts": [{}],
                    "status": "generated",
                }
            )

    group("a", "T0", "success", "success", "failure")
    group("b", "T0", "success", "failure", "unknown")
    group("c", "T0", "failure", "failure", "failure")
    group("a", "T1", "success", "failure", "success")
    group("b", "T1", "success", "success", "failure")
    group("c", "T1", "success", "success", "unknown")
    summary = summarize(rows)
    c3 = summary["by_condition"]["T0"]["C3"]
    assert c3["eligible"] == 1 and c3["psr"] == 1
    assert c3["sensitivity"] == [0.5, 1.0]
    assert c3["wilson95"] == pytest.approx([0.20655, 1], abs=0.0001)
    assert summary["by_condition"]["T0"]["C1"]["edit_success_rate"] == pytest.approx(
        2 / 3
    )
    assert summary["v1_minus_noise"]["T0"] == {"paired": 1, "percentage_points": 100.0}
    assert summary["jpeg_retention"]["C3"] == {
        "paired": 1,
        "ratio": 0.0,
        "percentage_points": -100.0,
    }
    rows[2]["outcome"] = "success"
    assert summarize(rows)["jpeg_retention"]["C3"]["reason"] == "zero_pristine_psr"


def test_cli_dry_run_declares_scope_before_any_model_load(
    tmp_path, monkeypatch, capsys
):
    from evaluation.__main__ import main

    monkeypatch.chdir(tmp_path)
    main(["plan"])
    text = capsys.readouterr().out
    assert "24 trials" in text and "primary_editor" in text and "development" in text
    assert not list(tmp_path.iterdir())
    for invalid in ("../data", "locked_test", "/tmp/path"):
        with pytest.raises(SystemExit):
            main(["run", "--run", invalid])
