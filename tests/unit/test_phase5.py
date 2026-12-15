import json

import pytest
from PIL import Image


def test_registration_and_integrity(tmp_path):
    from scripts.phase5 import register, verify_record

    path = tmp_path / "train/a.png"
    path.parent.mkdir()
    Image.new("RGB", (256, 256), "red").save(path)
    row = register(tmp_path, "train", "a", "tiles", 51)
    assert row["width"] == row["height"] == 256
    assert len(row["pixel_sha256"]) == len(row["file_sha256"]) == 64
    verify_record(tmp_path, row)
    for bad in (
        {"license": ""},
        {"relative_path": "../a.png"},
        {"width": 2},
        {"split": "other"},
    ):
        with pytest.raises(ValueError):
            verify_record(tmp_path, row | bad)
    Image.new("RGB", (256, 256), "green").save(path)
    with pytest.raises(ValueError):
        verify_record(tmp_path, row)


def test_overlap_flags_family_exact_and_close_variants(tmp_path):
    from scripts.phase5 import audit, register

    rows = []
    for index, split in enumerate(["train", "validation", "locked_test"]):
        (tmp_path / split).mkdir()
        image = Image.new("RGB", (256, 256), "green")
        if index == 2:
            image.putpixel((1, 1), (150, 140, 130))
        image.save(tmp_path / split / f"a{index}.png")
        rows.append(
            register(
                tmp_path, split, f"a{index}", "shared" if index else "other", index
            )
        )
    report = audit(tmp_path, rows)
    assert report["exact"] == [["a0", "a1"]]
    assert report["families"] == ["shared"]
    assert len(report["near"]) == 2
    with pytest.raises(ValueError):
        audit(tmp_path, rows + rows[:1])


def test_locked_seeds_survive_training_expansion(tmp_path, monkeypatch):
    from scripts.phase5 import CONFIG, ROOT, generate, summary

    monkeypatch.setitem(CONFIG["counts"], "train", 212)
    rows = generate(tmp_path)
    locked = [r for r in rows if r["split"] == "locked_test"]
    assert locked[0]["generation_settings"]["seed"] == 51244
    original = json.loads((ROOT / "configs/phase5-lock.json").read_bytes())
    for split in ("validation", "locked_test", "fixtures"):
        assert summary(rows)["split_sha256"][split] == original["split_sha256"][split]


def test_freeze_and_loader(tmp_path):
    from scripts.phase5 import build, load_split, verify

    root = tmp_path / "version"
    lock = build(root)
    assert verify(root, lock)["counts"]["locked_test"] == 12
    pilot = list(load_split(root, "pilot", lock))
    assert len(pilot) == 32
    assert all(img.size == (256, 256) and img.mode == "RGB" for _, img in pilot)
    for split in ("development", "locked_test", "fixtures"):
        with pytest.raises(ValueError):
            list(load_split(root, split, lock))
    with pytest.raises(FileExistsError):
        build(root)
    from scripts.phase5 import batches

    train = set()
    for ids, images in batches(root, "train", lock, 17):
        assert images.shape == (len(ids), 256, 256, 3)
        assert images.dtype.name == "uint8"
        train.update(ids)
    validation = {key for key, _ in load_split(root, "validation", lock)}
    assert len(train) == 200 and len(validation) == 40
    assert train.isdisjoint(validation)
    assert {key for key, _ in pilot} <= train
    extra = root / "train/stray.png"
    extra.write_bytes(next((root / "locked_test").glob("*.png")).read_bytes())
    with pytest.raises(ValueError, match="inventory"):
        verify(root, lock)
    extra.unlink()
    with pytest.raises(ValueError, match="size"):
        verify(root, lock | {"total_bytes": 1})
    with pytest.raises(ValueError, match="digest"):
        list(load_split(root, "train", lock | {"split_sha256": {}}))
    scoring = root / "scoring.md"
    original = scoring.read_bytes()
    scoring.write_text("changed")
    with pytest.raises(ValueError):
        verify(root, lock)
    scoring.write_bytes(original)
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["pilot"][0] = manifest["locked_ids"][0]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        list(load_split(root, "pilot", lock))
