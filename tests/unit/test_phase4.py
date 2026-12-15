import csv
import json

import pytest
from PIL import Image

from evaluation import phase4
from evaluation.compression import compare


def test_matched_compression_separates_residual_and_codec_loss():
    image = Image.new("RGB", (13, 9), "blue")
    image.putpixel((5, 4), (255, 0, 0))
    rows = compare(image, image)
    assert all(row["residual"]["identical"] for row in rows.values())
    assert rows["T1"]["degradation"]["rms"] > 0
    assert rows["T4"]["settings"]["intermediate_size"] == [6, 4]
    assert rows["T4"]["settings"]["progressive"] is False
    with pytest.raises(ValueError):
        compare(image, image.resize((9, 13)))


def test_method_reports_keep_all_conditions(tmp_path, monkeypatch):
    records = []
    for n, method in enumerate(("C1", "C2", "C3")):
        path = method + ".png"
        Image.new("RGB", (13, 9), (n, n, n)).save(tmp_path / path)
        records.append(
            {
                "image_id": "sample",
                "condition_id": "T0",
                "method_id": method,
                "trial_id": method,
                "input": path,
                "input_sha256": str(n),
            }
        )
    monkeypatch.setattr(phase4, "verified_rows", lambda _: records)
    output = tmp_path / "report"
    with monkeypatch.context() as failure:

        def fail(*args):
            raise OSError("disk full")

        failure.setattr(phase4, "table", fail)
        with pytest.raises(OSError, match="disk full"):
            phase4.reports(tmp_path, output)
    assert not output.exists()
    summary = phase4.reports(tmp_path, output)
    assert len(json.loads((output / "manifest.json").read_bytes())["transforms"]) == 5
    html = (output / "report.html").read_text(encoding="utf8")
    assert html.count("<details open>") == 3 and html.count("<table>") == 6
    with pytest.raises(FileExistsError):
        phase4.reports(tmp_path, output)
    assert summary["T0"]["C3"]["residual"]["mean_rms"] == 2
    assert len(json.loads((output / "measurements.json").read_bytes())) == 15
    with (output / "C2.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 and all(r["method_id"] == "C2" for r in rows)
