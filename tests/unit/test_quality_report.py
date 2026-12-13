
import json

from ml.quality_report import build_quality_report


def sample_metrics(**overrides):
    metrics = {
        "psnr_db": 38.0,
        "ssim": 0.99,
        "lpips": 0.01,
        "max_pixel_change": 4,
        "mean_pixel_change": 0.25,
    }
    metrics.update(overrides)
    return metrics


def test_high_fidelity():
    report = build_quality_report(sample_metrics())

    assert report["quality_status"] == "high_fidelity"
    assert not report["manual_review_recommended"]


def test_localized_artifacts():
    report = build_quality_report(
        sample_metrics(max_pixel_change=211)
    )

    assert report["manual_review_recommended"]
    assert len(report["warnings"]) == 1


def test_low_quality():
    report = build_quality_report(
        sample_metrics(
            psnr_db=20,
            ssim=0.80,
            lpips=0.20,
            max_pixel_change=200,
        )
    )

    assert report["quality_status"] == "review_required"
    assert len(report["warnings"]) == 4


def test_identical_images():
    report = build_quality_report(
        sample_metrics(
            psnr_db=None,
            ssim=1.0,
            lpips=0.0,
            max_pixel_change=0,
            mean_pixel_change=0.0,
        )
    )

    assert report["quality_status"] == "identical"


def test_no_false_protection_claim():
    report = build_quality_report(sample_metrics())

    assert report["protection_verified"] is False


def test_json_compatibility():
    report = build_quality_report(sample_metrics())
    json.dumps(report, allow_nan=False)
