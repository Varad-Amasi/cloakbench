"""Measure paired input quality without invoking an editor."""

from io import BytesIO

from PIL import Image

from evaluation.benchmark import json_metrics
from evaluation.metrics import measure
from evaluation.transforms import CONDITIONS, transform


def compare(clean, candidate, perceptual=None):
    rows = {}
    for condition in CONDITIONS:
        reference = transform(clean, condition)
        output = transform(candidate, condition)
        if reference.settings != output.settings:
            raise ValueError("Mismatched transform geometry or settings")
        rows[condition] = {
            "settings": output.settings,
            "residual": json_metrics(
                measure(reference.image, output.image, perceptual=perceptual)
            ),
            "degradation": json_metrics(
                measure(candidate, output.image, perceptual=perceptual)
            ),
        }
    return rows


def saved_pair(original, protected):
    with (
        Image.open(BytesIO(original)) as clean,
        Image.open(BytesIO(protected)) as candidate,
    ):
        return compare(clean, candidate)
