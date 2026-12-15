
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    SIZE = 512

    output = Path("runtime/development")
    output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    manifest = []

    for i in range(1, 5):

        if i == 1:
            image = Image.new(
                "RGB", (SIZE, SIZE), "#cccccc"
            )

        elif i == 2:
            gradient = np.tile(
                np.linspace(100, 230, SIZE),
                (SIZE, 1),
            ).astype(np.uint8)

            image = Image.fromarray(
                gradient
            ).convert("RGB")

        elif i == 3:
            texture = rng.normal(
                190, 12, (SIZE, SIZE, 3)
            )

            image = Image.fromarray(
                np.clip(texture, 0, 255).astype(np.uint8)
            )

        else:
            image = Image.new(
                "RGB", (SIZE, SIZE), "#d5d0c8"
            )

        draw = ImageDraw.Draw(image)

        draw.ellipse(
            (100, 100, 340, 340),
            fill="#b04040",
        )

        draw.rectangle(
            (280, 280, 450, 450),
            fill="#4060b0",
        )

        if i == 4:
            draw.polygon(
                [(380, 60), (470, 180), (310, 180)],
                fill="#d9ac40",
            )

        image_id = f"DEV{i:03d}"
        filename = f"{image_id}.png"

        image.save(output / filename)

        manifest.append({
            "image_id": image_id,
            "filename": filename,
            "width": SIZE,
            "height": SIZE,
            "split": "development",
            "provenance": "Programmatically generated",
        })

        print("Created:", filename)

    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nDataset created successfully")
    print("Total images:", len(manifest))
    print("Location:", output)


if __name__ == "__main__":
    main()
