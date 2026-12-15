"""Procedural, non-person scenes. Each layout belongs to one split only."""

import math
from random import Random

from PIL import Image, ImageDraw


def scene(split, seed):
    rng = Random(seed)

    def colour():
        return tuple(rng.randrange(24, 230) for _ in range(3))

    image = Image.new("RGB", (256, 256), colour())
    draw = ImageDraw.Draw(image)
    if split == "fixtures":
        family = "checkerboard"
        step = rng.choice([8, 16, 32, 64])
        for y in range(0, 256, step):
            for x in range(0, 256, step):
                draw.rectangle((x, y, x + step - 1, y + step - 1), fill=colour())
    elif split == "train":
        family = ("tiles", "hills", "shelves", "flowers", "ribbons")[seed % 5]
        if family == "tiles":
            for y in range(0, 256, 32):
                for x in range(0, 256, 32):
                    draw.rounded_rectangle(
                        (x, y, x + 29, y + 29), rng.randrange(12), colour()
                    )
        elif family == "hills":
            x = rng.randrange(180)
            draw.ellipse((x, 14, x + 60, 74), colour())
            for y in range(80, 256, 35):
                ridge = [(x, y + rng.randrange(-45, 45)) for x in range(0, 257, 32)]
                draw.polygon([*ridge, (256, 256), (0, 256)], colour())
        elif family == "shelves":
            for y in range(76, 256, 83):
                draw.line((0, y, 255, y), colour(), 5)
                x = 4
                while x < 245:
                    w = rng.randrange(7, 33)
                    draw.rectangle(
                        (x, y - rng.randrange(20, 70), x + w, y - 3), colour()
                    )
                    x += w + 4
        elif family == "flowers":
            for _ in range(10):
                x, y = rng.randrange(256), rng.randrange(256)
                r = rng.randrange(8, 32)
                petal = colour()
                for dx, dy in [(r, 0), (-r, 0), (0, r), (0, -r)]:
                    draw.ellipse(
                        (x + dx - r, y + dy - r, x + dx + r, y + dy + r), petal
                    )
                draw.ellipse((x - r, y - r, x + r, y + r), colour())
        else:
            for _ in range(14):
                phase = rng.random() * 6
                y = rng.randrange(256)
                draw.line(
                    [(x, y + 42 * math.sin(x / 35 + phase)) for x in range(256)],
                    colour(),
                    rng.randrange(3, 19),
                )
    elif split == "validation":
        family = "orbits" if seed % 2 else "pennants"
        if family == "orbits":
            for _ in range(12):
                x, y = rng.randrange(180), rng.randrange(180)
                draw.ellipse(
                    (x, y, x + rng.randrange(45, 155), y + rng.randrange(45, 155)),
                    outline=colour(),
                    width=rng.randrange(2, 14),
                )
        else:
            for y in range(0, 255, 64):
                for x in range(-10, 256, 45):
                    draw.polygon(
                        [
                            (x, y),
                            (x + 44, y),
                            (x + rng.randrange(44), y + rng.randrange(24, 64)),
                        ],
                        colour(),
                    )
    elif split == "locked_test":
        family = "pedestal"
        for _ in range(18):
            x = rng.randrange(256)
            draw.line((x, 0, x, 184), colour(), rng.randrange(2, 14))
        draw.rectangle((0, 184, 255, 255), colour())
        draw.ellipse((48, 164, 208, 212), colour())
        r = rng.randrange(35, 60)
        draw.rounded_rectangle(
            (128 - r, rng.randrange(63, 100), 128 + r, 184),
            rng.randrange(6, 33),
            (rng.randrange(190, 256), rng.randrange(60, 144), 35),
        )
    else:
        raise ValueError("Unsupported scene split")
    return family, image
