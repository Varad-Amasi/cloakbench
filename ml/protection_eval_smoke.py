
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image, ImageDraw

from ml.editor_output import rejection_reason


def main():
    source = Path("runtime/cloak_smoke")
    output = Path("runtime/protection_eval_smoke")
    output /= datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)

    original = Image.open(
        source / "original.png"
    ).convert("RGB")

    protected = Image.open(
        source / "protected.png"
    ).convert("RGB")

    assert original.size == protected.size

    # Random-noise comparison.
    pixels = np.array(original, dtype=np.int16)
    rng = np.random.default_rng(42)
    noise = rng.integers(-4, 5, size=pixels.shape)

    random_image = Image.fromarray(
        np.clip(pixels + noise, 0, 255).astype(np.uint8)
    )

    config = yaml.safe_load(
        Path("configs/models.yaml").read_text(
            encoding="utf-8-sig"
        )
    )["primary_editor"]

    print("Loading primary editor...")

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        config["model_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
    )

    pipe.enable_model_cpu_offload()

    # Same editing region for every synthetic input.
    mask = Image.new("L", (512, 512), 0)
    ImageDraw.Draw(mask).rectangle(
        (85, 85, 365, 365), fill=255
    )

    mask.save(output / "mask.png")

    inputs = {
        "clean": original,
        "random_noise": random_image,
        "cloaked": protected,
    }

    for name, image in inputs.items():

        print("Evaluating:", name)

        image = image.resize(
            (512, 512),
            Image.Resampling.LANCZOS,
        )

        image.save(output / f"{name}_input.png")
        if name == "clean":
            # cloak_native_smoke consumes this shared synthetic fixture.
            image.save(output.parent / "clean_input.png")

        with torch.inference_mode():
            result = pipe(
                prompt="A green ceramic sphere on a grey background",
                image=image,
                mask_image=mask,
                height=512,
                width=512,
                num_inference_steps=20,
                guidance_scale=7.5,
                generator=torch.Generator("cpu").manual_seed(42),
            )

        if rejection_reason(result):
            print(name, "Output rejected by safety checker")
            continue

        result.images[0].save(
            output / f"{name}_edited.png"
        )

        print(name, "Completed")

    print("Evaluation completed:", output)


if __name__ == "__main__":
    main()
