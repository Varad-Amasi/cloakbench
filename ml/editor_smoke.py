
import argparse
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image, ImageDraw

from ml.editor_output import rejection_reason


def main():
    parser = argparse.ArgumentParser(description="Synthetic shape smoke only")
    parser.add_argument("--secondary", action="store_true")
    secondary = parser.parse_args().secondary
    spec = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8-sig"))[
        "secondary_editor" if secondary else "primary_editor"
    ]
    MODEL_ID = spec["model_id"]
    SIZE = 512
    SEED = 42

    output_dir = Path("runtime/secondary_smoke" if secondary else "runtime/editor_smoke")
    output_dir /= datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=False)

    # Create a synthetic test image
    image = Image.new("RGB", (SIZE, SIZE), "#dedede")
    draw = ImageDraw.Draw(image)
    draw.ellipse((156, 156, 356, 356), fill="red")

    # Define the editable region
    mask = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask).rectangle(
        (140, 140, 372, 372), fill=255
    )

    image.save(output_dir / "original.png")
    mask.save(output_dir / "mask.png")

    revision = spec["revision"]

    print("Model:", MODEL_ID)
    print("Revision:", revision)
    print("Loading diffusion editor...")

    start = time.perf_counter()

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        MODEL_ID,
        revision=revision,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True
    )

    pipe.enable_model_cpu_offload()

    print("Editor loaded successfully")
    print("Loading time:", round(
        time.perf_counter() - start, 2
    ), "seconds")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    print("Starting inference...")

    with torch.inference_mode():
        result = pipe(
            prompt="A blue ceramic sphere on a light grey background",
            image=image,
            mask_image=mask,
            height=SIZE,
            width=SIZE,
            num_inference_steps=20,
            guidance_scale=7.5,
            generator=torch.Generator("cpu").manual_seed(SEED)
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    if not secondary and rejection_reason(result):
        raise RuntimeError("Primary editor output lacks clearance")
    if any(result.nsfw_content_detected or []):
        raise RuntimeError("Output rejected by safety checker")

    output = result.images[0]
    output.save(output_dir / "edited.png")

    print("\n--- Editor Smoke Test ---")
    print("Inference successful:", True)
    print("Output dimensions:", output.size)
    print("Inference time:", round(elapsed, 2), "seconds")
    print("Peak allocated VRAM (MiB):", round(
        torch.cuda.max_memory_allocated() / 1024**2, 2
    ))
    print("Peak reserved VRAM (MiB):", round(
        torch.cuda.max_memory_reserved() / 1024**2, 2
    ))
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
