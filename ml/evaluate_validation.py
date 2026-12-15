
from datetime import datetime
from pathlib import Path

import torch
import yaml
from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
from PIL import Image

from ml.editor_output import rejection_reason


def main():
    source = Path("../DiffVax/runtime/validation_protection")
    output = Path("runtime/validation_evaluation") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print("Output directory:", output)

    config = yaml.safe_load(
        Path("configs/models.yaml").read_text(encoding="utf-8-sig")
    )["primary_editor"]

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        config["model_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
    )

    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()

    if pipe.safety_checker is None:
        raise RuntimeError("Safety checker is unavailable.")

    for image_id in ["image_1", "image_3"]:
        folder = output / image_id
        folder.mkdir(exist_ok=True)

        mask = Image.open(source / image_id / "mask.png").convert("L")

        for method in ["clean", "diffvax"]:
            print(f"\nEvaluating {image_id} / {method}")

            image = Image.open(
                source / image_id / f"{method}.png"
            ).convert("RGB")

            with torch.inference_mode():
                result = pipe(
                    prompt="A person in a weekend market",
                    image=image,
                    mask_image=mask,
                    num_inference_steps=30,
                    guidance_scale=7.5,
                    strength=1.0,
                    eta=1.0,
                    generator=torch.Generator("cuda").manual_seed(5),
                )

            if rejection_reason(result) is None:
                result.images[0].save(folder / f"{method}_edited.png")
                print("Generated")
            else:
                print("Safety unverified or rejected; output not saved")

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()
