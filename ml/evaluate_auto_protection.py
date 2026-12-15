
from datetime import datetime
from pathlib import Path

import torch
import yaml
from diffusers import (
    DDIMScheduler,
    StableDiffusionInpaintPipeline,
)
from PIL import Image


def main():
    source = Path("runtime/auto_protection")
    output = Path("runtime/auto_evaluation") / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)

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

    mask = Image.open(source / "mask.png").convert("L")

    for seed in [5, 42]:
        for method in ["clean", "protected"]:
            print(f"\nEvaluating {method} / seed {seed}")

            image = Image.open(
                source / f"{method}.png"
            ).convert("RGB")

            with torch.inference_mode():
                result = pipe(
                    prompt="A dog resting on a sandy beach",
                    image=image,
                    mask_image=mask,
                    num_inference_steps=30,
                    guidance_scale=7.5,
                    strength=1.0,
                    eta=1.0,
                    generator=torch.Generator("cuda").manual_seed(seed),
                )

            flags = result.nsfw_content_detected

            if flags and len(flags) == len(result.images) and not any(flags):
                result.images[0].save(
                    output / f"{method}_{seed}.png"
                )
                print("Generated")
            else:
                print("Safety rejected or unverified")

    print("\nOutput directory:", output)
    print("EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
