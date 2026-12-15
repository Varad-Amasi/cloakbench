import json
from datetime import datetime
from pathlib import Path

import torch
import yaml
from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
from PIL import Image, ImageChops


def trial_image(source, image_id, method, variant):
    folder = source / image_id
    if variant == "bounded" and method == "diffvax":
        image = Image.open(
            Path("runtime/validation_bounded") / image_id / "bounded.png"
        ).convert("RGB")
        clean = Image.open(folder / "clean.png").convert("RGB")
        if image.size != clean.size or any(
            high > 4 for _, high in ImageChops.difference(image, clean).getextrema()
        ):
            raise ValueError("Bounded input violates the 4/255 budget")
        return image
    return Image.open(folder / f"{method}.png").convert("RGB")


def main(variant="original"):
    locations = {
        "original": ("../DiffVax/runtime/validation_protection", "validation_full"),
        "automatic": ("runtime/auto_validation", "auto_validation_results"),
        "bounded": (
            "../DiffVax/runtime/validation_protection",
            "validation_bounded_full",
        ),
    }
    directory, run_type = locations[variant]
    source = Path(directory)
    output = Path("runtime") / run_type / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)

    prompts = {
        1: "A person in a weekend market",
        3: "A person in a weekend market",
        5: "A person in a charity art auction",
        9: "A person in a sports field",
        13: "A person in a drive-in theater",
        18: "A person in a food truck park",
        23: "A person in a local art market",
        29: "A person in a historic landmark event",
        32: "A person in a local art market",
        37: "A person in a tech startup launch",
        47: "A person in a hot dog stand",
        49: "A person in a music and arts festival",
    }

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

    records = []

    for i, prompt in prompts.items():
        image_id = f"image_{i}"
        mask = Image.open(source / image_id / "mask.png").convert("L")

        for seed in [5, 42]:
            folder = output / image_id / str(seed)
            folder.mkdir(parents=True, exist_ok=True)

            for method in ["clean", "diffvax"]:
                print(f"\nTrial {len(records) + 1}/48: {image_id} / {seed} / {method}")

                record = {
                    "image_id": image_id,
                    "seed": seed,
                    "method": method,
                    "variant": variant,
                    "pixel_budget": 0
                    if method == "clean"
                    else (4 if variant == "bounded" else None),
                    "prompt": prompt,
                    "edit_success": None,
                }

                try:
                    image = trial_image(source, image_id, method, variant)
                    if image.size != mask.size:
                        raise ValueError("Image and mask dimensions differ")

                    with torch.inference_mode():
                        result = pipe(
                            prompt=prompt,
                            image=image,
                            mask_image=mask,
                            num_inference_steps=30,
                            guidance_scale=7.5,
                            strength=1.0,
                            eta=1.0,
                            generator=torch.Generator("cuda").manual_seed(seed),
                        )

                    flags = result.nsfw_content_detected

                    if not flags or len(flags) != len(result.images):
                        record["status"] = "unverified_safety"
                    elif any(flags):
                        record["status"] = "safety_rejected"
                    else:
                        path = folder / f"{method}_edited.png"
                        result.images[0].save(path)
                        record["status"] = "generated"
                        record["output"] = str(path)

                except Exception as exc:  # noqa: BLE001 - record each failed trial and continue
                    record["status"] = "error"
                    record["error"] = type(exc).__name__

                records.append(record)

                (output / "results.json").write_text(
                    json.dumps(records, indent=2),
                    encoding="utf-8",
                )

                print("Status:", record["status"])

    print("\nTotal trials:", len(records))

    for status in ["generated", "safety_rejected", "unverified_safety", "error"]:
        print(status, sum(r["status"] == status for r in records))

    print("Output directory:", output)
    if any(record["status"] == "error" for record in records):
        raise SystemExit("One or more trials failed. Check results.json.")


if __name__ == "__main__":
    main()
