
import json
from datetime import datetime
from pathlib import Path

import torch
import yaml
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline, DDIMScheduler

source = Path("../DiffVax/runtime/validation_protection")
output = Path("runtime/validation_full") / datetime.now().strftime("%Y%m%d_%H%M%S")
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
    dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
    local_files_only=True,
)

pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe.enable_model_cpu_offload()

assert pipe.safety_checker is not None

records = []

for i, prompt in prompts.items():
    image_id = f"image_{i}"
    mask = Image.open(source / image_id / "mask.png").convert("L")

    for seed in [5, 42]:
        folder = output / image_id / str(seed)
        folder.mkdir(parents=True, exist_ok=True)

        for method in ["clean", "diffvax"]:
            print(f"\nTrial {len(records)+1}/48: {image_id} / {seed} / {method}")

            record = {
                "image_id": image_id,
                "seed": seed,
                "method": method,
                "prompt": prompt,
                "edit_success": None,
            }

            try:
                image_path = (
                    Path("runtime/validation_bounded") / image_id / "bounded.png"
                    if method == "diffvax"
                    else source / image_id / "clean.png"
                )

                image = Image.open(image_path).convert("RGB")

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

                if flags is None:
                    record["status"] = "unverified_safety"
                elif any(flags):
                    record["status"] = "safety_rejected"
                else:
                    path = folder / f"{method}_edited.png"
                    result.images[0].save(path)
                    record["status"] = "generated"
                    record["output"] = str(path)

            except Exception as exc:
                record["status"] = "error"
                record["error"] = str(exc)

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
