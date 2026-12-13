
import json
from pathlib import Path
from datetime import datetime

import torch
import yaml
from PIL import Image, ImageDraw
from diffusers import StableDiffusionInpaintPipeline


source = Path("runtime/dev_baselines")

diffvax_source = Path(
    "../DiffVax/runtime/protection_corrected"
)

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

output = Path("runtime/dev_evaluation_diffvax_corrected") / run_id
output.mkdir(parents=True, exist_ok=False)

config = yaml.safe_load(
    Path("configs/models.yaml").read_text(
        encoding="utf-8-sig"
    )
)["primary_editor"]

print("Loading primary editor...")

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    config["model_id"],
    revision=config["revision"],
    dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
    local_files_only=True,
)

pipe.enable_model_cpu_offload()

if pipe.safety_checker is None:
    raise RuntimeError("Safety checker is unavailable.")

mask = Image.new("L", (512, 512), 0)

ImageDraw.Draw(mask).rectangle(
    (85, 85, 365, 365),
    fill=255,
)

mask.save(output / "mask.png")

methods = [
    "clean",
    "random_noise",
    "conventional",
    "diffvax",
]

records = []

for i in range(1, 5):

    image_id = f"DEV{i:03d}"

    folder = output / image_id
    folder.mkdir(exist_ok=True)

    for method in methods:

        print(f"\nEvaluating: {image_id} / {method}")

        record = {
            "image_id": image_id,
            "method": method,
            "seed": 42,
            "status": "pending",
            "edit_success": None,
        }

        try:
            image_source = (
                diffvax_source
                if method == "diffvax"
                else source
            )

            with Image.open(
                image_source / image_id / f"{method}.png"
            ) as saved:
                image = saved.convert("RGB")

            assert image.size == (512, 512)

            with torch.inference_mode():
                result = pipe(
                    prompt=(
                        "A green ceramic sphere "
                        "on a grey background"
                    ),
                    image=image,
                    mask_image=mask,
                    height=512,
                    width=512,
                    num_inference_steps=20,
                    guidance_scale=7.5,
                    generator=torch.Generator(
                        "cpu"
                    ).manual_seed(42),
                )

            flags = result.nsfw_content_detected

            if flags is None:
                record["status"] = "unverified_safety"

            elif any(flags):
                record["status"] = "safety_rejected"

            else:
                filename = f"{method}_edited.png"

                result.images[0].save(
                    folder / filename
                )

                record["status"] = "generated"
                record["output"] = str(
                    folder / filename
                )

        except Exception as exc:
            record["status"] = "error"
            record["error"] = str(exc)

        records.append(record)

        (output / "results.json").write_text(
            json.dumps(records, indent=2),
            encoding="utf-8",
        )

        print("Status:", record["status"])


print("\n--- EVALUATION SUMMARY ---")
print("Total trials:", len(records))

for status in (
    "generated",
    "safety_rejected",
    "unverified_safety",
    "error",
):
    print(
        status,
        sum(r["status"] == status for r in records),
    )

print("Output directory:", output)
