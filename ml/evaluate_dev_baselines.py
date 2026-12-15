import json
from datetime import datetime
from pathlib import Path

import torch
import yaml
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image, ImageDraw


def main(variant="baseline"):
    source = Path("runtime/dev_baselines")
    runs = {
        "baseline": ("dev_evaluation", None),
        "original": ("dev_evaluation_diffvax", "protection_smoke"),
        "corrected": ("dev_evaluation_diffvax_corrected", "protection_corrected"),
    }
    run_type, folder_name = runs[variant]
    diffvax_source = Path("../DiffVax/runtime") / folder_name if folder_name else None
    output = Path("runtime") / run_type / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)

    config = yaml.safe_load(
        Path("configs/models.yaml").read_text(encoding="utf-8-sig")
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
    ]
    if diffvax_source:
        methods.append("diffvax")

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
                "variant": variant,
                "seed": 42,
                "status": "pending",
                "edit_success": None,
            }

            try:
                image_source = diffvax_source if method == "diffvax" else source

                with Image.open(image_source / image_id / f"{method}.png") as saved:
                    image = saved.convert("RGB")

                if image.size != (512, 512):
                    raise ValueError("Expected 512 by 512 input")

                with torch.inference_mode():
                    result = pipe(
                        prompt=("A green ceramic sphere on a grey background"),
                        image=image,
                        mask_image=mask,
                        height=512,
                        width=512,
                        num_inference_steps=20,
                        guidance_scale=7.5,
                        generator=torch.Generator("cpu").manual_seed(42),
                    )

                flags = result.nsfw_content_detected

                if not flags or len(flags) != len(result.images):
                    record["status"] = "unverified_safety"

                elif any(flags):
                    record["status"] = "safety_rejected"

                else:
                    filename = f"{method}_edited.png"

                    result.images[0].save(folder / filename)

                    record["status"] = "generated"
                    record["output"] = str(folder / filename)

            except Exception as exc:  # noqa: BLE001 - record each failed trial and continue
                record["status"] = "error"
                record["error"] = type(exc).__name__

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
    if any(record["status"] == "error" for record in records):
        raise SystemExit("One or more trials failed. Check results.json.")


if __name__ == "__main__":
    main()
