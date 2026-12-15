
import hashlib
import importlib.util
from pathlib import Path

import torch

EXPECTED_SHA256 = (
    "B52500BF07A23AAF3D499ADFAEBE3E894"
    "C5D4FE2B4607FD6AA7FA64665BC43C0"
)


class DiffVaxEngine:

    def __init__(self, repo_path=None, device="cuda"):

        self.repo_path = (
            Path(repo_path)
            if repo_path is not None
            else Path(__file__).resolve().parents[2] / "DiffVax"
        )

        self.device = device
        self.model_path = self.repo_path / "src/diffvax/model.py"
        self.checkpoint = (
            self.repo_path / "checkpoints/diffvax_trained.pth"
        )

        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)

        if not self.checkpoint.exists():
            raise FileNotFoundError(self.checkpoint)

        actual_hash = hashlib.sha256(
            self.checkpoint.read_bytes()
        ).hexdigest().upper()

        if actual_hash != EXPECTED_SHA256:
            raise RuntimeError("Checkpoint integrity check failed")

        spec = importlib.util.spec_from_file_location(
            "diffvax_architecture", self.model_path
        )

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.model = module.NestedUNet(num_classes=3)

        weights = torch.load(
            self.checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        self.model.load_state_dict(weights, strict=True)

        self.model = (
            self.model.eval()
            .requires_grad_(False)
            .to(self.device)
        )

        self.revision = actual_hash

        print("DiffVax engine initialized")
        print("Device:", self.device)
        print("Checkpoint verified:", True)
        print("Parameters:", sum(
            p.numel() for p in self.model.parameters()
        ))

    @torch.inference_mode()
    def protect(self, image, mask):
        import numpy as np
        from PIL import Image
        from torchvision.transforms import ToPILImage

        image = image.convert("RGB")
        mask = mask.convert("L")

        if image.size != (512, 512):
            raise ValueError("Expected a 512x512 image")

        if mask.size != image.size:
            raise ValueError("Mask dimensions must match image")

        clean = np.array(image)
        region = np.array(mask) >= 128

        m = torch.from_numpy(
            region.astype(np.float32)
        )[None, None].to(self.device)

        x = (
            torch.from_numpy(clean)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(self.device) / 127.5 - 1
        )

        masked = (x * (1 - m)).half()
        residual = self.model(masked.float())
        if residual.shape != x.shape or not torch.isfinite(residual).all().item():
            raise RuntimeError("Invalid model output")

        protected = masked + residual.half() * (1 - m).half()

        if not torch.isfinite(protected).all().item():
            raise RuntimeError("Invalid model output")
        protected = protected.clamp(-1, 1)

        result = np.array(
            ToPILImage()(
                (protected[0].cpu() / 2 + 0.5).clamp(0, 1)
            ).convert("RGB")
        )

        result[region] = clean[region]

        return Image.fromarray(result)



if __name__ == "__main__":
    from PIL import Image, ImageDraw

    engine = DiffVaxEngine()

    image = Image.open(
        "runtime/dev_baselines/DEV001/clean.png"
    )

    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).rectangle((85, 85, 365, 365), fill=255)

    protected = engine.protect(image, mask)

    output = Path("runtime/diffvax_engine_smoke")
    output.mkdir(parents=True, exist_ok=True)

    protected.save(output / "protected.png")

    print("Output size:", protected.size)
    print("PROTECTION ENGINE SMOKE TEST PASSED")
