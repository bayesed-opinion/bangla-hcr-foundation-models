"""Frozen backbones used as feature extractors.

Every backbone receives the same input: a canonical 28x28 uint8 glyph (white ink on
black), optionally inverted to dark ink on white, bicubic-upsampled to 224x224,
replicated to 3 channels and normalised with that backbone's own mean/std.

Each backbone returns a dict of pooled features per image:
  ViTs:   "cls"  - the summary token (CLS; for CLIP the post-layernorm CLS, for
                   SigLIP the attention-pooling (MAP) head output, which has no CLS)
          "mean" - mean of the final-layer patch tokens
  ResNet: "gap"  - global-average-pooled final feature map
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
# keep model weights off C: (little free space); D: project-local cache, gitignored
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
# transformers 5 defaults to swapping in "hub kernels" (layer code downloaded from the Hub)
# when a model enters training mode. We never run downloaded code: keep it off.
os.environ["USE_HUB_KERNELS"] = "NO"

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP_STATS = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


@dataclass(frozen=True)
class Spec:
    key: str          # short name used in file paths and tables
    family: str       # loader branch
    hub_id: str       # Hugging Face / timm id
    stats: tuple      # (mean, std)
    pretraining: str  # for tables
    params_m: float   # backbone parameters (millions), for tables


SPECS = {s.key: s for s in [
    Spec("resnet50_in1k", "timm", "resnet50.tv_in1k", IMAGENET, "supervised ImageNet-1k", 25.6),
    Spec("vitb16_in21k", "timm", "vit_base_patch16_224.augreg2_in21k_ft_in1k", HALF,
         "supervised ImageNet-21k+1k", 86.6),
    Spec("dinov2_s14", "dinov2", "facebook/dinov2-small", IMAGENET, "self-distillation (LVD-142M)", 22.1),
    Spec("dinov2_b14", "dinov2", "facebook/dinov2-base", IMAGENET, "self-distillation (LVD-142M)", 86.6),
    Spec("clip_b16", "clip", "openai/clip-vit-base-patch16", CLIP_STATS, "image-text contrastive (WIT-400M)", 86.2),
    Spec("siglip_b16", "siglip", "google/siglip-base-patch16-224", HALF, "image-text sigmoid (WebLI)", 92.9),
    Spec("mae_b16", "mae", "facebook/vit-mae-base", IMAGENET, "masked autoencoding (ImageNet-1k)", 86.4),
]}


class Backbone(torch.nn.Module):
    def __init__(self, spec: Spec, size: int = 224):
        super().__init__()
        self.spec, self.size = spec, size
        mean, std = spec.stats
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        f = spec.family
        if f == "timm":
            import timm
            self.net = timm.create_model(spec.hub_id, pretrained=True, num_classes=0)
            cfg = self.net.pretrained_cfg
            assert tuple(cfg["mean"]) == mean and tuple(cfg["std"]) == std, (cfg["mean"], cfg["std"])
        elif f == "dinov2":
            from transformers import AutoModel
            self.net = AutoModel.from_pretrained(spec.hub_id, use_kernels=False)
        elif f == "clip":
            from transformers import CLIPVisionModel
            self.net = CLIPVisionModel.from_pretrained(spec.hub_id, use_kernels=False)
        elif f == "siglip":
            from transformers import SiglipVisionModel
            self.net = SiglipVisionModel.from_pretrained(spec.hub_id, use_kernels=False)
        elif f == "mae":
            from transformers import ViTMAEModel
            # mask_ratio 0: the encoder sees every patch (no masking at feature time)
            self.net = ViTMAEModel.from_pretrained(spec.hub_id, mask_ratio=0.0, use_kernels=False)
        else:
            raise ValueError(f)
        assert not getattr(self.net, "use_kernels", False), "hub kernels must stay disabled"
        self.net.eval().requires_grad_(False)

    def prepare(self, x_uint8: torch.Tensor, invert: bool) -> torch.Tensor:
        """(B,28,28) uint8 white-on-black -> (B,3,S,S) normalised float."""
        return self.prepare_float(x_uint8.float().div_(255.0).unsqueeze(1), invert)

    def prepare_float(self, x: torch.Tensor, invert: bool = False) -> torch.Tensor:
        """(B,1,28,28) float in [0,1] (e.g. after augmentation) -> (B,3,S,S) normalised."""
        if invert:
            x = 1.0 - x
        x = F.interpolate(x, size=(self.size, self.size), mode="bicubic", align_corners=False).clamp(0, 1)
        return (x.expand(-1, 3, -1, -1) - self.mean) / self.std

    @torch.no_grad()
    def forward(self, x_uint8: torch.Tensor, invert: bool) -> dict[str, torch.Tensor]:
        return self.features(self.prepare(x_uint8, invert))

    def features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Pooled features of prepared input; differentiable (used for fine-tuning)."""
        f = self.spec.family
        if f == "timm":
            h = self.net.forward_features(x)
            if h.ndim == 4:                       # ResNet: (B,C,H,W)
                return {"gap": h.mean(dim=(2, 3))}
            p = self.net.num_prefix_tokens        # ViT: (B,1+L,D), final norm applied
            return {"cls": h[:, 0], "mean": h[:, p:].mean(1)}
        if f == "mae":
            n = x.shape[0]
            L = (self.size // 16) ** 2
            noise = torch.arange(L, device=x.device, dtype=torch.float32).expand(n, L)  # fixed order
            out = self.net(pixel_values=x, noise=noise)
            h = out.last_hidden_state
            return {"cls": h[:, 0], "mean": h[:, 1:].mean(1)}
        out = self.net(pixel_values=x)
        h = out.last_hidden_state
        if f == "dinov2":                         # layernormed (B,1+L,D)
            return {"cls": h[:, 0], "mean": h[:, 1:].mean(1)}
        if f == "clip":                           # pooler = post_layernorm(CLS)
            return {"cls": out.pooler_output, "mean": h[:, 1:].mean(1)}
        if f == "siglip":                         # no CLS; pooler = MAP head
            return {"cls": out.pooler_output, "mean": h.mean(1)}
        raise ValueError(f)
