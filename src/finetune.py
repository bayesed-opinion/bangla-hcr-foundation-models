"""End-to-end fine-tuning of the ViT backbones: full fine-tuning (ft) or LoRA.

Classifier = backbone features [CLS ; mean-patch] (as in the probes) -> LayerNorm -> Linear(50).
Input pipeline = the CNN's: 28x28 glyph -> GPU random affine (src/cnn.augment) at 28x28 ->
bicubic to 224 -> the backbone's own normalisation. fp16 autocast + GradScaler.

LoRA (own minimal implementation, so it does not depend on peft versions): rank-r update
on every attention projection (q, k, v, out; timm's fused qkv + proj) of the 12 encoder
blocks; base weights frozen; only LoRA factors and the head train.
"""
from __future__ import annotations

import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbones import Backbone, Spec
from src.cnn import augment

# attention projections inside encoder blocks, across timm / transformers 4.x / 5.x naming
LORA_PATTERN = re.compile(
    r"(blocks|layers?)\.\d+\.(attn\.(qkv|proj)"
    r"|attention\.(q_proj|k_proj|v_proj|o_proj|attention\.(query|key|value)|output\.dense)"
    r"|self_attn\.(q_proj|k_proj|v_proj|out_proj))$")
LORA_EXPECTED = {"timm": 24, "dinov2": 48, "clip": 48, "siglip": 48, "mae": 48}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale


def add_lora(net: nn.Module, family: str, r: int = 16, alpha: float = 16, dropout: float = 0.1) -> int:
    targets = [n for n, m in net.named_modules() if isinstance(m, nn.Linear) and LORA_PATTERN.search(n)]
    assert len(targets) == LORA_EXPECTED[family], f"LoRA targets {len(targets)} != {LORA_EXPECTED[family]}: {targets[:6]}"
    for n in targets:
        parent_name, _, child = n.rpartition(".")
        parent = net.get_submodule(parent_name)
        setattr(parent, child, LoRALinear(getattr(parent, child), r, alpha, dropout))
    return len(targets)


class FineTuner(nn.Module):
    def __init__(self, spec: Spec, method: str, n_classes: int = 50, grad_ckpt: bool = False):
        super().__init__()
        assert method in ("ft", "lora")
        self.backbone = Backbone(spec)
        self.method = method
        net = self.backbone.net
        if method == "ft":
            net.requires_grad_(True)
        else:
            net.requires_grad_(False)
            self.n_lora = add_lora(net, spec.family)
        if grad_ckpt:   # recompute activations in the backward pass: same maths, less memory, ~30% slower
            if spec.family == "timm":
                net.set_grad_checkpointing(True)
            else:
                net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.grad_ckpt = grad_ckpt
        with torch.no_grad():
            dim = sum(v.shape[1] for v in self.backbone(torch.zeros(2, 28, 28, dtype=torch.uint8), False).values())
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_classes))

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        """x01: (B,1,28,28) float in [0,1]."""
        f = self.backbone.features(self.backbone.prepare_float(x01))
        return self.head(torch.cat(list(f.values()), dim=1))   # ViTs: [cls; mean], ResNet: gap

    def param_groups(self, lr: float, head_lr: float, wd: float):
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        decay = [p for p in bb if p.ndim >= 2]
        no_decay = [p for p in bb if p.ndim < 2]
        return [{"params": decay, "lr": lr, "weight_decay": wd if self.method == "ft" else 0.0},
                {"params": no_decay, "lr": lr, "weight_decay": 0.0},
                {"params": self.head.parameters(), "lr": head_lr, "weight_decay": 1e-4}]

    def trainable_state(self) -> dict:
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().to("cpu", copy=True) for k, v in self.state_dict().items()
                if k in names or "running_" in k}


def to01(x_uint8: torch.Tensor) -> torch.Tensor:
    return x_uint8.float().div(255.0).unsqueeze(1)


@torch.no_grad()
def predict(model: FineTuner, X: torch.Tensor, bs: int = 256) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(to01(X[i:i + bs])).argmax(1))
    model.train()
    return torch.cat(out)


def train(model: FineTuner, Xtr, ytr, Xva, yva, *, steps: int, lr: float, head_lr: float = 1e-3,
          wd: float = 0.05, batch: int = 64, n_evals: int = 5, seed: int = 0, log=print):
    """Warmup 10% + cosine; best-val checkpoint among n_evals evaluations.
    Returns (val_acc, img/s, diverged). A non-finite loss (checked every 25 steps) ends the run
    and marks it diverged instead of raising, so the remaining runs of a job still happen."""
    dev = Xtr.device
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    opt = torch.optim.AdamW(model.param_groups(lr, head_lr, wd))
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda")
    eval_at = {round(steps * (i + 1) / n_evals) for i in range(n_evals)}
    best, best_state = -1.0, None
    model.train()
    n, step = len(Xtr), 0
    t0 = None
    diverged = False
    while step < steps and not diverged:
        perm = torch.randperm(n, device=dev, generator=gen)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if len(idx) < min(batch, n) // 2:
                continue
            x = augment(to01(Xtr[idx]), gen).clamp(0, 1)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(x), ytr[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 25 == 0 and not math.isfinite(loss.item()):
                diverged = True
                log(f"    step {step}/{steps}: non-finite loss, run marked diverged")
                break
            if step == 20:
                torch.cuda.synchronize()
                t0 = __import__("time").time()
            if step in eval_at:
                acc = (predict(model, Xva) == yva).float().mean().item()
                log(f"    step {step}/{steps} loss {loss.item():.3f} val {acc:.4f}")
                if acc > best:
                    best, best_state = acc, model.trainable_state()
            if step >= steps:
                break
    torch.cuda.synchronize()
    ips = (step - 20) * batch / (__import__("time").time() - t0) if t0 and step > 20 else float("nan")
    if best_state is None:          # diverged before the first evaluation
        return 0.0, ips, True
    model.load_state_dict(best_state, strict=False)
    return best, ips, diverged
