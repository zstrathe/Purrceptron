# Copyright 2026 Zack Strathe
# SPDX-License-Identifier: LicenseRef-Purrceptron-Source-Available-1.0
# Noncommercial use only; see LICENSE.md. Not licensed for AI/ML training or
# text and data mining (rights reserved under Art. 4(3) Directive (EU) 2019/790).

"""Describe cat crops as numbers, so the Label tab can group them by cat.

Each 224x224 crop goes through DINOv2 ViT-S/14 with its ImageNet linear head
(Meta's `dinov2_vits14_lc`, Apache-2.0 weights) and comes out as 1000 numbers.
Crops of the same cat come out close together. Measured on this project's
captures (92% infrared): grouping 5,381 crops into 3 groups put 98.5% of them
with their own cat, and 10 groups 99.5%. The model was never trained on these
cats, so it doesn't echo the classifier's own labels.

The network is defined here (a standard ViT, about 60 lines) so the job needs
only torch and OpenCV: no extra packages, and no code fetched at run time.
Weights download once from Meta's server into torch's cache (TORCH_HOME).

Runs on the training backend (GPU when there is one), like auto_detect.py:

    python train/embed_crops.py --crops-dir DIR --output embeddings.npz

Output: embeddings.npz with
    names    image paths relative to DIR ("Cat2/x.jpg")
    vectors  float16 array [n, 1000]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = "dinov2_vits14_lc"
DIM = 1000
_BACKBONE_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
_HEAD_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_linear_head.pth"
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class _LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, dim * 4)
        self.ls2 = _LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class _PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoV2SmallLC(nn.Module):
    """DINOv2 ViT-S/14 backbone + its ImageNet linear head. forward() returns
    the head's 1000 logits, computed from [class token, mean patch token]."""

    def __init__(self, dim: int = 384, depth: int = 12, heads: int = 6, patch: int = 14):
        super().__init__()
        self.patch = patch
        self.patch_embed = _PatchEmbed(dim, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))     # unused; in the weights file
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(2 * dim, DIM)

    def _pos_embed(self, h: int, w: int) -> torch.Tensor:
        # The weights were trained at 518 px (37x37 patches); resize the patch
        # positions to this input the way DINOv2 does (bicubic, +0.1 offset).
        pos = self.pos_embed.float()
        n = pos.shape[1] - 1
        m = int(math.sqrt(n))
        h0, w0 = h // self.patch, w // self.patch
        if (h0, w0) == (m, m):
            return pos
        grid = F.interpolate(pos[:, 1:].reshape(1, m, m, -1).permute(0, 3, 1, 2),
                             scale_factor=((h0 + 0.1) / m, (w0 + 0.1) / m), mode="bicubic")
        grid = grid.permute(0, 2, 3, 1).reshape(1, h0 * w0, -1)
        return torch.cat([pos[:, :1], grid], dim=1)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        x = x + self._pos_embed(h, w).to(x.dtype)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.head(torch.cat([x[:, 0], x[:, 1:].mean(dim=1)], dim=1))


def load_model(device: str) -> DinoV2SmallLC:
    model = DinoV2SmallLC()
    backbone = torch.hub.load_state_dict_from_url(_BACKBONE_URL, map_location="cpu")
    head = torch.hub.load_state_dict_from_url(_HEAD_URL, map_location="cpu")
    state = {**backbone, "head.weight": head["weight"], "head.bias": head["bias"]}
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def to_tensor(rgb_crops: np.ndarray, device: str) -> torch.Tensor:
    """[n, 224, 224, 3] uint8 RGB -> normalized [n, 3, 224, 224] float."""
    x = torch.from_numpy(np.ascontiguousarray(rgb_crops)).to(device)
    x = x.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def _read(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path))
    if img is None:
        return None
    if img.shape[:2] != (224, 224):
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed cat crops with DINOv2")
    parser.add_argument("--crops-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    paths = sorted(p for p in args.crops_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg"))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Embedding {len(paths)} crops with {MODEL_ID} on {device}", flush=True)
    t0 = time.time()
    model = load_model(device)
    names: list[str] = []
    vectors: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(paths), args.batch_size):
            batch, batch_names = [], []
            for p in paths[start:start + args.batch_size]:
                rgb = _read(p)
                if rgb is None:
                    print(f"  {p.name}: could not read, skipped", flush=True)
                    continue
                batch.append(rgb)
                batch_names.append(p.relative_to(args.crops_dir).as_posix())
            if batch:
                out = model(to_tensor(np.stack(batch), device)).float().cpu().numpy()
                vectors.append(out.astype(np.float16))
                names += batch_names
            done = min(start + args.batch_size, len(paths))
            if done % 1024 < args.batch_size or done == len(paths):
                print(f"  {done}/{len(paths)} done", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, names=np.array(names, dtype=str),
             vectors=np.concatenate(vectors) if vectors else np.zeros((0, DIM), np.float16))
    print(f"Embedded {len(names)} crops ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
