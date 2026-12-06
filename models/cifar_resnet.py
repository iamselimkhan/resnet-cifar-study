"""CIFAR ResNet of He et al. (2016), section 4.2, with a switch that removes the shortcuts ("plain" net).

Depth = 6n + 2: one 3x3 stem convolution, three stages of n basic blocks (two 3x3 convolutions each)
with 16, 32 and 64 filters (feature maps 32x32, 16x16, 8x8), global average pooling and a linear layer.
Shortcuts are option A: identity, and where the size changes the input is subsampled by 2 and the new
channels are zero-padded. Option A has no parameters, so plain-N and ResNet-N have exactly the same
parameters; the only difference is the "+ x" in each block.

Options used by the alternative-fixes experiments (R4), all defaulting to the paper's choice:
  norm       "bn" (paper) | "gn" (GroupNorm, 8 groups) | "ln" (LayerNorm over C,H,W = GroupNorm(1, C)) | "none"
  act        "relu" (paper) | "gelu" | "tanh"
  init       "he" (paper: Kaiming normal, fan-in) | "xavier" (Glorot normal) | "orthogonal" (gain sqrt 2)
  zero_init  set the scale of each block's last normalisation layer to 0, so every residual block
             starts as the identity (Goyal et al. 2017). Only meaningful with residual=True.
"""
import math

import torch.nn as nn
import torch.nn.functional as F

NORMS = ("bn", "gn", "ln", "none")
ACTS = ("relu", "gelu", "tanh")
INITS = ("he", "xavier", "orthogonal")


def make_norm(kind: str, channels: int) -> nn.Module:
    if kind == "bn":
        return nn.BatchNorm2d(channels)
    if kind == "gn":
        return nn.GroupNorm(8, channels)
    if kind == "ln":
        return nn.GroupNorm(1, channels)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {kind!r}")


def make_act(kind: str) -> nn.Module:
    return {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[kind]()


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, residual: bool, norm: str, act: str):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = make_norm(norm, cout)
        self.a1 = make_act(act)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = make_norm(norm, cout)
        self.a2 = make_act(act)
        self.residual = residual
        self.stride = stride
        self.extra = cout - cin  # channels to zero-pad on the shortcut

    def shortcut(self, x):
        if self.stride > 1:
            x = x[:, :, ::self.stride, ::self.stride]
        if self.extra:
            x = F.pad(x, (0, 0, 0, 0, self.extra // 2, self.extra - self.extra // 2))
        return x

    def forward(self, x):
        out = self.n2(self.c2(self.a1(self.n1(self.c1(x)))))
        if self.residual:
            out = out + self.shortcut(x)
        return self.a2(out)


class CifarResNet(nn.Module):
    def __init__(self, depth: int, residual: bool = True, norm: str = "bn", act: str = "relu",
                 init: str = "he", zero_init: bool = False, num_classes: int = 10):
        super().__init__()
        if (depth - 2) % 6 or depth < 8:
            raise ValueError(f"depth must be 6n + 2 with n >= 1, got {depth}")
        if norm not in NORMS or act not in ACTS or init not in INITS:
            raise ValueError(f"bad option: norm={norm}, act={act}, init={init}")
        if zero_init and (not residual or norm == "none"):
            raise ValueError("zero_init needs residual=True and a normalisation layer with a scale")
        n = (depth - 2) // 6
        self.depth, self.residual = depth, residual
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), make_norm(norm, 16), make_act(act))
        blocks, cin = [], 16
        for stage, width in enumerate((16, 32, 64)):
            for j in range(n):
                blocks.append(BasicBlock(cin, width, 2 if (stage > 0 and j == 0) else 1, residual, norm, act))
                cin = width
        self.blocks = nn.ModuleList(blocks)
        self.fc = nn.Linear(64, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if init == "he":
                    nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                elif init == "xavier":
                    nn.init.xavier_normal_(m.weight)
                else:
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
        if zero_init:
            for b in self.blocks:
                nn.init.zeros_(b.n2.weight)

    def forward(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))
