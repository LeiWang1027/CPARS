"""Four-stage sub-1M hybrid CNN-Attention control backbone building blocks."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def group_count(channels: int, max_groups: int = 8) -> int:
    if channels <= 0 or max_groups <= 0:
        raise ValueError("channels and max_groups must be positive")
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    raise AssertionError("no valid GroupNorm group count")


def group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    return nn.GroupNorm(group_count(channels, max_groups), channels)


class DropPath(nn.Module):
    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        if not 0 <= probability < 1:
            raise ValueError("DropPath probability must be in [0,1)")
        self.probability = float(probability)

    def forward(self, value: Tensor) -> Tensor:
        if not self.training or self.probability == 0:
            return value
        keep = 1.0 - self.probability
        shape = (value.shape[0],) + (1,) * (value.ndim - 1)
        return value * value.new_empty(shape).bernoulli_(keep) / keep


class ConvGNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int, *, max_gn_groups: int = 8) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            group_norm(out_channels, max_gn_groups),
            nn.ReLU(inplace=True),
        )


class LiteConv(nn.Module):
    def __init__(
        self,
        channels: int,
        expansion: float = 2.5,
        drop_path: float = 0.0,
        *,
        max_gn_groups: int = 8,
        gamma_init: float = 0.01,
    ) -> None:
        super().__init__()
        hidden = int(round(channels * expansion))
        if hidden <= 0:
            raise ValueError("expanded channels must be positive")
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.norm1 = group_norm(channels, max_gn_groups)
        self.expand = nn.Conv2d(channels, hidden, 1, bias=False)
        self.project = nn.Conv2d(hidden, channels, 1, bias=False)
        self.norm2 = group_norm(channels, max_gn_groups)
        self.drop_path = DropPath(drop_path)
        self.gamma_lite = nn.Parameter(torch.full((channels, 1, 1), float(gamma_init)))

    def forward(self, value: Tensor) -> Tensor:
        residual = F.relu(self.norm1(self.dw(value)))
        residual = F.relu(self.expand(residual))
        residual = self.norm2(self.project(residual))
        return value + self.drop_path(self.gamma_lite * residual)


class LeanSHSA(nn.Module):
    def __init__(
        self,
        channels: int,
        drop_path: float = 0.0,
        *,
        max_gn_groups: int = 8,
        gamma_init: float = 1e-5,
    ) -> None:
        super().__init__()
        self.norm = group_norm(channels, max_gn_groups)
        self.q = nn.Conv2d(channels, channels, 1, bias=False)
        self.v = nn.Conv2d(channels, channels, 1, bias=False)
        self.drop_path = DropPath(drop_path)
        self.gamma_attn = nn.Parameter(torch.full((channels, 1, 1), float(gamma_init)))
        self.scale = channels ** -0.5

    def forward(self, x: Tensor) -> Tensor:
        normalized = self.norm(x)
        q = self.q(normalized).flatten(2).transpose(1, 2)
        k = normalized.flatten(2)
        v = self.v(normalized).flatten(2).transpose(1, 2)
        attention = torch.softmax(torch.matmul(q, k) * self.scale, dim=-1)
        output = torch.matmul(attention, v).transpose(1, 2).reshape_as(x)
        return x + self.drop_path(self.gamma_attn * output)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(8, channels // 4)
        self.fc1 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        scale = x.mean((2, 3), keepdim=True)
        scale = F.relu(self.fc1(scale))
        return x * F.hardsigmoid(self.fc2(scale))
