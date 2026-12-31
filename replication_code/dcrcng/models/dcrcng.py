"""Fixed 4-stage sub-1M control backbone (`fedavg_base_stage3`, 953,170 parameters at C=10 after BN swap)."""
from __future__ import annotations

from collections import OrderedDict
from typing import Mapping

import torch
from torch import Tensor, nn

from .blocks import ConvGNReLU, LeanSHSA, LiteConv, SqueezeExcitation, group_norm


class FedAvgBaseNetTiny(nn.Module):
    """Standardized 4-stage control backbone ([24, 48, 96, 192], depths [2, 2, 6, 2])."""

    initialization_policy = "random_from_scratch"
    weight_source = "none"
    widths = (24, 48, 96, 192)
    depths = (2, 2, 6, 2)

    def __init__(
        self,
        num_classes: int,
        *,
        expansion: float = 2.5,
        drop_path_rate: float = 0.15,
        use_lean_shsa: bool = True,
        use_se: bool = True,
        gamma_lite_init: float = 0.01,
        max_gn_groups: int = 8,
        gamma_attention_init: float = 1e-5,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if not use_lean_shsa or not use_se:
            raise ValueError("Control backbone requires LeanSHSA and SE")
        rates = torch.linspace(0, float(drop_path_rate), sum(self.depths) + 1).tolist()
        idx = 0
        self.stem = nn.Sequential(
            ConvGNReLU(3, 24, 2, max_gn_groups=max_gn_groups),
            ConvGNReLU(24, 24, 2, max_gn_groups=max_gn_groups),
        )
        self.stage1 = nn.Sequential(*[
            LiteConv(24, expansion, rates[idx + o], max_gn_groups=max_gn_groups, gamma_init=gamma_lite_init)
            for o in range(2)
        ])
        idx += 2
        self.down1 = ConvGNReLU(24, 48, 2, max_gn_groups=max_gn_groups)
        self.stage2 = nn.Sequential(*[
            LiteConv(48, expansion, rates[idx + o], max_gn_groups=max_gn_groups, gamma_init=gamma_lite_init)
            for o in range(2)
        ])
        idx += 2
        self.down2 = ConvGNReLU(48, 96, 2, max_gn_groups=max_gn_groups)
        self.stage3 = nn.Sequential(*[
            LiteConv(96, expansion, rates[idx + o], max_gn_groups=max_gn_groups, gamma_init=gamma_lite_init)
            for o in range(6)
        ])
        idx += 6
        self.lean_shsa = LeanSHSA(96, rates[idx], max_gn_groups=max_gn_groups, gamma_init=gamma_attention_init)
        idx += 1
        self.down3 = ConvGNReLU(96, 192, 2, max_gn_groups=max_gn_groups)
        self.stage4 = nn.Sequential(*[
            LiteConv(192, expansion, rates[idx + o], max_gn_groups=max_gn_groups, gamma_init=gamma_lite_init)
            for o in range(2)
        ])
        self.se = SqueezeExcitation(192)
        self.final_norm = group_norm(192, max_gn_groups)
        self.classifier = nn.Linear(192, int(num_classes))
        self.num_classes = int(num_classes)
        self.gamma_lite_init = float(gamma_lite_init)
        self.gamma_attention_init = float(gamma_attention_init)
        self.apply(self._initialize)
        for module in self.modules():
            if isinstance(module, LiteConv):
                nn.init.constant_(module.gamma_lite, self.gamma_lite_init)
            elif isinstance(module, LeanSHSA):
                nn.init.constant_(module.gamma_attn, self.gamma_attention_init)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.GroupNorm, nn.InstanceNorm2d)):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_features(self, x: Tensor) -> Tensor:
        x = self.stage1(self.stem(x))
        x = self.stage2(self.down1(x))
        x = self.lean_shsa(self.stage3(self.down2(x)))
        x = self.se(self.stage4(self.down3(x)))
        return self.final_norm(x).mean((2, 3))

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.forward_features(x))

    def shared_state_dict(self) -> OrderedDict[str, Tensor]:
        return self.state_dict()

    def load_shared_state_dict(self, state: Mapping[str, Tensor]) -> None:
        self.load_state_dict(state, strict=True)


# Alias preserving `_initialize` staticmethod call in `fedarc.py`
DCRCNGNetTiny = FedAvgBaseNetTiny
