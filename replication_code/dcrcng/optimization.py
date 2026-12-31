from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from torch import Tensor
from torch.optim import Adam, AdamW, Optimizer


def create_local_optimizer(name: str, parameters: Iterable[Tensor], config: dict[str, Any]) -> Optimizer:
    if name not in {"adam", "adamw"}:
        raise ValueError("DCR V10 only defines Adam and AdamW client optimizers")
    kwargs = {
        "lr": float(config["lr"]),
        "betas": (float(config["beta1"]), float(config["beta2"])),
        "eps": float(config["eps"]),
        "amsgrad": bool(config["amsgrad"]),
        "weight_decay": float(config["weight_decay"]),
    }
    if kwargs["lr"] <= 0 or kwargs["weight_decay"] < 0:
        raise ValueError("optimizer lr/weight_decay is invalid")
    return Adam(parameters, **kwargs) if name == "adam" else AdamW(parameters, **kwargs)


def round_learning_rate(base_lr: float, round_id: int, global_rounds: int, scheduler: dict[str, Any]) -> float:
    if scheduler != {"name": "cosine", "min_lr_ratio": 0.001}:
        raise ValueError("V10 scheduler must be frozen cosine/min_lr_ratio=0.001")
    if base_lr <= 0 or global_rounds <= 0 or not 0 <= round_id < global_rounds:
        raise ValueError("invalid global-round schedule arguments")
    if global_rounds == 1:
        return float(base_lr)
    minimum = base_lr * 0.001
    value = minimum + 0.5 * (base_lr - minimum) * (1 + math.cos(math.pi * round_id / (global_rounds - 1)))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("scheduler produced invalid learning rate")
    return float(value)
