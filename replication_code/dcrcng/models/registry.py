from __future__ import annotations

from typing import Any, Callable
from torch import nn

from .dcrcng import FedAvgBaseNetTiny

REGISTRY: dict[str, Callable[..., nn.Module]] = {"fedavg_base_stage3": FedAvgBaseNetTiny}


def list_models() -> tuple[str, ...]:
    return tuple(sorted(REGISTRY))


def create_model(name: str, **kwargs: Any) -> nn.Module:
    try:
        factory = REGISTRY[name]
    except KeyError as error:
        raise KeyError(f"unknown model: {name}") from error
    return factory(**kwargs)
