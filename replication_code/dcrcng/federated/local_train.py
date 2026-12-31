from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import Tensor, nn

from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed


def train_local(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
    epochs: int,
    lr: float,
    optimizer_config: dict[str, object],
    label_smoothing: float,
    grad_clip_norm: float,
    global_seed: int,
    round_id: int,
    client_id: str,
    heartbeat: Callable[[int], None] | None = None,
) -> dict[str, float]:
    resolved = dict(optimizer_config)
    name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)
    optimizer = create_local_optimizer(name, model.parameters(), resolved)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    model.train()
    loss_sum = 0.0
    visits = 0
    for local_epoch in range(epochs):
        if heartbeat:
            heartbeat(local_epoch)
        sampler = getattr(loader, "sampler", None)
        generator = getattr(sampler, "generator", None)
        if generator is not None:
            generator.manual_seed(derived_seed(global_seed, round_id, client_id, local_epoch))
        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite local loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite gradient norm")
            optimizer.step()
            loss_sum += float(loss.detach()) * labels.numel()
            visits += labels.numel()
    del optimizer
    return {"loss": loss_sum / max(visits, 1), "sample_visits": float(visits)}
