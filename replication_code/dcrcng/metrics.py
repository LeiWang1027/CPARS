from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn


@torch.no_grad()
def evaluate_domains(model: nn.Module, loaders: dict[str, Iterable[tuple[Tensor, Tensor]]], device: torch.device) -> dict[str, object]:
    if not loaders:
        raise ValueError("validation loaders cannot be empty")
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    per_domain: dict[str, float] = {}
    domain_counts: dict[str, int] = {}
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for domain, loader in sorted(loaders.items()):
        correct = 0
        count = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite validation logits")
            total_loss += float(criterion(logits, labels))
            correct += int((logits.argmax(1) == labels).sum())
            count += labels.numel()
        if count == 0:
            raise ValueError(f"empty validation domain: {domain}")
        per_domain[domain] = correct / count
        domain_counts[domain] = count
        total_correct += correct
        total_count += count
    values = list(per_domain.values())
    return {
        "loss": total_loss / total_count, "per_domain_accuracy": per_domain,
        "macro_domain_accuracy": sum(values) / len(values), "worst_domain_accuracy": min(values),
        "pooled_accuracy": total_correct / total_count, "sample_count": total_count,
        "domain_sample_count": domain_counts,
    }
