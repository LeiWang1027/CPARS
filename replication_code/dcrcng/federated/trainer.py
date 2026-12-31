"""Validation tie-break helpers for CPARS round selection."""
from __future__ import annotations

from typing import Any


def is_better_validation(record: dict[str, Any], best: tuple[float, float, float, int] | None) -> bool:
    if best is None:
        return True
    macro = float(record["macro_domain_accuracy"])
    worst = float(record["worst_domain_accuracy"])
    negative_loss = -float(record["loss"])
    negative_round = -int(record["round"])
    if macro > best[0] + 1e-12:
        return True
    if abs(macro - best[0]) >= 1e-12:
        return False
    if worst != best[1]:
        return worst > best[1]
    if negative_loss != best[2]:
        return negative_loss > best[2]
    return negative_round > best[3]


def validation_tuple(record: dict[str, Any]) -> tuple[float, float, float, int]:
    return (
        float(record["macro_domain_accuracy"]),
        float(record["worst_domain_accuracy"]),
        -float(record["loss"]),
        -int(record["round"]),
    )
