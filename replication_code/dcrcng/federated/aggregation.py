"""Pure sample-count-weighted FedAvg over fully shared model state."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor


def sample_weighted_fedavg(
    states: Sequence[Mapping[str, Tensor]], sample_counts: Sequence[int]
) -> OrderedDict[str, Tensor]:
    if not states or len(states) != len(sample_counts):
        raise ValueError("states and sample_counts must have equal positive length")
    if any(not isinstance(count, int) or isinstance(count, bool) or count <= 0 for count in sample_counts):
        raise ValueError("sample counts must be positive integers")
    keys = tuple(states[0])
    if any(tuple(state) != keys for state in states[1:]):
        raise ValueError("client shared-state keys or ordering differ")
    if any(key.startswith("private.") or ".private." in key for key in keys):
        raise ValueError("private state cannot enter FedAvg")
    total = sum(sample_counts)
    result: OrderedDict[str, Tensor] = OrderedDict()
    for key in keys:
        reference = states[0][key]
        for state in states[1:]:
            value = state[key]
            if value.shape != reference.shape or value.dtype != reference.dtype:
                raise ValueError(f"state mismatch for {key}")
        if reference.is_floating_point() or reference.is_complex():
            if any(not torch.isfinite(state[key]).all() for state in states):
                raise ValueError(f"NaN/Inf in client state {key}")
            accumulator = torch.zeros_like(reference, dtype=torch.float64, device="cpu")
            for state, count in zip(states, sample_counts, strict=True):
                accumulator.add_(state[key].detach().cpu().to(torch.float64), alpha=count / total)
            output = accumulator.to(dtype=reference.dtype, device=reference.device)
            if not torch.isfinite(output).all():
                raise ValueError(f"NaN/Inf in aggregate {key}")
            result[key] = output
        else:
            if any(not torch.equal(state[key].detach().cpu(), reference.detach().cpu()) for state in states[1:]):
                raise ValueError(f"non-floating state differs for {key}")
            result[key] = reference.detach().clone()
    return result


def state_delta_norm(before: Mapping[str, Tensor], after: Mapping[str, Tensor]) -> float:
    total = 0.0
    for key in before:
        if before[key].is_floating_point():
            delta = after[key].detach().float().cpu() - before[key].detach().float().cpu()
            total += float(delta.square().sum())
    return total ** 0.5


def mean_pairwise_delta_cosine(
    global_state: Mapping[str, Tensor], client_states: Sequence[Mapping[str, Tensor]]
) -> float:
    if len(client_states) < 2:
        return 1.0
    deltas = [
        torch.cat([
            (state[key].detach().float().cpu() - global_state[key].detach().float().cpu()).flatten()
            for key in global_state if global_state[key].is_floating_point()
        ])
        for state in client_states
    ]
    values: list[float] = []
    for left in range(len(deltas)):
        for right in range(left + 1, len(deltas)):
            denominator = deltas[left].norm() * deltas[right].norm()
            values.append(float(torch.dot(deltas[left], deltas[right]) / denominator) if denominator > 0 else 0.0)
    return sum(values) / len(values)
