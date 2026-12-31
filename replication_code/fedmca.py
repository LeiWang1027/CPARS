"""FedMCA: Federated Mean-Preserving Contrast Adaptation with Support-Decoupled Calibration & Trajectory Averaging.

Co-designed by Antigravity x Codex 6.3-Astra (Round-6 Root-Cause Pivot):
  - Strictly 1x single-backward-pass training speed (eliminates 2-pass BA-SAM & post-hoc residual head R_k).
  - Strictly 0 added trainable parameters (exact 0.953M inherited Fed-LiteViT backbone, < 1.0M up to 65 classes).
  - Strictly 0 extra communication bytes over Private-BN; 100% unmodified sample-weighted FedAvg on server.

Three orthogonal, mathematically coupled mechanisms:
  1. Module F (`MPCR` — Mean-Preserving Contrast Reparameterization):
     - Internal Stage-1 / Stage-2 feature-distribution regularizer (at most 1 stage active per batch:
       25% Stage-1, 25% Stage-2, 50% clean; disabled at inference; isolated RNG stream).
     - Pairs each sample with a derangement cycle partner `pi(i) != i` in the local mini-batch, transfers
       per-channel log-contrast within `[1/1.25, 1.25]` (`[0.80, 1.25]`) via shared per-sample interpolation
       `u_i ~ U(0, 1)` with detached FP32 statistics, while STRICTLY preserving every channel's spatial mean
       `mu_{i,c}` (protecting clinical lesion hue & H&E baseline intensity).

  2. Module P (`SDPC` — Label-Smoothing-Consistent Support-Decoupled Prior Calibration):
     - Computed strictly from local client `TRAIN` class counts (`0 Bytes` comm; `0` VAL/TEST leakage).
     - Training bias: `b_train = center(log((1 - eps_ls) * pi_hat + eps_ls / C))` matched to the exact
       stationary point of `CrossEntropyLoss(label_smoothing=0.20)` so shared `W_g` learns prior-free likelihoods.
     - Single unified inference bias: decouples clinical zero-support absent classes `Z_k = {c : n_{k,c} == 0}`
       (retaining Dirichlet-Jeffreys posterior absent mass `q_jeff = (n + 0.5) / (N + 0.5*C)`) from present
       classes `S_k = {c : n_{k,c} > 0}` tempered by the zero-tuning `(1 - eps_ls, eps_ls)` KL-barycenter
       exponent `gamma = 1 - eps_ls = 0.80`. Identically zero (`0.0`) under balanced class counts.

  3. Module A (`TGWA` — Client-Local Tail Global Weight Averaging + Single-Pass Welford Private-BN Recalibration):
     - Accumulates the final `L = 30` received global shared states (`rounds 71..100`) locally in FP32
       without altering the training trajectory or adding a single byte of communication.
     - Evaluates terminal `TGWA` weights after a single deterministic pass over client `TRAIN` using exact
       Welford channel-moment aggregation (`ChannelMoments`) to recalibrate `Private-BN` running statistics.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import Tensor, nn

from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed

from fedarc import (
    build_fedarc_model,
    eval_bn_for_singleton_batch,
    extract_client_class_counts,
    fedarc_private_state_keys,
)


# Four 1x-speed training trajectories -> each automatically produces BOTH `A=OFF` and `A=ON (TGWA)` variants (8 total!)
FEDMCA_TRAJECTORIES: tuple[str, ...] = (
    "traj_fp_mpcr_sdpc",     # Yields R6-06 (MPCR + SDPC) & R6-07 (FedMCA Full: MPCR + SDPC + TGWA)
    "traj_f_mpcr_only",      # Yields R6-02 (MPCR Only)   & R6-03 (MPCR + TGWA)
    "traj_0_private_bn",     # Yields R6-00 (Private-BN)  & R6-01 (Private-BN + TGWA)
    "traj_p_sdpc_only",      # Yields R6-04 (SDPC Only)   & R6-05 (SDPC + TGWA)
)

FEDMCA_TRAJECTORY_NAMES: dict[str, tuple[str, str]] = {
    "traj_0_private_bn": ("R6-00: Private-BN (1x Baseline)", "R6-01: Private-BN + TGWA"),
    "traj_f_mpcr_only": ("R6-02: Private-BN + MPCR Only", "R6-03: Private-BN + MPCR + TGWA"),
    "traj_p_sdpc_only": ("R6-04: Private-BN + SDPC Only", "R6-05: Private-BN + SDPC + TGWA"),
    "traj_fp_mpcr_sdpc": ("R6-06: FedMCA-Core (MPCR + SDPC)", "R6-07: FedMCA-Full (MPCR + SDPC + TGWA)"),
}

FEDMCA_FROZEN_CONFIG: dict[str, float | int] = {
    "mpcr_total_prob": 0.50,
    "mpcr_stage1_prob": 0.25,
    "mpcr_max_ratio": 1.25,
    "mpcr_eps": 1e-6,
    "sdpc_jeffreys_pseudo": 0.5,
    "tgwa_tail_rounds": 30,
}


def trajectory_flags(trajectory: str) -> dict[str, bool]:
    if trajectory not in FEDMCA_TRAJECTORIES:
        raise ValueError(f"Unknown FedMCA trajectory: {trajectory}")
    return {
        "use_mpcr": trajectory in {"traj_f_mpcr_only", "traj_fp_mpcr_sdpc"},
        "use_sdpc": trajectory in {"traj_p_sdpc_only", "traj_fp_mpcr_sdpc"},
    }


def build_fedmca_model(num_classes: int) -> nn.Module:
    """Build exact 0.953M inherited Fed-LiteViT + Private-BN model (0 added trainable parameters)."""
    return build_fedarc_model(num_classes, "r0_private_bn")


def fedmca_private_state_keys(model: nn.Module) -> set[str]:
    return fedarc_private_state_keys(model)


def apply_mpcr_tensor(
    x: Tensor,
    *,
    rng: torch.Generator | None = None,
    max_ratio: float = float(FEDMCA_FROZEN_CONFIG["mpcr_max_ratio"]),
    eps: float = float(FEDMCA_FROZEN_CONFIG["mpcr_eps"]),
) -> tuple[Tensor, dict[str, float]]:
    """Apply Mean-Preserving Contrast Reparameterization (`MPCR`) to a 4D `BCHW` feature map."""
    if x.ndim != 4 or x.size(0) < 2 or (x.size(2) * x.size(3)) < 2:
        return x, {
            "mean_abs_log_scale": 0.0,
            "scale_clip_fraction": 0.0,
            "mean_preservation_error": 0.0,
            "d_feature_rel": 0.0,
        }

    bsz = int(x.size(0))
    orig_dtype = x.dtype
    xf = x.float()
    log_bound = math.log(float(max_ratio))

    with torch.no_grad():
        var, mu = torch.var_mean(xf, dim=(2, 3), correction=0, keepdim=True)
        log_sigma = 0.5 * torch.log(var.clamp_min(0.0) + float(eps))

        # Single random cycle permutation -> strict derangement (partner[i] != i for all i when B >= 2)
        if rng is not None:
            order = torch.randperm(bsz, generator=rng, device=rng.device).to(x.device)
            u_cpu = torch.rand((bsz, 1, 1, 1), generator=rng, device=rng.device, dtype=torch.float32)
            u = u_cpu.to(device=x.device)
        else:
            order = torch.randperm(bsz, device=x.device)
            u = torch.rand((bsz, 1, 1, 1), device=x.device, dtype=torch.float32)

        partner = torch.empty_like(order)
        partner[order] = order.roll(1)

        raw_delta = log_sigma[partner] - log_sigma
        clipped_mask = raw_delta.abs() > log_bound
        delta = raw_delta.clamp(-log_bound, log_bound)

        eff_log_scale = u * delta
        valid = (var > float(eps)) & (var[partner] > float(eps))
        eff_log_scale = torch.where(valid, eff_log_scale, torch.zeros_like(eff_log_scale))
        scale = torch.exp(eff_log_scale)

    out_f = mu + scale * (xf - mu)

    with torch.no_grad():
        mean_err = float((out_f.mean(dim=(2, 3), keepdim=True) - mu).abs().amax().item())
        d_rel = float((out_f - xf).norm().item() / (xf.norm().item() + 1e-12))
        tele = {
            "mean_abs_log_scale": float(eff_log_scale.abs().mean().item()),
            "scale_clip_fraction": float((clipped_mask & valid).float().mean().item()),
            "mean_preservation_error": mean_err,
            "d_feature_rel": d_rel,
        }

    return out_f.to(dtype=orig_dtype), tele


class _MPCRHookController:
    """Zero-parameter forward-hook controller applying MPCR to at most one stage (`stage1` or `stage2`) per batch."""

    def __init__(
        self,
        model: nn.Module,
        *,
        max_ratio: float = float(FEDMCA_FROZEN_CONFIG["mpcr_max_ratio"]),
        eps: float = float(FEDMCA_FROZEN_CONFIG["mpcr_eps"]),
    ) -> None:
        self.active_stage: int = 0  # 0 = off, 1 = stage1, 2 = stage2
        self.rng: torch.Generator | None = None
        self.max_ratio = float(max_ratio)
        self.eps = float(eps)
        self.last_tele: dict[str, float] | None = None
        self._handles = [
            model.stage1.register_forward_hook(self._hook_s1),
            model.stage2.register_forward_hook(self._hook_s2),
        ]

    def _hook_s1(self, mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> Tensor:
        if not mod.training or self.active_stage != 1:
            return out
        pert, tele = apply_mpcr_tensor(out, rng=self.rng, max_ratio=self.max_ratio, eps=self.eps)
        self.last_tele = tele
        return pert

    def _hook_s2(self, mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> Tensor:
        if not mod.training or self.active_stage != 2:
            return out
        pert, tele = apply_mpcr_tensor(out, rng=self.rng, max_ratio=self.max_ratio, eps=self.eps)
        self.last_tele = tele
        return pert

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.no_grad()
def build_sdpc_biases(
    class_counts: Tensor,
    *,
    label_smoothing: float = 0.20,
    jeffreys_pseudo: float = float(FEDMCA_FROZEN_CONFIG["sdpc_jeffreys_pseudo"]),
    supported_exponent: float | None = None,
) -> dict[str, Tensor]:
    """Build training & inference prior biases for Support-Decoupled Prior Calibration (`SDPC`).

    - `train`: zero-mean `log((1 - eps)*pi_hat + eps/C)`, exact stationary prior of smoothed CE.
    - `infer`: zero-mean `log(r_k)`, preserving Dirichlet-Jeffreys absent posterior mass `q_jeff[Z_k]`
      on zero-count classes while tempering supported classes `S_k` by exponent `gamma = 1 - eps` (`0.80`).
    - Also returns diagnostic priors (`prior_05`, `prior_10`, `jeffreys_05`, `hard_mask_08`) for zero-cost VAL audit.
    """
    counts = torch.as_tensor(class_counts, dtype=torch.float64)
    if counts.ndim != 1 or bool((counts < 0).any()) or float(counts.sum().item()) <= 0.0:
        raise ValueError(f"Invalid class count vector: {class_counts}")

    c_num = int(counts.numel())
    total = float(counts.sum().item())
    eps = float(label_smoothing)
    gamma = float(1.0 - eps) if supported_exponent is None else float(supported_exponent)

    if bool(torch.all(counts == counts[0])):
        z = torch.zeros(c_num, dtype=torch.float32)
        return {
            "train": z.clone(),
            "infer": z.clone(),
            "prior_05": z.clone(),
            "prior_10": z.clone(),
            "jeffreys_05": z.clone(),
            "hard_mask": z.clone(),
            "support": torch.ones(c_num, dtype=torch.bool),
        }

    pi_hat = counts / total
    pi_tilde = (1.0 - eps) * pi_hat + (eps / float(c_num))
    log_tilde = torch.log(pi_tilde.clamp_min(1e-12))
    b_train = log_tilde - log_tilde.mean()

    support = counts > 0
    q_jeff = (counts + float(jeffreys_pseudo)) / (total + float(jeffreys_pseudo) * float(c_num))

    # Primary SDPC inference prior: preserve Dirichlet-Jeffreys absent mass on Z_k, temper supported S_k by gamma=1-eps
    r_sdpc = q_jeff.clone()
    q_sup_mass = q_jeff[support].sum()
    tempered_sup = pi_tilde[support].pow(gamma)
    r_sdpc[support] = q_sup_mass * (tempered_sup / tempered_sup.sum())
    log_r = torch.log(r_sdpc.clamp_min(1e-12))
    b_infer = log_r - log_r.mean()

    # Pure Codex Jeffreys-0.5 diagnostic
    r_j05 = q_jeff.clone()
    root_j = torch.sqrt(q_jeff[support])
    r_j05[support] = q_sup_mass * (root_j / root_j.sum())
    log_rj05 = torch.log(r_j05.clamp_min(1e-12))
    b_j05 = log_rj05 - log_rj05.mean()

    # Diagnostic hard-mask upper bound
    b_hard = b_infer.clone()
    if bool((~support).any()):
        b_hard[~support] = -1e4

    return {
        "train": b_train.to(torch.float32),
        "infer": b_infer.to(torch.float32),
        "prior_05": (0.5 * b_train).to(torch.float32),
        "prior_10": b_train.to(torch.float32),
        "jeffreys_05": b_j05.to(torch.float32),
        "hard_mask": b_hard.to(torch.float32),
        "support": support,
    }


class TailGlobalAverage:
    """Zero-communication online FP32 tail average of global shared parameters (`rounds [T-L, T-1]`, 0-indexed)."""

    def __init__(self, shared_keys: Iterable[str], *, start_round: int = 70, end_round: int = 99) -> None:
        self.shared_keys = tuple(shared_keys)
        self.start_round = int(start_round)
        self.end_round = int(end_round)
        self.count: int = 0
        self.avg: OrderedDict[str, Tensor] = OrderedDict()
        self._snapshots_norms: list[Tensor] = []

    @torch.no_grad()
    def update(self, global_shared: Mapping[str, Tensor], round_id: int) -> None:
        if not (self.start_round <= int(round_id) <= self.end_round):
            return
        self.count += 1
        alpha = 1.0 / float(self.count)
        flat_chunks: list[Tensor] = []
        for name in self.shared_keys:
            if name not in global_shared:
                continue
            x = global_shared[name]
            if not torch.is_floating_point(x):
                self.avg[name] = x.detach().cpu().clone()
                continue
            xf = x.detach().cpu().float()
            flat_chunks.append(xf.reshape(-1))
            if name not in self.avg:
                self.avg[name] = xf.clone()
            else:
                self.avg[name].lerp_(xf, alpha)
        if flat_chunks:
            self._snapshots_norms.append(torch.cat(flat_chunks))

    @torch.no_grad()
    def export_shared_state(self, template_shared: Mapping[str, Tensor]) -> OrderedDict[str, Tensor]:
        if self.count <= 0:
            raise RuntimeError("TailGlobalAverage has accumulated 0 snapshots")
        out: OrderedDict[str, Tensor] = OrderedDict()
        for k, tmpl in template_shared.items():
            if k in self.avg and torch.is_floating_point(tmpl):
                out[k] = self.avg[k].to(device=tmpl.device, dtype=tmpl.dtype).clone()
            else:
                out[k] = tmpl.detach().clone()
        return out

    @torch.no_grad()
    def tail_relative_dispersion(self) -> float:
        """Compute `R_tail = (1/L) sum_{t in S} ||omega^t - omega_bar||_2 / (||omega_bar||_2 + eps)`."""
        if not self._snapshots_norms:
            return 0.0
        avg_flat = torch.cat([
            self.avg[n].reshape(-1) for n in self.shared_keys
            if n in self.avg and torch.is_floating_point(self.avg[n])
        ])
        denom = float(avg_flat.norm().item()) + 1e-12
        rels = [float((s - avg_flat).norm().item()) / denom for s in self._snapshots_norms]
        return sum(rels) / len(rels)

    def state_dict(self) -> dict[str, Any]:
        return {
            "start_round": self.start_round,
            "end_round": self.end_round,
            "count": self.count,
            "avg": OrderedDict((k, v.cpu().clone()) for k, v in self.avg.items()),
        }

    def load_state_dict(self, sd: Mapping[str, Any]) -> None:
        self.start_round = int(sd["start_round"])
        self.end_round = int(sd["end_round"])
        self.count = int(sd["count"])
        self.avg = OrderedDict((k, v.cpu().clone()) for k, v in sd["avg"].items())
        self._snapshots_norms.clear()


class ChannelMoments:
    """Exact Welford online batch-merging channel moments (`mean` and unbiased `var`) in FP64."""

    def __init__(self) -> None:
        self.n: int = 0
        self.mean: Tensor | None = None
        self.m2: Tensor | None = None

    @torch.no_grad()
    def add(self, x: Tensor) -> None:
        xf = x.detach().float()
        dims = (0,) + tuple(range(2, xf.ndim))
        m = int(xf.numel() // xf.size(1))
        if m <= 0:
            return
        var, mean = torch.var_mean(xf, dim=dims, correction=0)
        mean64 = mean.double()
        m2_64 = var.double() * float(m)

        if self.n == 0 or self.mean is None or self.m2 is None:
            self.n = m
            self.mean = mean64
            self.m2 = m2_64
            return

        total = self.n + m
        delta = mean64 - self.mean
        self.m2 = self.m2 + m2_64 + delta.square() * (float(self.n) * float(m) / float(total))
        self.mean = self.mean + delta * (float(m) / float(total))
        self.n = total


@torch.no_grad()
def calibrate_private_bn_welford(
    model: nn.Module,
    deterministic_train_loader: Any,
    device: torch.device,
) -> OrderedDict[str, Tensor]:
    """Single-pass deterministic local `TRAIN` BN running-statistics recalibration via exact Welford moments.

    - Strictly preserves learned BN affine parameters (`weight`, `bias`) and all shared weights.
    - Handles uneven tail batches (even `batch_size == 1`) without biased exponential-moving-average drift.
    - Returns updated CPU `state_dict()` of `model`.
    """
    model.eval()
    banks: dict[nn.modules.batchnorm._BatchNorm, ChannelMoments] = {}
    hooks: list[Any] = []

    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.track_running_stats:
            bank = ChannelMoments()
            banks[mod] = bank

            def _pre_hook(_m: nn.Module, inputs: tuple[Any, ...], _b: ChannelMoments = bank) -> None:
                _b.add(inputs[0])

            hooks.append(mod.register_forward_pre_hook(_pre_hook))
            mod.reset_running_stats()
            mod.train()

    try:
        for images, *_ in deterministic_train_loader:
            if int(images.size(0)) == 0:
                continue
            imgs = images.to(device, non_blocking=device.type == "cuda")
            with eval_bn_for_singleton_batch(model, int(imgs.size(0))):
                # Note: for singleton tail batch (B==1), pre-hook still records the exact 1-sample spatial moments
                # in `ChannelMoments` while `eval_bn_for_singleton_batch` prevents PyTorch BatchNorm1d/2d crash!
                model(imgs)
    finally:
        for h in hooks:
            h.remove()

    for mod, bank in banks.items():
        if bank.n < 2 or bank.mean is None or bank.m2 is None:
            raise RuntimeError(f"Insufficient samples ({bank.n}) during Private-BN Welford calibration")
        assert mod.running_mean is not None and mod.running_var is not None
        mod.running_mean.copy_(bank.mean.to(device=mod.running_mean.device, dtype=mod.running_mean.dtype))
        mod.running_var.copy_(
            (bank.m2 / float(bank.n - 1)).to(device=mod.running_var.device, dtype=mod.running_var.dtype)
        )
        if mod.num_batches_tracked is not None:
            mod.num_batches_tracked.fill_(int(bank.n))

    model.eval()
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())


def train_local_fedmca(
    model: nn.Module,
    loader: Any,
    *,
    trajectory: str,
    device: torch.device,
    epochs: int,
    lr: float,
    optimizer_config: dict[str, object],
    label_smoothing: float,
    grad_clip_norm: float,
    global_seed: int,
    round_id: int,
    client_id: str,
    train_prior_bias: Tensor | None = None,
    mpcr_total_prob: float = float(FEDMCA_FROZEN_CONFIG["mpcr_total_prob"]),
    mpcr_stage1_prob: float = float(FEDMCA_FROZEN_CONFIG["mpcr_stage1_prob"]),
    mpcr_max_ratio: float = float(FEDMCA_FROZEN_CONFIG["mpcr_max_ratio"]),
) -> dict[str, float]:
    """1x-speed single-backward-pass local training loop for `FedMCA`."""
    flags = trajectory_flags(trajectory)
    use_mpcr = flags["use_mpcr"]
    use_sdpc = flags["use_sdpc"]

    resolved = dict(optimizer_config)
    opt_name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = create_local_optimizer(opt_name, trainable_params, resolved)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    b_train_dev: Tensor | None = None
    if use_sdpc and train_prior_bias is not None:
        b_train_dev = train_prior_bias.to(device=device, dtype=torch.float32).unsqueeze(0)

    mpcr_ctrl: _MPCRHookController | None = None
    mpcr_rng: torch.Generator | None = None
    if use_mpcr:
        mpcr_rng = torch.Generator(device="cpu").manual_seed(
            derived_seed(global_seed, "mpcr", round_id, client_id)
        )
        mpcr_ctrl = _MPCRHookController(model, max_ratio=mpcr_max_ratio)
        mpcr_ctrl.rng = mpcr_rng

    model.train()
    loss_sum = 0.0
    visits = 0
    step_count = 0
    s1_triggers = 0
    s2_triggers = 0
    abs_log_scale_sum = 0.0
    clip_frac_sum = 0.0
    mean_err_max = 0.0
    d_feat_sum = 0.0

    try:
        for local_epoch in range(epochs):
            sampler = getattr(loader, "sampler", None)
            generator = getattr(sampler, "generator", None)
            if generator is not None:
                generator.manual_seed(derived_seed(global_seed, round_id, client_id, local_epoch))

            for images, labels in loader:
                bsz = int(labels.size(0))
                if bsz == 0:
                    continue
                images = images.to(device, non_blocking=device.type == "cuda")
                labels = labels.to(device, non_blocking=device.type == "cuda")

                if mpcr_ctrl is not None and mpcr_rng is not None and bsz >= 2 and mpcr_total_prob > 0.0:
                    r_draw = float(torch.rand(1, generator=mpcr_rng).item())
                    if r_draw < float(mpcr_stage1_prob):
                        mpcr_ctrl.active_stage = 1
                        s1_triggers += 1
                    elif r_draw < float(mpcr_total_prob):
                        mpcr_ctrl.active_stage = 2
                        s2_triggers += 1
                    else:
                        mpcr_ctrl.active_stage = 0
                    mpcr_ctrl.last_tele = None
                elif mpcr_ctrl is not None:
                    mpcr_ctrl.active_stage = 0
                    mpcr_ctrl.last_tele = None

                with eval_bn_for_singleton_batch(model, bsz):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(images)
                    if b_train_dev is not None:
                        logits = logits + b_train_dev
                    loss = criterion(logits, labels)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite FedMCA local loss")
                    loss.backward()
                    gnorm = torch.nn.utils.clip_grad_norm_(
                        trainable_params, grad_clip_norm, error_if_nonfinite=True
                    )
                    if not torch.isfinite(gnorm):
                        raise FloatingPointError("non-finite FedMCA gradient norm")
                    optimizer.step()

                if mpcr_ctrl is not None and mpcr_ctrl.last_tele is not None:
                    lt = mpcr_ctrl.last_tele
                    abs_log_scale_sum += lt["mean_abs_log_scale"]
                    clip_frac_sum += lt["scale_clip_fraction"]
                    mean_err_max = max(mean_err_max, lt["mean_preservation_error"])
                    d_feat_sum += lt["d_feature_rel"]

                loss_sum += float(loss.detach().item()) * bsz
                visits += bsz
                step_count += 1
    finally:
        if mpcr_ctrl is not None:
            mpcr_ctrl.active_stage = 0
            mpcr_ctrl.remove()
        del optimizer

    trig_total = s1_triggers + s2_triggers
    denom_s = max(step_count, 1)
    denom_t = max(trig_total, 1)
    return {
        "loss": loss_sum / max(visits, 1),
        "sample_visits": float(visits),
        "mpcr_trigger_rate": float(trig_total) / denom_s,
        "mpcr_stage1_rate": float(s1_triggers) / denom_s,
        "mpcr_stage2_rate": float(s2_triggers) / denom_s,
        "mpcr_mean_abs_log_scale": abs_log_scale_sum / denom_t if trig_total > 0 else 0.0,
        "mpcr_clip_fraction": clip_frac_sum / denom_t if trig_total > 0 else 0.0,
        "mpcr_mean_preservation_error": mean_err_max,
        "mpcr_d_feature_rel": d_feat_sum / denom_t if trig_total > 0 else 0.0,
    }
