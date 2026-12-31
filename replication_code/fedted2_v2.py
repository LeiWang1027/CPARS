"""FedTED^2-v2: Private Domain-Adaptive Normalization + Label-Guided One-Sided Knowledge Preservation (LG-OKP).

Co-designed by Antigravity x Codex 6.3-Astra (Round-3 Joint Refactor):
  1. Module A (`TEDIBDCNorm2dV2`):
     - Keeps Stage-3 late-block (`stage3[3,4,5].norm1`) bounded soft-threshold BN-IN calibration.
     - Privatizes `tau` and `theta_gain` (576 floats) per client alongside `private_bn` and `weight/bias`:
       * Eliminates cross-domain threshold averaging conflict (e.g., Quickdraw vs Real/Clipart).
       * Achieves STRICT ZERO extra communication bytes relative to plain `Private-BN` (`0.953M` params, `< 1.0M`).
     - Supports `bypass_ted=True` so the frozen round-start anchor can optionally evaluate the clean BN path,
       and logs `var_bn` vs `var_fused` telemetry.

  2. Module B (`LG-OKP`: Label-Guided One-Sided Knowledge Preservation, replacing v1.0 `TES-GASD`):
     - Eliminates batch-size-dependent `rho_k = clip((B_k - 7)/10)` and unconditional full-class KL + feature distillation.
     - Correctness Gate: `c_i = 1[argmax(q_i) == y_i]` -> wrong anchor predictions emit STRICT ZERO protection gradient.
     - One-Sided Degradation Gate: `h_i = 1[p_{i,y_i} < q_{i,y_i}]` -> once student matches/exceeds anchor on true class,
       anchor immediately steps aside (`m_i = c_i * h_i = 0`).
     - Binary KL (`D_BKL(q_i^y || p_i^y)`): analytical logit gradient is `alpha_i * (p_i - e_{y_i})` with `0 <= alpha_i <= 1`,
       strictly collinear (+1 cosine) with true-class hard CE gradient, decoupled from `label_smoothing=0.2` uniform noise!
     - Local Zero-Comm Class Budget: `b_{k,c} = min(1, n_k / (C * max(n_{k,c}, 1)))` prevents majority classes (e.g. 49.5:1 ISIC)
       from monopolizing protection weight.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dcrcng.federated.local_train import train_local
from dcrcng.models.blocks import DropPath, LiteConv
from dcrcng.models.registry import create_model
from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed

from models_exp import _inv_softplus, _replace_gn_with_bn


FEDTED2_V2_VARIANTS: tuple[str, ...] = (
    "v2_n1_private_bn",         # N1: 0.953M + Private-BN (neither module)
    "v2_n2_private_ted_only",   # N2: 0.953M + Private TED-IBDC v2 Only
    "v2_n3_lg_okp_only",        # N3: 0.953M + Private-BN + LG-OKP Only
    "v2_p_primary",             # N4-Primary: Private TED-IBDC v2 + Bypass-TED Anchor + LG-OKP (lambda=0.50)
    "v2_m_matched_anchor",      # Variant-M : Private TED-IBDC v2 + Matched-TED Anchor + LG-OKP (lambda=0.50)
    "v2_f_guarded_feat",        # Variant-F : Private TED-IBDC v2 + Bypass-TED Anchor + LG-OKP + Guarded Feat (0.25)
    "v2_v_postnorm",            # Variant-V : Private TED-IBDC v2 (with post-fusion BN variance norm) + LG-OKP
)

FEDTED2_V2_PAPER_NAMES: dict[str, str] = {
    "v2_n1_private_bn": "v2-N1: w/o Dual-Modules (0.953M + Private-BN)",
    "v2_n2_private_ted_only": "v2-N2: w/ Private TED-IBDC v2 Only (Zero Extra Comm)",
    "v2_n3_lg_okp_only": "v2-N3: w/ LG-OKP One-Sided Protection Only",
    "v2_p_primary": "FedTED²-v2 Primary (Private TED-IBDC + Bypass-Anchor LG-OKP)",
    "v2_m_matched_anchor": "FedTED²-v2-M (Private TED-IBDC + Matched-Anchor LG-OKP)",
    "v2_f_guarded_feat": "FedTED²-v2-F (Private TED-IBDC + LG-OKP + Guarded Feature Cosine)",
    "v2_v_postnorm": "FedTED²-v2-V (Private TED-IBDC w/ Post-Norm + LG-OKP)",
}

FEDTED2_V2_FROZEN: dict[str, float] = {
    "lambda_protect": 0.50,
    "lambda_feat_guarded": 0.25,
    "warmup_start": 5.0,
    "warmup_ramp": 20.0,
    "w_max": 0.30,
    "tau_init": 0.45,
    "gain_init": 0.60,
    "soft_temp": 0.05,
}


class TEDIBDCNorm2dV2(nn.Module):
    """Client-Private Domain-Adaptive BN-IN Calibration Layer (`TED-IBDC v2`)."""

    def __init__(
        self,
        num_features: int,
        *,
        eps: float = 1e-5,
        momentum: float = 0.1,
        w_max: float = 0.30,
        tau_init: float = 0.45,
        gain_init: float = 0.60,
        soft_temp: float = 0.05,
        use_post_norm: bool = False,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.w_max = float(w_max)
        self.soft_temp = float(soft_temp)
        self.bypass_ted: bool = False
        self.use_post_norm: bool = bool(use_post_norm)

        self.private_bn = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=False, track_running_stats=True
        )
        self.instance_norm = nn.InstanceNorm2d(num_features, eps=eps, affine=False, track_running_stats=False)
        self.post_norm: nn.BatchNorm2d | None = (
            nn.BatchNorm2d(num_features, eps=eps, momentum=momentum, affine=False, track_running_stats=True)
            if self.use_post_norm
            else None
        )

        # ALL 4 parameter vectors are client-private in v2 -> 0 extra communication bytes over Private-BN!
        self.tau = nn.Parameter(torch.full((1, num_features), float(tau_init)))
        self.theta_gain = nn.Parameter(torch.full((1, num_features), _inv_softplus(gain_init)))
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self._last_stats: dict[str, float] = {}

    def forward(self, u: Tensor) -> Tensor:
        u_bn = self.private_bn(u)
        if self.bypass_ted:
            fused = u_bn
        else:
            u_in = self.instance_norm(u)
            d = (u_bn - u_in).detach().abs().mean(dim=(2, 3))
            excess = self.soft_temp * F.softplus((d - self.tau) / self.soft_temp)
            gain = F.softplus(self.theta_gain)
            w = self.w_max * torch.tanh(gain * excess)
            w_4d = w.unsqueeze(-1).unsqueeze(-1)
            fused = u_bn + w_4d * (u_in - u_bn)

            if not self.training:
                w_det = w.detach().float()
                w_mean = float(w_det.mean().cpu())
                w_std = float(w_det.var(unbiased=False).sqrt().cpu())
                var_bn = float(u_bn.detach().float().var(dim=(0, 2, 3), unbiased=False).mean().cpu())
                var_fused = float(fused.detach().float().var(dim=(0, 2, 3), unbiased=False).mean().cpu())
                self._last_stats = {
                    "disagreement_mean": float(d.detach().float().mean().cpu()),
                    "tau_mean": float(self.tau.detach().float().mean().cpu()),
                    "gain_mean": float(gain.detach().float().mean().cpu()),
                    "w_mean": w_mean,
                    "w_p95": float(torch.quantile(w_det.reshape(-1), 0.95).cpu()),
                    "w_max_obs": float(w_det.amax().cpu()),
                    "w_cv": w_std / max(w_mean, 1e-8),
                    "active_frac_gt_2pct": float((w_det > 0.02).float().mean().cpu()),
                    "var_bn": var_bn,
                    "var_fused": var_fused,
                    "var_ratio": var_fused / max(var_bn, 1e-8),
                }

            if self.post_norm is not None:
                fused = self.post_norm(fused)

        return fused * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


def set_ted_bypass(model: nn.Module, *, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, TEDIBDCNorm2dV2):
            m.bypass_ted = bool(enabled)


def _make_ted_ibdc_v2(gn: nn.GroupNorm, *, use_post_norm: bool = False) -> TEDIBDCNorm2dV2:
    mod = TEDIBDCNorm2dV2(
        gn.num_channels,
        eps=gn.eps,
        momentum=0.1,
        w_max=FEDTED2_V2_FROZEN["w_max"],
        tau_init=FEDTED2_V2_FROZEN["tau_init"],
        gain_init=FEDTED2_V2_FROZEN["gain_init"],
        soft_temp=FEDTED2_V2_FROZEN["soft_temp"],
        use_post_norm=use_post_norm,
    )
    if gn.affine:
        with torch.no_grad():
            mod.weight.copy_(gn.weight)
            mod.bias.copy_(gn.bias)
    return mod


def build_fedted2_v2_model(num_classes: int, variant: str) -> nn.Module:
    if variant not in FEDTED2_V2_VARIANTS:
        raise ValueError(f"Unknown FedTED2-v2 variant: {variant}")

    base = create_model(
        "fedavg_base_stage3",
        num_classes=num_classes,
        expansion=2.5,
        use_lean_shsa=True,
        use_se=True,
        drop_path_rate=0.15,
        gamma_lite_init=0.01,
        max_gn_groups=8,
        gamma_attention_init=1e-5,
    )

    has_ted = variant in {
        "v2_n2_private_ted_only",
        "v2_p_primary",
        "v2_m_matched_anchor",
        "v2_f_guarded_feat",
        "v2_v_postnorm",
    }
    if has_ted:
        use_post = variant == "v2_v_postnorm"
        for idx in (3, 4, 5):
            blk = base.stage3[idx]
            assert isinstance(blk, LiteConv) and isinstance(blk.norm1, nn.GroupNorm)
            blk.norm1 = _make_ted_ibdc_v2(blk.norm1, use_post_norm=use_post)

    _replace_gn_with_bn(base)
    return base


def v2_private_state_keys(model: nn.Module, variant: str) -> set[str]:
    """Return all client-private state_dict keys for FedTED^2-v2.

    Every BatchNorm2d AND every parameter/buffer inside `TEDIBDCNorm2dV2` (`tau`, `theta_gain`, `weight`, `bias`,
    `private_bn.*`, optional `post_norm.*`) stays strictly client-private, guaranteeing identical shared upload bytes
    to `Private-BN` (`v2_n1_private_bn`).
    """
    if variant not in FEDTED2_V2_VARIANTS:
        raise ValueError(f"Unknown FedTED2-v2 variant: {variant}")

    private_prefixes: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, (TEDIBDCNorm2dV2, nn.BatchNorm2d)):
            private_prefixes.add(f"{name}.")
    return {
        key for key in model.state_dict()
        if any(key.startswith(p) for p in private_prefixes)
    }


def build_class_budget_from_counts(class_counts: Tensor) -> Tensor:
    """Compute b_{k,c} = min(1.0, n_k / (C * max(n_{k,c}, 1))) from client local train counts [C]."""
    counts = class_counts.to(torch.float32)
    n_total = float(counts.sum().item())
    num_classes = int(counts.numel())
    if n_total <= 0 or num_classes <= 0:
        return torch.ones_like(counts, dtype=torch.float32)
    budget = n_total / (float(num_classes) * counts.clamp_min(1.0))
    return budget.clamp(min=0.0, max=1.0)


def extract_loader_class_budget(loader: Any, num_classes: int) -> Tensor:
    """Count local train class frequencies from `loader.dataset` (without extra image decoding when possible)."""
    counts = torch.zeros(num_classes, dtype=torch.long)
    ds = getattr(loader, "dataset", None)
    rows = getattr(ds, "rows", None)
    if isinstance(rows, list) and rows and isinstance(rows[0], Mapping) and "label" in rows[0]:
        for r in rows:
            y = int(r["label"])
            if 0 <= y < num_classes:
                counts[y] += 1
        return build_class_budget_from_counts(counts)

    # Fallback for TensorDataset / generic Dataset in unit tests
    tensors = getattr(ds, "tensors", None)
    if isinstance(tensors, tuple) and len(tensors) >= 2:
        labels = tensors[1].detach().cpu().long().view(-1)
        for c in range(num_classes):
            counts[c] = int((labels == c).sum().item())
        return build_class_budget_from_counts(counts)

    for _, labels in loader:
        y_cpu = labels.detach().cpu().long().view(-1)
        for c in range(num_classes):
            counts[c] += int((y_cpu == c).sum().item())
    return build_class_budget_from_counts(counts)


def lg_okp_binary_kl_exact(
    logits: Tensor,
    anchor_logits: Tensor,
    targets: Tensor,
    class_budget: Tensor,
    *,
    round_id: int,
    lambda_protect: float = 0.50,
    warmup_start: float = 5.0,
    warmup_ramp: float = 20.0,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Exact differentiable One-Sided Binary-KL protection term + detached weight `extra_weight` for verification.

    Returns `(bkl_weighted_loss_mean, detached_reweight_hard_ce_mean, telemetry)` where both loss terms have
    provably identical parameter gradients (`rtol=1e-5, atol=1e-6`)!
    """
    ramp = min(1.0, max(0.0, (float(round_id) - warmup_start) / warmup_ramp))
    p = logits.float().softmax(dim=-1)
    with torch.no_grad():
        q = anchor_logits.detach().float().softmax(dim=-1)
        y_idx = targets.unsqueeze(1)
        q_y = q.gather(1, y_idx).squeeze(1)
        p_y_det = p.detach().gather(1, y_idx).squeeze(1)
        anchor_correct = (q.argmax(dim=-1) == targets)
        degraded = (p_y_det < q_y)
        gate_m = (anchor_correct & degraded).to(logits.dtype)

        deficit = (q_y - p_y_det).clamp_min(0.0)
        alpha = (deficit / (1.0 - p_y_det).clamp_min(1e-7)).clamp(0.0, 1.0) * gate_m.float()
        b_y = class_budget.to(device=logits.device, dtype=torch.float32)[targets]
        scale_i = float(lambda_protect * ramp) * b_y * gate_m.float()
        extra_weight = float(lambda_protect * ramp) * b_y * alpha

        wrong_mask = ~anchor_correct
        wrong_w = float(extra_weight[wrong_mask].amax().item()) if bool(wrong_mask.any()) else 0.0
        improved_mask = anchor_correct & (~degraded)
        improved_w = float(extra_weight[improved_mask].amax().item()) if bool(improved_mask.any()) else 0.0

    # 1. Detached hard-CE equivalent surrogate: stopgrad(extra_weight) * CE_hard(logits, targets)
    hard_ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=0.0)
    surrogate_loss = (extra_weight.to(logits.dtype) * hard_ce).mean()

    # 2. Direct analytical Binary KL: scale_i * [q_y * log(q_y / p_y) + (1 - q_y) * log((1 - q_y) / (1 - p_y))]
    p_y = p.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-7, 1.0 - 1e-7)
    q_y_clamped = q_y.clamp(1e-7, 1.0 - 1e-7)
    bkl_i = (
        q_y_clamped * (torch.log(q_y_clamped) - torch.log(p_y))
        + (1.0 - q_y_clamped) * (torch.log1p(-q_y_clamped) - torch.log1p(-p_y))
    )
    direct_bkl_loss = (scale_i * bkl_i).mean().to(logits.dtype)

    tele = {
        "ramp": float(ramp),
        "anchor_correct_rate": float(anchor_correct.float().mean().item()),
        "protect_rate": float((gate_m > 0).float().mean().item()),
        "extra_weight_mean": float(extra_weight.mean().item()),
        "extra_weight_max": float(extra_weight.amax().item()) if extra_weight.numel() > 0 else 0.0,
        "wrong_anchor_extra_weight": wrong_w,
        "improved_student_extra_weight": improved_w,
        "bkl_value": float(direct_bkl_loss.detach().item()),
    }
    return direct_bkl_loss, surrogate_loss, tele


def _configure_v2_anchor(model: nn.Module, *, bypass_ted: bool) -> nn.Module:
    """Create stateless frozen round-start anchor: deterministic DropPath/Dropout off, current-batch BN on."""
    anchor = copy.deepcopy(model)
    anchor.requires_grad_(False)
    anchor.eval()
    for m in anchor.modules():
        if isinstance(m, DropPath):
            m.eval()
        elif isinstance(m, nn.BatchNorm2d):
            m.train()
            m.momentum = 0.0
    set_ted_bypass(anchor, enabled=bypass_ted)
    return anchor


def train_local_fedted2_v2(
    model: nn.Module,
    loader: Any,
    *,
    variant: str,
    device: torch.device,
    epochs: int,
    lr: float,
    optimizer_config: dict[str, object],
    label_smoothing: float,
    grad_clip_norm: float,
    global_seed: int,
    round_id: int,
    client_id: str,
    num_classes: int,
) -> dict[str, float]:
    if variant not in FEDTED2_V2_VARIANTS:
        raise ValueError(f"Unknown FedTED2-v2 variant: {variant}")

    uses_protection = variant in {
        "v2_n3_lg_okp_only",
        "v2_p_primary",
        "v2_m_matched_anchor",
        "v2_f_guarded_feat",
        "v2_v_postnorm",
    }
    set_ted_bypass(model, enabled=False)

    if not uses_protection:
        res = train_local(
            model,
            loader,
            device=device,
            epochs=epochs,
            lr=lr,
            optimizer_config=optimizer_config,
            label_smoothing=label_smoothing,
            grad_clip_norm=grad_clip_norm,
            global_seed=global_seed,
            round_id=round_id,
            client_id=client_id,
        )
        res.update({
            "bkl_loss": 0.0,
            "feat_loss": 0.0,
            "anchor_correct_rate": 0.0,
            "protect_rate": 0.0,
            "extra_weight_mean": 0.0,
            "extra_weight_max": 0.0,
        })
        return res

    cfg = FEDTED2_V2_FROZEN
    ramp = min(1.0, max(0.0, (float(round_id) - cfg["warmup_start"]) / cfg["warmup_ramp"]))
    if ramp <= 0.0:
        res = train_local(
            model,
            loader,
            device=device,
            epochs=epochs,
            lr=lr,
            optimizer_config=optimizer_config,
            label_smoothing=label_smoothing,
            grad_clip_norm=grad_clip_norm,
            global_seed=global_seed,
            round_id=round_id,
            client_id=client_id,
        )
        res.update({
            "bkl_loss": 0.0,
            "feat_loss": 0.0,
            "anchor_correct_rate": 0.0,
            "protect_rate": 0.0,
            "extra_weight_mean": 0.0,
            "extra_weight_max": 0.0,
        })
        return res

    bypass_anchor_ted = variant != "v2_m_matched_anchor"
    use_guarded_feat = variant == "v2_f_guarded_feat"
    class_budget = extract_loader_class_budget(loader, num_classes).to(device)
    anchor_model = _configure_v2_anchor(model, bypass_ted=bypass_anchor_ted).to(device)

    resolved = dict(optimizer_config)
    opt_name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)
    optimizer = create_local_optimizer(opt_name, model.parameters(), resolved)
    ce_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    model.train()
    loss_sum = 0.0
    bkl_sum = 0.0
    ft_sum = 0.0
    anc_ok_sum = 0.0
    prot_rate_sum = 0.0
    ew_mean_sum = 0.0
    ew_max_obs = 0.0
    visits = 0

    for local_epoch in range(epochs):
        sampler = getattr(loader, "sampler", None)
        generator = getattr(sampler, "generator", None)
        if generator is not None:
            generator.manual_seed(derived_seed(global_seed, round_id, client_id, local_epoch))

        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)

            feats = model.forward_features(images)  # type: ignore[operator]
            logits = model.classifier(feats)  # type: ignore[operator]
            ce_loss = ce_criterion(logits, labels)

            with torch.no_grad():
                a_feats = anchor_model.forward_features(images)  # type: ignore[operator]
                a_logits = anchor_model.classifier(a_feats)  # type: ignore[operator]

            _, surrogate_prot_loss, tele = lg_okp_binary_kl_exact(
                logits,
                a_logits,
                labels,
                class_budget,
                round_id=round_id,
                lambda_protect=cfg["lambda_protect"],
                warmup_start=cfg["warmup_start"],
                warmup_ramp=cfg["warmup_ramp"],
            )

            if use_guarded_feat:
                with torch.no_grad():
                    q = a_logits.float().softmax(dim=-1)
                    p_det = logits.detach().float().softmax(dim=-1)
                    y_idx = labels.unsqueeze(1)
                    gate_m = ((q.argmax(dim=-1) == labels) & (p_det.gather(1, y_idx).squeeze(1) < q.gather(1, y_idx).squeeze(1))).float()
                    b_y = class_budget[labels]
                    f_weight = float(cfg["lambda_feat_guarded"] * ramp) * b_y * gate_m
                cos_dist = 1.0 - F.cosine_similarity(feats, a_feats, dim=-1, eps=1e-6)
                ft_loss = (f_weight.to(logits.dtype) * cos_dist).mean()
            else:
                ft_loss = logits.new_zeros(())

            loss = ce_loss + surrogate_prot_loss + ft_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite v2 local loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite v2 gradient norm")
            optimizer.step()

            n = int(labels.numel())
            loss_sum += float(loss.detach()) * n
            bkl_sum += tele["bkl_value"] * n
            ft_sum += float(ft_loss.detach()) * n
            anc_ok_sum += tele["anchor_correct_rate"] * n
            prot_rate_sum += tele["protect_rate"] * n
            ew_mean_sum += tele["extra_weight_mean"] * n
            ew_max_obs = max(ew_max_obs, tele["extra_weight_max"])
            visits += n

    del optimizer, anchor_model
    denom = max(visits, 1)
    return {
        "loss": loss_sum / denom,
        "bkl_loss": bkl_sum / denom,
        "feat_loss": ft_sum / denom,
        "anchor_correct_rate": anc_ok_sum / denom,
        "protect_rate": prot_rate_sum / denom,
        "extra_weight_mean": ew_mean_sum / denom,
        "extra_weight_max": ew_max_obs,
        "sample_visits": float(visits),
    }


def collect_v2_telemetry(model: nn.Module) -> dict[str, Any]:
    out: dict[str, Any] = {}
    w_means: list[float] = []
    taus: list[float] = []
    gains: list[float] = []
    actives: list[float] = []
    var_ratios: list[float] = []
    per_block: dict[str, dict[str, float]] = {}
    for name, m in model.named_modules():
        if isinstance(m, TEDIBDCNorm2dV2) and m._last_stats:
            st = {k: float(v) for k, v in m._last_stats.items()}
            per_block[name] = st
            w_means.append(st["w_mean"])
            taus.append(st["tau_mean"])
            gains.append(st["gain_mean"])
            actives.append(st["active_frac_gt_2pct"])
            var_ratios.append(st["var_ratio"])
    if w_means:
        out["ted_w_mean"] = sum(w_means) / len(w_means)
        out["ted_tau_mean"] = sum(taus) / len(taus)
        out["ted_gain_mean"] = sum(gains) / len(gains)
        out["ted_active_frac"] = sum(actives) / len(actives)
        out["ted_var_ratio_mean"] = sum(var_ratios) / len(var_ratios)
        out["per_block"] = per_block
    return out
