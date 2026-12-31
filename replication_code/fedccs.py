"""FedCCS (Round-10 Endgame): 1x-Speed Class-wise Classifier Shrinkage + MPCR for Natural-Shift FL.

Co-designed by Antigravity x Codex 6.3-Astra (Round-10 Final Architecture Validation — Zero Round-11 Rule)
on top of the inherited <1.0M `Fed-LiteViT` (`fedavg_base_stage3`, 0.953M, ASOC_117131) backbone:

  Permanent Stop-Loss Enforced:
    - Stage-4 spatial adapters (`S^3A`): OFF (permanently retired due to `-0.35..-0.80` logit-subspace cancellation).
    - Dual-View double backbone forward: OFF (`1.0x` single backbone forward `f = F_{theta, phi_BN}(x; xi_MPCR)` ONLY).
    - Post-aggregation BN refresh (`VAL-A1`), `B=1.0 tanh` clipping, and `Margin Gate`: OFF (pure `VAL-A0` evaluation).

  Three Orthogonal 1.0x-Speed Variants (`15 runs` across 5 dev benchmarks, `test_access_allowed = False`):
    1. `r10_c0_fedper_mpcr`      [R10-C0]: `FedPer + MPCR` (`Private-BN` + `R6-02 MPCR` + full client-private classifier `U_k f + b_k`).
    2. `r10_c1_uniform_shrink`   [R10-C1]: `MPCR + Trace-Matched Uniform Classifier Shrinkage` (`A_k = bar_alpha_k * I_C`).
    3. `r10_c2_classwise_shrink` [R10-C2]: `MPCR + Class-wise Classifier Shrinkage (CCS)`:
       - Single backbone forward `f = F_{theta, phi_BN}(x; xi_MPCR)`.
       - Private prediction path `z_p = U_k f + b_k`, `L_p = CE_LS(z_p, y)` -> sole gradient supervisor of backbone `theta`,
         `Private-BN`, and `(U_k, b_k)` (independent gradient clipping from `(G, a)` so `rho=0` is bit-exact identical to `C0`!).
       - Detached shared reference classifier `z_g = G sg(f) + a`, `L_g = CE_LS(z_g, y)` -> trains `(G, a)` ONLY (`0.0` grad to `theta`),
         uploaded & aggregated via unmodified sample-weighted `FedAvg` (`0 Bytes` extra communication over `Private-BN`!).
       - Post-optimizer-step PSD centered class-wise shrinkage toward start-of-round frozen `G_ref^t = sg(G^t)`
         (OFF in Round 1 `round_id == 0`; ON in Rounds `2..100`; private bias `b_k` unshrunk):
           `rho_{k,c} = 0.10 * 128 / (128 + C * n_{k,c})`,   `alpha_{k,c} = 1 - (1 - rho_{k,c})^{1 / S_k}`,
           `U_k <- U_k^+ + P A_k P (G_ref^t - U_k^+)`,       `P = I_C - (1/C) 1 1^T`.

  Hard Invariants:
    - Trainable parameters at `C = 65` (`Office-Home`): `C0 = 963,785 < 1.0M`, `C1/C2 = 976,330 < 1.0M`.
    - `0 Bytes` extra communication over `Private-BN` (`C1/C2` shared tensors `{theta, G, a}` bit-identical to `Private-BN`).
    - Strict TEST isolation (`test_access_allowed = False`, zero `build_authorized_test_loaders` import).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed

from fedarc import eval_bn_for_singleton_batch
from fedmca import FEDMCA_FROZEN_CONFIG, _MPCRHookController, build_fedmca_model


FEDCCS_VARIANTS: tuple[str, ...] = (
    "r10_c0_fedper_mpcr",       # R10-C0: FedPer + MPCR (No shared reference head, no shrinkage)
    "r10_c1_uniform_shrink",    # R10-C1: MPCR + Trace-Matched Uniform Classifier Shrinkage
    "r10_c2_classwise_shrink",  # R10-C2: MPCR + Class-wise Classifier Shrinkage (CCS Primary Candidate)
)

FEDCCS_PAPER_NAMES: dict[str, str] = {
    "r10_c0_fedper_mpcr": "R10-C0: FedPer + MPCR (1x Adapter-Free Private Classifier + MPCR)",
    "r10_c1_uniform_shrink": "R10-C1: FedCCS-Uniform (MPCR + Trace-Matched Uniform Classifier Shrinkage)",
    "r10_c2_classwise_shrink": "R10-C2: FedCCS (MPCR + Evidence-Adaptive Class-wise Classifier Shrinkage)",
}


@dataclass(frozen=True)
class CCSConfig:
    rho_max: float = 0.10
    n_ref: float = 128.0
    mpcr_total_prob: float = float(FEDMCA_FROZEN_CONFIG["mpcr_total_prob"])    # 0.50
    mpcr_stage1_prob: float = float(FEDMCA_FROZEN_CONFIG["mpcr_stage1_prob"])  # 0.25
    mpcr_max_ratio: float = float(FEDMCA_FROZEN_CONFIG["mpcr_max_ratio"])      # 1.25
    shrink_warmup_rounds: int = 1                                              # Round 1 (round_id=0) OFF; Rounds 2..100 ON


FEDCCS_FROZEN_CONFIG: dict[str, float | int] = {
    "rho_max": 0.10,
    "n_ref": 128.0,
    "mpcr_total_prob": float(FEDMCA_FROZEN_CONFIG["mpcr_total_prob"]),
    "mpcr_stage1_prob": float(FEDMCA_FROZEN_CONFIG["mpcr_stage1_prob"]),
    "mpcr_max_ratio": float(FEDMCA_FROZEN_CONFIG["mpcr_max_ratio"]),
    "shrink_warmup_rounds": 1,
    "shrink_private_bias": 0,
    "spatial_adapters": 0,
    "dual_view": 0,
    "tanh_clip": 0,
    "bn_refresh": 0,
}


def fedccs_variant_spec(variant: str) -> dict[str, Any]:
    if variant not in FEDCCS_VARIANTS:
        raise ValueError(f"Unknown FedCCS variant: {variant}")
    has_ref = variant in {"r10_c1_uniform_shrink", "r10_c2_classwise_shrink"}
    return {
        "variant": variant,
        "enable_mpcr": True,
        "has_shared_ref_head": has_ref,
        "shrink_mode": (
            "none" if variant == "r10_c0_fedper_mpcr"
            else ("uniform" if variant == "r10_c1_uniform_shrink" else "classwise")
        ),
    }


@torch.no_grad()
def compute_class_shrinkage_schedule(
    class_counts: Tensor | list[int],
    *,
    num_steps_per_round: int,
    shrink_mode: str,
    rho_max: float = float(FEDCCS_FROZEN_CONFIG["rho_max"]),
    n_ref: float = float(FEDCCS_FROZEN_CONFIG["n_ref"]),
) -> dict[str, Tensor]:
    """Compute per-round `rho_{k,c}` and per-step `alpha_{k,c}` strictly from local TRAIN class counts (Codex Sec 5.4 & 5.6)."""
    if num_steps_per_round <= 0:
        raise ValueError(f"num_steps_per_round must be >= 1, got {num_steps_per_round}")
    counts = torch.as_tensor(class_counts, dtype=torch.float64)
    if counts.ndim != 1 or bool((counts < 0).any()):
        raise ValueError(f"Invalid 1D non-negative class_counts: {class_counts}")
    c_num = int(counts.numel())
    if c_num < 2:
        raise ValueError(f"num_classes must be >= 2, got {c_num}")

    if shrink_mode == "none" or float(rho_max) <= 0.0:
        z = torch.zeros(c_num, dtype=torch.float32)
        return {"rho_kc": z.clone(), "alpha_step_c2": z.clone(), "alpha_step": z.clone()}

    # Codex Sec 5.4 Eq 985: rho_{k,c} = rho_max * n_ref / (n_ref + C * n_{k,c})
    rho_kc = float(rho_max) * (float(n_ref) / (float(n_ref) + float(c_num) * counts))
    # Codex Sec 5.4 Eq 1040: alpha_{k,c} = 1 - (1 - rho_{k,c})^{1 / S_k}
    alpha_c2 = 1.0 - torch.pow((1.0 - rho_kc).clamp_min(1e-12), 1.0 / float(num_steps_per_round))

    if shrink_mode == "classwise":
        alpha_eff = alpha_c2
    elif shrink_mode == "uniform":
        # Codex Sec 5.6 Eq 1154: exact trace-matched uniform shrinkage `bar_alpha_k = (1/C) sum_c alpha_{k,c}`
        alpha_bar = alpha_c2.mean()
        alpha_eff = torch.full_like(alpha_c2, float(alpha_bar.item()))
    else:
        raise ValueError(f"Unknown shrink_mode: {shrink_mode}")

    return {
        "rho_kc": rho_kc.to(dtype=torch.float32),
        "alpha_step_c2": alpha_c2.to(dtype=torch.float32),
        "alpha_step": alpha_eff.to(dtype=torch.float32),
    }


@torch.no_grad()
def apply_centered_psd_classifier_shrinkage_(
    u_weight: Tensor,
    g_ref_weight: Tensor,
    alpha_step_vec: Tensor,
) -> float:
    """In-place `U_k <- U_k^+ + P A_k P (G_ref^t - U_k^+)` with `P = I_C - (1/C) 1 1^T` (Codex Sec 5.5 Eq 1091).

    Returns post-shrinkage centered Frobenius divergence `||P(U_k - G_ref^t)||_F`.
    """
    diff = (g_ref_weight.detach() - u_weight.detach()).float()
    diff_centered = diff - diff.mean(dim=0, keepdim=True)  # P (G_ref - U_k^+)
    a_col = alpha_step_vec.to(device=u_weight.device, dtype=torch.float32).view(-1, 1)
    scaled = a_col * diff_centered                        # A_k P (G_ref - U_k^+)
    update = scaled - scaled.mean(dim=0, keepdim=True)    # P A_k P (G_ref - U_k^+)
    u_weight.add_(update.to(dtype=u_weight.dtype))

    new_diff = (u_weight.detach() - g_ref_weight.detach()).float()
    new_centered = new_diff - new_diff.mean(dim=0, keepdim=True)
    return float(new_centered.norm().item())


@torch.no_grad()
def centered_classifier_frobenius_distance(u_weight: Tensor, g_weight: Tensor) -> float:
    """Compute `||P(U_k - G)||_F` along the class dimension `C` (`dim=0`)."""
    d = (u_weight.detach().float() - g_weight.detach().float())
    dc = d - d.mean(dim=0, keepdim=True)
    return float(dc.norm().item())


class FedCCSModel(nn.Module):
    """1.0x-Speed Adapter-Free Model for `R10-C0` (`FedPer + MPCR`), `R10-C1` (Uniform), and `R10-C2` (`CCS`)."""

    def __init__(self, base: nn.Module, variant: str, num_classes: int) -> None:
        super().__init__()
        self.base = base
        self.variant = variant
        self.num_classes = int(num_classes)
        self.ccs_spec = fedccs_variant_spec(variant)

        if self.ccs_spec["has_shared_ref_head"]:
            # Fork RNG so instantiating `private_head` consumes ZERO global random numbers (Codex Sec 5.1 line 818)!
            # `self.base.classifier` serves as the shared reference head `(G, a)` (matching Private-BN state keys 100%!),
            # while `self.private_head` serves as the private prediction head `(U_k, b_k)` initialized to `(G^0, a^0)`!
            in_dim = int(self.base.classifier.in_features)
            with torch.random.fork_rng(devices=[]):
                self.private_head: nn.Linear | None = nn.Linear(in_dim, self.num_classes, bias=True)
            with torch.no_grad():
                assert self.private_head is not None
                self.private_head.weight.copy_(self.base.classifier.weight)
                if self.base.classifier.bias is not None and self.private_head.bias is not None:
                    self.private_head.bias.copy_(self.base.classifier.bias)
        else:
            # R10-C0 (FedPer + MPCR): `self.base.classifier` IS the client-private prediction head `(U_k, b_k)`!
            self.private_head = None

    @property
    def stage1(self) -> nn.Module:
        return self.base.stage1

    @property
    def stage2(self) -> nn.Module:
        return self.base.stage2

    def get_private_classifier(self) -> nn.Linear:
        return self.private_head if self.private_head is not None else self.base.classifier

    def get_shared_ref_classifier(self) -> nn.Linear | None:
        return self.base.classifier if self.private_head is not None else None

    def forward_train_heads(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        """Single 1.0x backbone forward returning `(z_private, z_shared_ref_detached_or_None)`."""
        f = self.base.forward_features(x)
        if self.private_head is None:
            return self.base.classifier(f), None
        z_p = self.private_head(f)
        # Codex Sec 5.3 Eq 881: strict stop-gradient `z_g = G sg(f) + a` so `L_g` sends 0.0 grad to backbone `theta`!
        z_g = self.base.classifier(f.detach())
        return z_p, z_g

    def forward_eval_dual(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Inference forward returning `(z_private, z_shared_ref)` in `1.0x` single backbone pass."""
        f = self.base.forward_features(x)
        if self.private_head is None:
            z_p = self.base.classifier(f)
            return z_p, z_p
        z_p = self.private_head(f)
        z_g = self.base.classifier(f)
        return z_p, z_g

    def forward(self, x: Tensor) -> Tensor:
        """Primary deployment inference prediction `z_infer = U_k F_{theta, phi_BN}(x) + b_k` (Codex Sec 5.7 Eq 1215)."""
        f = self.base.forward_features(x)
        return self.get_private_classifier()(f)


def build_fedccs_model(num_classes: int, variant: str = "r10_c2_classwise_shrink") -> FedCCSModel:
    fedccs_variant_spec(variant)
    base = build_fedmca_model(num_classes)
    return FedCCSModel(base, variant, num_classes)


def fedccs_private_state_keys(model: FedCCSModel) -> set[str]:
    """Return all client-private state_dict keys (never uploaded to server FedAvg).

    - Always includes all `BatchNorm2d` parameters and buffers (`Private-BN`).
    - For `C1` / `C2`: `private_head.*` is client-private, while `base.classifier.*` `(G, a)` is shared
      (yielding the EXACT same uploaded/downloaded tensor manifest & byte count as `R6-00 Private-BN`!).
    - For `C0` (`FedPer + MPCR`): `base.classifier.*` `(U_k, b_k)` is client-private (identical to `R7-01 FedPer`).
    """
    priv_prefixes: set[str] = {"private_head."}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            priv_prefixes.add(f"{name}.")
    if not model.ccs_spec["has_shared_ref_head"]:
        priv_prefixes.add("base.classifier.")
    return {k for k in model.state_dict() if any(k.startswith(p) for p in priv_prefixes)}


def build_fedccs_optimizer(
    model: FedCCSModel,
    *,
    lr: float,
    optimizer_config: dict[str, object],
) -> tuple[torch.optim.Optimizer, list[nn.Parameter], list[nn.Parameter]]:
    """Build local optimizer preserving frozen `Adam`/`AdamW` settings and separating `main_params` from `shared_ref_params`.

    Ordering `main_params = backbone_bn_params + private_classifier_params` matches `C0` (`FedPer + MPCR`) tensor-for-tensor,
    so independent gradient clipping guarantees bit-exact (`0.0` ulp) main-path equivalence when shrinkage is disabled!
    """
    resolved = dict(optimizer_config)
    opt_name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)

    if model.private_head is None:
        main_params = [p for p in model.base.parameters() if p.requires_grad]
        ref_params: list[nn.Parameter] = []
    else:
        backbone_bn = [
            p for n, p in model.base.named_parameters()
            if p.requires_grad and not n.startswith("classifier.")
        ]
        priv_head_p = [p for p in model.private_head.parameters() if p.requires_grad]
        main_params = backbone_bn + priv_head_p
        ref_params = [p for p in model.base.classifier.parameters() if p.requires_grad]

    all_params = main_params + ref_params
    optimizer = create_local_optimizer(opt_name, all_params, resolved)
    return optimizer, main_params, ref_params


def train_local_fedccs(
    model: FedCCSModel,
    loader: Any,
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
    client_class_counts: Tensor | list[int],
    cfg: CCSConfig = CCSConfig(),
) -> dict[str, float]:
    """1.0x-speed single-backbone-forward local training for `R10-C0`, `R10-C1`, and `R10-C2`."""
    spec = model.ccs_spec
    has_ref = bool(spec["has_shared_ref_head"])
    shrink_mode = str(spec["shrink_mode"])
    shrink_active = bool(has_ref and shrink_mode != "none" and int(round_id) >= int(cfg.shrink_warmup_rounds) and float(cfg.rho_max) > 0.0)

    steps_per_epoch = len(loader)
    planned_round_steps = max(1, int(epochs) * int(steps_per_epoch))
    sched = compute_class_shrinkage_schedule(
        client_class_counts,
        num_steps_per_round=planned_round_steps,
        shrink_mode=shrink_mode if shrink_active else "none",
        rho_max=cfg.rho_max,
        n_ref=cfg.n_ref,
    )
    alpha_step_dev = sched["alpha_step"].to(device=device, dtype=torch.float32)
    rho_kc = sched["rho_kc"]

    # Freeze start-of-round global reference `G_ref^t = sg(G^t)` BEFORE any local updates (Codex Sec 5.5 Eq 1057)
    ref_head = model.get_shared_ref_classifier()
    priv_head = model.get_private_classifier()
    g_ref_frozen: Tensor | None = ref_head.weight.detach().clone() if ref_head is not None else None
    dist_start = centered_classifier_frobenius_distance(priv_head.weight, g_ref_frozen) if g_ref_frozen is not None else 0.0

    optimizer, main_params, ref_params = build_fedccs_optimizer(
        model, lr=lr, optimizer_config=optimizer_config
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    # Exact historical R6-02 MPCR RNG & hook controller (`25%` Stage-1, `25%` Stage-2, `50%` Clean, `max_ratio=1.25`)
    mpcr_rng = torch.Generator(device="cpu").manual_seed(
        derived_seed(global_seed, "mpcr", round_id, client_id)
    )
    mpcr_ctrl = _MPCRHookController(model.base, max_ratio=cfg.mpcr_max_ratio)
    mpcr_ctrl.rng = mpcr_rng

    model.train()
    priv_loss_sum = 0.0
    ref_loss_sum = 0.0
    visits = 0
    step_count = 0
    s1_triggers = 0
    s2_triggers = 0
    dist_last = dist_start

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

                if bsz >= 2 and float(cfg.mpcr_total_prob) > 0.0:
                    r_draw = float(torch.rand(1, generator=mpcr_rng).item())
                    if r_draw < float(cfg.mpcr_stage1_prob):
                        mpcr_ctrl.active_stage = 1
                        s1_triggers += 1
                    elif r_draw < float(cfg.mpcr_total_prob):
                        mpcr_ctrl.active_stage = 2
                        s2_triggers += 1
                    else:
                        mpcr_ctrl.active_stage = 0
                else:
                    mpcr_ctrl.active_stage = 0

                with eval_bn_for_singleton_batch(model, bsz):
                    optimizer.zero_grad(set_to_none=True)
                    z_p, z_g = model.forward_train_heads(images)
                    loss_p = criterion(z_p, labels)
                    if z_g is not None:
                        loss_g = criterion(z_g, labels)
                        loss_total = loss_p + loss_g
                    else:
                        loss_g = None
                        loss_total = loss_p

                    if not torch.isfinite(loss_total):
                        raise FloatingPointError("non-finite local loss in FedCCS")
                    loss_total.backward()

                    # Codex Sec 6.1 line 1277: clip main path independently of shared reference head!
                    gnorm_m = torch.nn.utils.clip_grad_norm_(
                        main_params, grad_clip_norm, error_if_nonfinite=True
                    )
                    if not torch.isfinite(gnorm_m):
                        raise FloatingPointError("non-finite main gradient norm in FedCCS")
                    if ref_params:
                        gnorm_r = torch.nn.utils.clip_grad_norm_(
                            ref_params, grad_clip_norm, error_if_nonfinite=True
                        )
                        if not torch.isfinite(gnorm_r):
                            raise FloatingPointError("non-finite shared-ref gradient norm in FedCCS")

                    optimizer.step()

                    if shrink_active and g_ref_frozen is not None:
                        dist_last = apply_centered_psd_classifier_shrinkage_(
                            priv_head.weight, g_ref_frozen, alpha_step_dev
                        )

                lp_val = float(loss_p.detach().item())
                lg_val = float(loss_g.detach().item()) if loss_g is not None else lp_val
                priv_loss_sum += lp_val * bsz
                ref_loss_sum += lg_val * bsz
                visits += bsz
                step_count += 1
    finally:
        mpcr_ctrl.active_stage = 0
        mpcr_ctrl.remove()
        del optimizer

    if g_ref_frozen is not None and not shrink_active:
        dist_last = centered_classifier_frobenius_distance(priv_head.weight, g_ref_frozen)

    dv = max(visits, 1)
    ds = max(step_count, 1)
    return {
        "loss": priv_loss_sum / dv,
        "private_train_loss": priv_loss_sum / dv,
        "shared_ref_train_loss": ref_loss_sum / dv,
        "mpcr_trigger_rate": float(s1_triggers + s2_triggers) / float(ds),
        "mpcr_stage1_rate": float(s1_triggers) / float(ds),
        "mpcr_stage2_rate": float(s2_triggers) / float(ds),
        "shrink_active": 1.0 if shrink_active else 0.0,
        "rho_mean": float(rho_kc.mean().item()),
        "rho_max_realized": float(rho_kc.amax().item()),
        "rho_min_realized": float(rho_kc.amin().item()),
        "head_centered_frob_start": dist_start,
        "head_centered_frob_end": dist_last,
        "total_steps": float(step_count),
        "sample_visits": float(visits),
    }


__all__ = [
    "CCSConfig",
    "FEDCCS_FROZEN_CONFIG",
    "FEDCCS_PAPER_NAMES",
    "FEDCCS_VARIANTS",
    "FedCCSModel",
    "apply_centered_psd_classifier_shrinkage_",
    "build_fedccs_model",
    "build_fedccs_optimizer",
    "centered_classifier_frobenius_distance",
    "compute_class_shrinkage_schedule",
    "fedccs_private_state_keys",
    "fedccs_variant_spec",
    "train_local_fedccs",
]
