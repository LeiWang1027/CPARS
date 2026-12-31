"""FedARC: Federated Aggregation-Aware Robustness and Calibration.

Jointly co-designed by Antigravity x Codex 6.3-Astra (Round-5 Breakthrough Architecture)
on top of the inherited <1.0M `Fed-LiteViT` (`fedavg_base_stage3`, 0.953M) backbone:

  1. Module A — Bi-Directional Aggregation-Aware Sharpness-Aware Minimization (`BA-SAM`):
     - Perturbs ONLY shared 2D+/4D convolution & linear weight kernels/matrices (strictly excluding
       client-private BN states, client-private residual heads, 1D biases, and LayerScale vectors
       `gamma_lite=1e-2` / `gamma_attn=1e-5`).
     - Reuses client k's locally stored previous-round upload `omega_k^{prev}` and the received
       sample-weighted FedAvg global state `omega^t` (0 Bytes extra upload or download!) to form
       the exact cross-client aggregation jump unit direction `v_k^t = normalize(omega^t - omega_k^{prev})`.
     - Computes norm-matched ascent perturbation (`||delta*||_2 == rho = 0.05` always):
         `d = (1 - beta) * g_hat + beta * sign_ge0(<g_hat, v_k^t>) * v_k^t`, `delta* = rho * d / ||d||_2`
       which simultaneously flattens local isotropic sharpness (`H_k g_hat`) AND cross-client
       FedAvg directional curvature (`H_k v_k^t`) without shrinking adaptation steps.
     - Freezes BatchNorm running statistics (`track_running_stats=False`) AND aligns `DropPath` RNG
       masks on Pass 2 so `rho=0, eta=0` reproduces 1-pass `Private-BN` bit-for-bit.

  2. Module B — Prior-Decoupled Bounded Residual Classifier (`PDRC`):
     - Label-Smoothing-Aware Local Prior Calibration (`0 Bytes` comm):
         `pi_tilde_{k,c} = (1 - eps_ls) * pi_hat_{k,c} + eps_ls / C`,
         `b_{k,c} = log(pi_tilde_{k,c}) - mean_j log(pi_tilde_{k,j})`
       Added during training (`z_train = W_g f + tau_train * b_k`, `tau_train=1.0`) so shared `W_g`
       and backbone features `f` learn a prior-free representation across 49.5:1 skewed hospitals.
     - Post-Aggregation Frobenius-Bounded Residual Head (`R_k in R^{C x 192}`, no bias, `||R_k||_F <= 0.50`,
       `stop_gradient=True`, fitted in 25 deterministic full-batch projected-gradient steps on cached
       post-aggregation 192-d `TRAIN` features):
         `z_final(x) = W_g f(x) + tau_infer * b_k + s_k * R_k * normalize(f(x))`
       with parameter-free degrees-of-freedom shrinkage `s_k = n_k / (n_k + 32 * C)`.

  3. Module C — Mean-Preserving Style Perturbation (`MSP`, training-only, 0 params, 0 inference cost):
     - Jointly shares Pass 1 & Pass 2 with `BA-SAM` at Stage-1 and Stage-2 outputs:
         `h_tilde_{i,c} = mu_{i,c} + exp(a_i^{(l)}) * (h_{i,c} - mu_{i,c})`, `||(a_i^{(1)}, a_i^{(2)})||_2 <= eta = 0.05`
       Strictly preserves per-channel spatial means (protecting medical lesion pigment hue) and
       inter-channel standard-deviation ratios while hardening against ~5% contrast shifts.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dcrcng.models.blocks import ConvGNReLU, LeanSHSA, LiteConv, SqueezeExcitation, group_norm
from dcrcng.models.dcrcng import DCRCNGNetTiny
from dcrcng.models.registry import REGISTRY, create_model
from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed

from models_exp import _replace_gn_with_bn


FEDARC_VARIANTS: tuple[str, ...] = (
    "r0_private_bn",         # R0: Inherited 0.953M Fed-LiteViT + Private-BN (1-pass reference)
    "r8_ordinary_sam",       # R8: Private-BN + Ordinary Shared-Only SAM (rho=0.05, beta=0.0)
    "r1_basam_only",         # R1: Private-BN + Bi-Directional Aggregation-Aware SAM (rho=0.05, beta=0.30)
    "r2_pdrc_only",          # R2: Private-BN + Prior-Decoupled Bounded Residual Classifier (1-pass)
    "r3_msp_only",           # R3: Private-BN + Mean-Preserving Style Perturbation Only (eta=0.05)
    "r4_fedarc_core",        # R4: FedARC-Core (Private-BN + BA-SAM + PDRC) [Primary Candidate #1]
    "r5_basam_msp",          # R5: Private-BN + BA-SAM + MSP
    "r6_pdrc_msp",           # R6: Private-BN + PDRC + MSP
    "r7_fedarc_full",        # R7: FedARC-Full (Private-BN + BA-SAM + PDRC + MSP) [Primary Candidate #2]
    "r9_ordsam_pdrc_msp",    # R9: Private-BN + Ordinary SAM + PDRC + MSP (isolates BA-SAM vs SAM in Full)
)

FEDARC_PAPER_NAMES: dict[str, str] = {
    "r0_private_bn": "R0: Private-BN (0.953M Fed-LiteViT Reference)",
    "r8_ordinary_sam": "R8: Private-BN + Ordinary Shared-Only SAM (rho=0.05)",
    "r1_basam_only": "R1: Private-BN + BA-SAM Only (Aggregation-Aware Flatness)",
    "r2_pdrc_only": "R2: Private-BN + PDRC Only (Smoothed-Prior + Bounded Residual)",
    "r3_msp_only": "R3: Private-BN + MSP Only (Mean-Preserving Style Perturbation)",
    "r4_fedarc_core": "R4: FedARC-Core (Private-BN + BA-SAM + PDRC)",
    "r5_basam_msp": "R5: Private-BN + BA-SAM + MSP",
    "r6_pdrc_msp": "R6: Private-BN + PDRC + MSP",
    "r7_fedarc_full": "R7: FedARC-Full (Private-BN + BA-SAM + PDRC + MSP)",
    "r9_ordsam_pdrc_msp": "R9: Private-BN + Ordinary SAM + PDRC + MSP",
}

FEDARC_FROZEN_DEFAULTS: dict[str, float | int] = {
    "sam_rho": 0.05,
    "basam_beta": 0.30,
    "msp_eta": 0.05,
    "tau_train": 1.0,
    "tau_infer": 0.50,
    "residual_radius": 0.50,
    "residual_l2": 0.05,
    "residual_fit_steps": 25,
    "residual_fit_lr": 1.0,
    "shrinkage_per_class": 32.0,
}


def variant_flags(variant: str) -> dict[str, bool]:
    if variant not in FEDARC_VARIANTS:
        raise ValueError(f"Unknown FedARC variant: {variant}")
    return {
        "use_sam": variant in {
            "r8_ordinary_sam",
            "r1_basam_only",
            "r4_fedarc_core",
            "r5_basam_msp",
            "r7_fedarc_full",
            "r9_ordsam_pdrc_msp",
        },
        "use_agg_dir": variant in {
            "r1_basam_only",
            "r4_fedarc_core",
            "r5_basam_msp",
            "r7_fedarc_full",
        },
        "use_pdrc": variant in {
            "r2_pdrc_only",
            "r4_fedarc_core",
            "r6_pdrc_msp",
            "r7_fedarc_full",
            "r9_ordsam_pdrc_msp",
        },
        "use_msp": variant in {
            "r3_msp_only",
            "r5_basam_msp",
            "r6_pdrc_msp",
            "r7_fedarc_full",
            "r9_ordsam_pdrc_msp",
        },
    }


class _LocalFedLiteViTFallback(nn.Module):
    """Exact replica of remote `FedAvgBaseNetTiny` for local environments where REGISTRY lacks `fedavg_base_stage3`."""

    widths = (24, 48, 96, 192)
    depths = (2, 2, 6, 2)

    def __init__(
        self,
        num_classes: int,
        *,
        expansion: float = 2.5,
        drop_path_rate: float = 0.15,
        gamma_lite_init: float = 0.01,
        max_gn_groups: int = 8,
        gamma_attention_init: float = 1e-5,
    ) -> None:
        super().__init__()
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
        self.apply(DCRCNGNetTiny._initialize)
        for m in self.modules():
            if isinstance(m, LiteConv):
                nn.init.constant_(m.gamma_lite, self.gamma_lite_init)
            elif isinstance(m, LeanSHSA):
                nn.init.constant_(m.gamma_attn, self.gamma_attention_init)

    def forward_features(self, x: Tensor) -> Tensor:
        x = self.stage1(self.stem(x))
        x = self.stage2(self.down1(x))
        x = self.lean_shsa(self.stage3(self.down2(x)))
        x = self.se(self.stage4(self.down3(x)))
        return self.final_norm(x).mean((2, 3))

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.forward_features(x))


def build_fedarc_model(num_classes: int, variant: str = "r4_fedarc_core") -> nn.Module:
    """Build the inherited 0.953M Fed-LiteViT + Private-BN model (identical state_dict to `ours_private_bn`)."""
    if variant not in FEDARC_VARIANTS:
        raise ValueError(f"Unknown FedARC variant: {variant}")
    if "fedavg_base_stage3" in REGISTRY:
        model = create_model(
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
    else:
        model = _LocalFedLiteViTFallback(
            num_classes=num_classes,
            expansion=2.5,
            drop_path_rate=0.15,
            gamma_lite_init=0.01,
            max_gn_groups=8,
            gamma_attention_init=1e-5,
        )
    _replace_gn_with_bn(model)
    return model


def fedarc_private_state_keys(model: nn.Module) -> set[str]:
    """Return all client-private BatchNorm2d state_dict keys (exact byte parity with `Private-BN`)."""
    prefixes = {
        f"{name}."
        for name, mod in model.named_modules()
        if isinstance(mod, nn.modules.batchnorm._BatchNorm)
    }
    return {k for k in model.state_dict() if any(k.startswith(p) for p in prefixes)}


def shared_matrix_named_params(model: nn.Module, priv_keys: set[str]) -> list[tuple[str, nn.Parameter]]:
    """Return shared Conv2d/Linear weight matrices/kernels for SAM perturbation.

    Strictly excludes:
      - All client-private parameters (`priv_keys`, e.g., BatchNorm2d weight/bias)
      - All 1D biases (`*.bias`)
      - All LayerScale channel-gain parameters (`gamma_lite=0.01`, `gamma_attn=1e-5`) whose dummy singleton
        dimensions `(C,1,1)` or `(1,C,1,1)` would otherwise suffer massive relative perturbation blow-up.
    """
    eligible_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w_name = f"{mod_name}.weight" if mod_name else "weight"
            if w_name not in priv_keys:
                eligible_names.add(w_name)

    out: list[tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if name in eligible_names and p.requires_grad:
            # Verify genuine multi-dimensional matrix/kernel (at least 2 non-singleton dims, or out/in matrix)
            assert p.ndim >= 2 and name not in priv_keys
            out.append((name, p))
    return out


def total_fedarc_trainable_params(model: nn.Module, variant: str) -> int:
    """Count all trainable parameters INCLUDING the client-private residual head `R_k` (C x 192) when PDRC is active."""
    base_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if variant_flags(variant)["use_pdrc"]:
        num_classes = int(model.classifier.out_features)
        feat_dim = int(model.classifier.in_features)
        base_p += num_classes * feat_dim
    return base_p


@contextmanager
def freeze_bn_running_stats(model: nn.Module) -> Iterator[None]:
    """Freeze BN `running_mean`, `running_var`, and `num_batches_tracked` during SAM Pass 2 while keeping batch stats."""
    saved: list[tuple[nn.modules.batchnorm._BatchNorm, bool]] = []
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            saved.append((mod, mod.track_running_stats))
            mod.track_running_stats = False
    try:
        yield
    finally:
        for mod, old_flag in saved:
            mod.track_running_stats = old_flag


@contextmanager
def eval_bn_for_singleton_batch(model: nn.Module, batch_size: int) -> Iterator[None]:
    """Guard against rare `batch_size == 1` tail batches where BatchNorm2d in train mode would raise ValueError."""
    if batch_size > 1:
        yield
        return
    saved: list[tuple[nn.modules.batchnorm._BatchNorm, bool]] = []
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            saved.append((mod, mod.training))
            mod.eval()
    try:
        yield
    finally:
        for mod, was_training in saved:
            mod.train(was_training)


def mean_preserving_style_perturb(x: Tensor, a_col: Tensor | None) -> Tensor:
    """Channel-mean-preserving and inter-channel-std-ratio-preserving spatial contrast perturbation (`MSP`)."""
    if a_col is None:
        return x
    mu = x.mean(dim=(2, 3), keepdim=True)
    scale = a_col.view(-1, 1, 1, 1).exp().to(dtype=x.dtype)
    return mu + scale * (x - mu)


class _MSPHookController:
    """Zero-parameter forward-hook controller attaching MSP to `model.stage1` and `model.stage2`."""

    def __init__(self, model: nn.Module) -> None:
        self.a: Tensor | None = None
        self._handles = [
            model.stage1.register_forward_hook(self._hook_stage1),
            model.stage2.register_forward_hook(self._hook_stage2),
        ]

    def _hook_stage1(self, _mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> Tensor:
        if self.a is None:
            return out
        return mean_preserving_style_perturb(out, self.a[:, 0])

    def _hook_stage2(self, _mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> Tensor:
        if self.a is None:
            return out
        return mean_preserving_style_perturb(out, self.a[:, 1])

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.no_grad()
def compute_unit_aggregation_jump(
    current_shared: Mapping[str, Tensor],
    prev_client_uploaded: Mapping[str, Tensor] | None,
    matrix_names: Iterable[str],
    *,
    device: torch.device,
    eps: float = 1e-12,
) -> dict[str, Tensor] | None:
    """Compute client k's unit cross-client FedAvg jump `v_k^t = normalize(omega^t - omega_k^{prev})` (0 Bytes comm)."""
    if prev_client_uploaded is None:
        return None
    diffs: dict[str, Tensor] = {}
    sq_sum = 0.0
    for name in matrix_names:
        if name in current_shared and name in prev_client_uploaded:
            d = (
                current_shared[name].detach().to(device=device, dtype=torch.float32)
                - prev_client_uploaded[name].detach().to(device=device, dtype=torch.float32)
            )
            sq_sum += float(d.square().sum().item())
            diffs[name] = d
    norm = sq_sum ** 0.5
    if norm <= eps or not diffs:
        return None
    inv = 1.0 / norm
    return {name: d.mul_(inv) for name, d in diffs.items()}


@torch.no_grad()
def build_basam_perturbation(
    shared_params: list[tuple[str, nn.Parameter]],
    agg_unit_dir: Mapping[str, Tensor] | None,
    *,
    rho: float = 0.05,
    beta: float = 0.30,
    eps: float = 1e-12,
) -> tuple[dict[str, Tensor], dict[str, float]]:
    """Compute norm-matched (`||delta*||_2 == rho`) Ordinary SAM (`beta=0`) or BA-SAM (`beta>0`) perturbation."""
    if rho <= 0.0:
        return {}, {"grad_norm": 0.0, "pert_norm": 0.0, "agg_grad_abs_cos": 0.0}

    grads: list[tuple[str, Tensor]] = []
    g_sq = 0.0
    for name, p in shared_params:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        g_sq += float(g.square().sum().item())
        grads.append((name, g))

    g_norm = g_sq ** 0.5
    if g_norm <= eps or not grads:
        return {}, {"grad_norm": g_norm, "pert_norm": 0.0, "agg_grad_abs_cos": 0.0}

    inv_g = 1.0 / g_norm
    use_dir = (beta > 0.0) and (agg_unit_dir is not None)

    if not use_dir:
        scale = float(rho) * inv_g
        delta = {name: g * scale for name, g in grads}
        return delta, {"grad_norm": g_norm, "pert_norm": float(rho), "agg_grad_abs_cos": 0.0}

    assert agg_unit_dir is not None
    dot = 0.0
    for name, g in grads:
        v = agg_unit_dir.get(name)
        if v is not None:
            dot += float((g * v).sum().item()) * inv_g
    orient = 1.0 if dot >= 0.0 else -1.0
    abs_cos = abs(dot)

    w_g = (1.0 - float(beta)) * inv_g
    w_v = float(beta) * orient

    comb: dict[str, Tensor] = {}
    comb_sq = 0.0
    for name, g in grads:
        v = agg_unit_dir.get(name)
        d = (g * w_g + v * w_v) if v is not None else (g * w_g)
        comb_sq += float(d.square().sum().item())
        comb[name] = d

    comb_norm = comb_sq ** 0.5
    scale = float(rho) / (comb_norm + eps)
    delta = {name: d.mul_(scale) for name, d in comb.items()}
    pert_norm = float(rho) * comb_norm / (comb_norm + eps)
    return delta, {"grad_norm": g_norm, "pert_norm": pert_norm, "agg_grad_abs_cos": abs_cos}


def extract_client_class_counts(loader: Any, num_classes: int) -> Tensor:
    """Count client local TRAIN class frequencies from `loader.dataset` without extra image decoding when possible."""
    counts = torch.zeros(num_classes, dtype=torch.long)
    ds = getattr(loader, "dataset", None)
    rows = getattr(ds, "rows", None)
    if isinstance(rows, list) and rows and isinstance(rows[0], Mapping) and "label" in rows[0]:
        for r in rows:
            y = int(r["label"])
            if 0 <= y < num_classes:
                counts[y] += 1
        return counts

    tensors = getattr(ds, "tensors", None)
    if isinstance(tensors, tuple) and len(tensors) >= 2:
        labels = tensors[1].detach().cpu().long().view(-1)
        for c in range(num_classes):
            counts[c] = int((labels == c).sum().item())
        return counts

    for _, labels in loader:
        y_cpu = labels.detach().cpu().long().view(-1)
        for c in range(num_classes):
            counts[c] += int((y_cpu == c).sum().item())
    return counts


def compute_smoothed_prior_bias(
    class_counts: Tensor,
    *,
    label_smoothing: float = 0.2,
) -> Tensor:
    """Compute zero-mean label-smoothing-aware log-prior `b_k` (`b_k == 0` identically under uniform counts)."""
    counts = class_counts.to(torch.float64)
    total = float(counts.sum().item())
    num_classes = int(counts.numel())
    if total <= 0.0 or num_classes <= 0:
        return torch.zeros(max(num_classes, 1), dtype=torch.float32)
    pi_hat = counts / total
    eps = float(label_smoothing)
    pi_tilde = (1.0 - eps) * pi_hat + (eps / float(num_classes))
    log_pi = torch.log(pi_tilde.clamp_min(1e-12))
    centered = log_pi - log_pi.mean()
    return centered.to(torch.float32)


def compute_residual_shrinkage(
    n_samples: int,
    num_classes: int,
    *,
    per_class_kappa: float = float(FEDARC_FROZEN_DEFAULTS["shrinkage_per_class"]),
) -> float:
    """Parameter-free degrees-of-freedom shrinkage `s_k = n_k / (n_k + kappa * C)`."""
    if n_samples <= 0 or num_classes <= 0:
        return 0.0
    return float(n_samples) / (float(n_samples) + float(per_class_kappa) * float(num_classes))


@torch.no_grad()
def project_frobenius_ball_(weight: Tensor, radius: float = 0.50, eps: float = 1e-12) -> float:
    """In-place Frobenius-ball projection `||R_k||_F <= radius`; returns post-projection Frobenius norm."""
    norm = float(weight.float().norm().item())
    if norm > radius:
        weight.mul_(float(radius) / (norm + eps))
        return float(weight.float().norm().item())
    return norm


def fit_post_aggregation_residual_head(
    features: Tensor,
    base_logits: Tensor,
    labels: Tensor,
    *,
    num_classes: int,
    prior_bias: Tensor,
    tau_infer: float = float(FEDARC_FROZEN_DEFAULTS["tau_infer"]),
    label_smoothing: float = 0.2,
    radius: float = float(FEDARC_FROZEN_DEFAULTS["residual_radius"]),
    l2_reg: float = float(FEDARC_FROZEN_DEFAULTS["residual_l2"]),
    steps: int = int(FEDARC_FROZEN_DEFAULTS["residual_fit_steps"]),
    lr: float = float(FEDARC_FROZEN_DEFAULTS["residual_fit_lr"]),
) -> tuple[Tensor, dict[str, float]]:
    """Fit bounded zero-initialized residual classifier `R_k in R^{C x D}` on frozen post-aggregation features.

    Guarantees:
      - `features` and `base_logits` are detached (`stop_gradient=True`; zero gradient enters shared backbone).
      - `||R_k||_F <= radius` after every step (`||R_k * f_norm||_2 <= radius` per sample).
    """
    feat_det = features.detach().float()
    f_norm = F.normalize(feat_det, p=2.0, dim=1, eps=1e-12)
    z_fixed = base_logits.detach().float() + float(tau_infer) * prior_bias.detach().to(
        device=feat_det.device, dtype=torch.float32
    ).unsqueeze(0)
    y_det = labels.detach().long()

    feat_dim = int(f_norm.size(1))
    r_weight = torch.zeros((num_classes, feat_dim), device=feat_det.device, dtype=torch.float32, requires_grad=True)

    if feat_det.size(0) == 0 or steps <= 0 or radius <= 0.0:
        return r_weight.detach(), {"rk_fro_norm": 0.0, "rk_loss_init": 0.0, "rk_loss_final": 0.0}

    with torch.enable_grad():
        init_loss = float(F.cross_entropy(z_fixed, y_det, label_smoothing=label_smoothing).item())
        final_loss = init_loss
        for _ in range(steps):
            if r_weight.grad is not None:
                r_weight.grad.zero_()
            logits = z_fixed + f_norm @ r_weight.t()
            ce = F.cross_entropy(logits, y_det, label_smoothing=label_smoothing)
            reg = 0.5 * float(l2_reg) * r_weight.square().sum()
            loss = ce + reg
            loss.backward()
            assert r_weight.grad is not None
            with torch.no_grad():
                r_weight.sub_(float(lr) * r_weight.grad)
                project_frobenius_ball_(r_weight, radius=radius)
            final_loss = float(ce.detach().item())

    fro = float(r_weight.detach().norm().item())
    return r_weight.detach(), {
        "rk_fro_norm": fro,
        "rk_loss_init": init_loss,
        "rk_loss_final": final_loss,
    }


def train_local_fedarc(
    model: nn.Module,
    loader: Any,
    *,
    variant: str,
    priv_keys: set[str],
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
    current_shared: Mapping[str, Tensor] | None = None,
    prev_client_uploaded: Mapping[str, Tensor] | None = None,
    prior_bias: Tensor | None = None,
    sam_rho: float = float(FEDARC_FROZEN_DEFAULTS["sam_rho"]),
    basam_beta: float = float(FEDARC_FROZEN_DEFAULTS["basam_beta"]),
    msp_eta: float = float(FEDARC_FROZEN_DEFAULTS["msp_eta"]),
    tau_train: float = float(FEDARC_FROZEN_DEFAULTS["tau_train"]),
) -> dict[str, float]:
    """Unified local training loop for all `FedARC` variants (`R0`..`R9`)."""
    flags = variant_flags(variant)
    use_sam = flags["use_sam"]
    use_agg_dir = flags["use_agg_dir"]
    use_pdrc = flags["use_pdrc"]
    use_msp = flags["use_msp"]
    two_pass = use_sam or use_msp

    resolved = dict(optimizer_config)
    opt_name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = create_local_optimizer(opt_name, trainable_params, resolved)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    shared_mat_params = shared_matrix_named_params(model, priv_keys)
    shared_mat_names = [n for n, _ in shared_mat_params]

    agg_unit_dir: dict[str, Tensor] | None = None
    if use_sam and use_agg_dir and current_shared is not None and prev_client_uploaded is not None:
        agg_unit_dir = compute_unit_aggregation_jump(
            current_shared, prev_client_uploaded, shared_mat_names, device=device
        )

    b_train_dev: Tensor | None = None
    if use_pdrc:
        if prior_bias is None:
            counts = extract_client_class_counts(loader, num_classes)
            prior_bias = compute_smoothed_prior_bias(counts, label_smoothing=label_smoothing)
        b_train_dev = (float(tau_train) * prior_bias).to(device=device, dtype=torch.float32).unsqueeze(0)

    msp_ctrl = _MSPHookController(model) if use_msp else None

    model.train()
    clean_loss_sum = 0.0
    adv_loss_sum = 0.0
    pert_norm_sum = 0.0
    agg_cos_sum = 0.0
    style_norm_sum = 0.0
    step_count = 0
    visits = 0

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

                with eval_bn_for_singleton_batch(model, bsz):
                    optimizer.zero_grad(set_to_none=True)

                    if not two_pass:
                        logits = model(images)
                        if b_train_dev is not None:
                            logits = logits + b_train_dev
                        loss = criterion(logits, labels)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("non-finite 1-pass local loss")
                        loss.backward()
                        gnorm = torch.nn.utils.clip_grad_norm_(
                            trainable_params, grad_clip_norm, error_if_nonfinite=True
                        )
                        if not torch.isfinite(gnorm):
                            raise FloatingPointError("non-finite gradient norm")
                        optimizer.step()
                        l_val = float(loss.detach().item())
                        clean_loss_sum += l_val * bsz
                        adv_loss_sum += l_val * bsz
                        visits += bsz
                        step_count += 1
                        continue

                    # Capture exact RNG state before Pass 1 so Pass 2 reuses bit-identical DropPath masks!
                    cpu_rng = torch.get_rng_state()
                    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

                    a_var: Tensor | None = None
                    if msp_ctrl is not None:
                        a_var = torch.zeros((bsz, 2), device=device, dtype=torch.float32, requires_grad=True)
                        msp_ctrl.a = a_var

                    logits_clean = model(images)
                    if b_train_dev is not None:
                        logits_clean = logits_clean + b_train_dev
                    loss_clean = criterion(logits_clean, labels)
                    if not torch.isfinite(loss_clean):
                        raise FloatingPointError("non-finite Pass-1 clean loss")
                    loss_clean.backward()

                    # Build shared-weight perturbation (if SAM/BA-SAM enabled)
                    eff_beta = float(basam_beta) if use_agg_dir else 0.0
                    delta, sam_tele = (
                        build_basam_perturbation(
                            shared_mat_params, agg_unit_dir, rho=float(sam_rho), beta=eff_beta
                        )
                        if use_sam
                        else ({}, {"grad_norm": 0.0, "pert_norm": 0.0, "agg_grad_abs_cos": 0.0})
                    )

                    # Build per-sample Stage-1/2 style contrast perturbation (if MSP enabled)
                    a_star: Tensor | None = None
                    s_norm_val = 0.0
                    if msp_ctrl is not None and a_var is not None and a_var.grad is not None and msp_eta > 0.0:
                        a_g = a_var.grad.detach()
                        a_star = float(msp_eta) * F.normalize(a_g, p=2.0, dim=1, eps=1e-12)
                        s_norm_val = float(a_star.norm(dim=1).mean().item())

                    backup: dict[str, Tensor] = {}
                    try:
                        if delta:
                            with torch.no_grad():
                                for name, p in shared_mat_params:
                                    if name in delta:
                                        backup[name] = p.detach().clone()
                                        p.add_(delta[name].to(dtype=p.dtype))

                        optimizer.zero_grad(set_to_none=True)
                        if msp_ctrl is not None:
                            msp_ctrl.a = a_star

                        # Restore RNG state so DropPath masks match Pass 1 bit-for-bit, and freeze BN running stats!
                        torch.set_rng_state(cpu_rng)
                        if cuda_rng is not None:
                            torch.cuda.set_rng_state(cuda_rng, device)

                        with freeze_bn_running_stats(model):
                            logits_adv = model(images)
                            if b_train_dev is not None:
                                logits_adv = logits_adv + b_train_dev
                            loss_adv = criterion(logits_adv, labels)
                            if not torch.isfinite(loss_adv):
                                raise FloatingPointError("non-finite Pass-2 perturbed loss")
                            loss_adv.backward()
                    finally:
                        if msp_ctrl is not None:
                            msp_ctrl.a = None
                        if backup:
                            with torch.no_grad():
                                for name, p in shared_mat_params:
                                    if name in backup:
                                        p.copy_(backup[name])

                    gnorm = torch.nn.utils.clip_grad_norm_(
                        trainable_params, grad_clip_norm, error_if_nonfinite=True
                    )
                    if not torch.isfinite(gnorm):
                        raise FloatingPointError("non-finite Pass-2 gradient norm")
                    optimizer.step()

                    clean_loss_sum += float(loss_clean.detach().item()) * bsz
                    adv_loss_sum += float(loss_adv.detach().item()) * bsz
                    pert_norm_sum += float(sam_tele["pert_norm"])
                    agg_cos_sum += float(sam_tele["agg_grad_abs_cos"])
                    style_norm_sum += s_norm_val
                    visits += bsz
                    step_count += 1
    finally:
        if msp_ctrl is not None:
            msp_ctrl.remove()
        del optimizer

    denom_v = max(visits, 1)
    denom_s = max(step_count, 1)
    return {
        "loss": clean_loss_sum / denom_v,
        "adv_loss": adv_loss_sum / denom_v,
        "sharpness_gap": (adv_loss_sum - clean_loss_sum) / denom_v,
        "pert_norm_mean": pert_norm_sum / denom_s,
        "agg_grad_abs_cos_mean": agg_cos_sum / denom_s,
        "style_norm_mean": style_norm_sum / denom_s,
        "agg_dir_active": 1.0 if agg_unit_dir is not None else 0.0,
        "sample_visits": float(visits),
    }


@torch.no_grad()
def measure_aggregation_loss_barrier(
    model: nn.Module,
    all_keys: list[str],
    local_shared_by_client: Mapping[str, Mapping[str, Tensor]],
    aggregated_shared: Mapping[str, Tensor],
    private_by_client: Mapping[str, Mapping[str, Tensor]],
    probe_loaders: Mapping[str, Any],
    counts: Mapping[str, int],
    prior_by_client: Mapping[str, Tensor] | None,
    *,
    use_prior_in_loss: bool,
    label_smoothing: float,
    device: torch.device,
) -> dict[str, Any]:
    """Measure Codex Section-3.3 cross-client FedAvg aggregation barrier `B_agg^t` on fixed TRAIN probe subsets.

    Evaluates `L_k(omega_k^{t+1}, phi_k)`, midpoint `L_k(0.5*omega_k + 0.5*omega^{t+1}, phi_k)`, and
    `L_k(omega^{t+1}, phi_k)` with client k's identical private BN state `phi_k` in `eval()` mode.
    """
    criterion = nn.CrossEntropyLoss(reduction="sum", label_smoothing=label_smoothing)
    total_w = float(sum(counts.values()))
    weighted_pos_barrier = 0.0
    weighted_raw_delta = 0.0
    weighted_mid_barrier = 0.0
    per_client_delta: dict[str, float] = {}

    def _eval_probe_loss(shared_sd: Mapping[str, Tensor], priv_sd: Mapping[str, Tensor], loader: Any, b_k: Tensor | None) -> float:
        model.load_state_dict(
            OrderedDict((k, priv_sd[k] if k in priv_sd else shared_sd[k]) for k in all_keys),
            strict=True,
        )
        model.eval()
        loss_sum = 0.0
        n_sum = 0
        b_dev = b_k.to(device=device, dtype=torch.float32).unsqueeze(0) if b_k is not None else None
        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            logits = model(images)
            if b_dev is not None:
                logits = logits + b_dev
            loss_sum += float(criterion(logits, labels).item())
            n_sum += int(labels.numel())
        return loss_sum / max(n_sum, 1)

    for client, p_loader in sorted(probe_loaders.items()):
        loc_s = local_shared_by_client[client]
        priv_s = private_by_client[client]
        b_k = prior_by_client[client] if (use_prior_in_loss and prior_by_client is not None) else None

        l_pre = _eval_probe_loss(loc_s, priv_s, p_loader, b_k)
        l_post = _eval_probe_loss(aggregated_shared, priv_s, p_loader, b_k)
        mid_s = OrderedDict(
            (
                k,
                (0.5 * loc_s[k].float() + 0.5 * aggregated_shared[k].float()).to(dtype=aggregated_shared[k].dtype)
                if loc_s[k].is_floating_point()
                else aggregated_shared[k],
            )
            for k in aggregated_shared
        )
        l_mid = _eval_probe_loss(mid_s, priv_s, p_loader, b_k)

        delta = l_post - l_pre
        mid_delta = l_mid - l_pre
        w = float(counts[client]) / max(total_w, 1.0)
        weighted_raw_delta += w * delta
        weighted_pos_barrier += w * max(0.0, delta)
        weighted_mid_barrier += w * max(0.0, mid_delta)
        per_client_delta[client] = delta

    pos_vals = [max(0.0, v) for v in per_client_delta.values()]
    return {
        "b_agg_weighted": weighted_pos_barrier,
        "b_agg_macro": sum(pos_vals) / max(len(pos_vals), 1),
        "b_agg_midpoint_weighted": weighted_mid_barrier,
        "delta_agg_weighted_signed": weighted_raw_delta,
        "per_client_delta_agg": per_client_delta,
    }
