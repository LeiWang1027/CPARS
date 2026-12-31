"""FedS^3A: Federated Shared-Specific Semantic Adaptation.

Co-designed by Antigravity x Codex 6.3-Astra (Round-7 Structural Subspace Decoupling)
on top of the inherited <1.0M `Fed-LiteViT` (`fedavg_base_stage3`, 0.953M) backbone:

  1. Forked High-Level Spatial Nonlinear Low-Rank Adapters (`Stage-4` post-block1 & post-block2):
     - Reuses shared `Stem -> Stage-1 -> Stage-2 (w/ MPCR) -> Stage-3 + SHSA -> Down-3 -> Stage-4 LiteConv-1`
       in a single forward computation (`< 12%` extra MACs).
     - Forks into:
       * Generic Stream (`z_g`): unperturbed `LiteConv-2 -> Shared SE -> Final Private-BN -> GAP -> Shared W_g`.
       * Personalized Stream (`z_p`): `h1 + A_{k,1}(h1) -> Shared-Weight LiteConv-2 (w/ dedicated private BN
         running-stat buffers & paired DropPath mask) + A_{k,2}(...) -> Shared SE -> Final Private-BN (dedicated
         running stats) -> GAP -> stopgrad(W_g) f_p (+ optional b_k)`.
     - Each `A_{k,j}` is a bias-free `1x1 Conv(192->16) -> SiLU -> 1x1 Conv(16->192)` (`6,144` params each;
       `12,288` total; `Up` initialized to zeros so Round-0 start strictly equals `Private-BN`; never uploaded).
     - Total trainable parameters = `965,458` at `C=10` and `976,073 < 1,000,000` even at `C=65` (`Office-Home`).

  2. Single-Backward Dual-Objective Gradient Routing (`L_g + L_p`):
     - `L_g = CE_LS(z_g, y)` trains shared backbone (`1.0x`) and shared classifier `W_g` (`1.0x`) without
       prior-compensation pollution or co-adaptation gradient starvation.
     - `L_p = CE_LS(z_p, y)` trains client-private adapters (`1.0x`), sends `0.0x` gradient to `W_g`, and
       routes a controlled `alpha = 0.25x` gradient to shared backbone & shared/private-BN affine weights
       in a SINGLE `.backward()` pass via parameter-reference & fork-point `grad_scale` (zero double-scaling!).

  3. Sample-Size-Aware Bounded Personalized Logit Residual (`Anti-Overfitting Guarantee`):
     - `d_bar = center(z_p_raw - stopgrad(z_g))`
     - `z_p = stopgrad(z_g) + s_k * B * tanh(d_bar / B)` with `s_k = sqrt(n_k / (n_k + 512))`, `B = 1.0`,
       provably bounding pairwise logit shifts to `<= 2 * s_k * B` (`0.835` on `DSLR n=108` vs `1.77` on `Infograph`).
"""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dcrcng.models.blocks import LiteConv
from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed

from fedarc import eval_bn_for_singleton_batch
from fedmca import FEDMCA_FROZEN_CONFIG, _MPCRHookController, build_fedmca_model
from fedted2_v2 import TEDIBDCNorm2dV2, _make_ted_ibdc_v2
from models_exp import _replace_gn_with_bn


FEDS3A_VARIANTS: tuple[str, ...] = (
    "r7_00_private_bn",     # Matched 1x Private-BN anchor (for datasets needing same-runner anchor e.g. OC10)
    "r7_00m_mpcr_only",     # Matched 1x Private-BN + MPCR anchor (R6-02 equivalent)
    "r7_01_fedper",         # R7-01: FedPer-style (Private-BN + Full Client-Private Linear Head, MPCR=OFF)
    "r7_02_dual_head",      # R7-02: Dual-Head (MPCR=ON + Private Linear Residual dW,db + alpha=0.25 + Bound, No Adapters)
    "r7_03_s3a_only",       # R7-03: S^3A Only (MPCR=OFF + Stage-4 Dual Adapters r=16 + alpha=0.25 + Bound)
    "r7_04_feds3a_core",    # R7-04: FedS^3A-Core [PRIMARY] (MPCR=ON + Stage-4 Dual Adapters r=16 + alpha=0.25 + Bound)
    "r7_05_detached",       # R7-05: FedS^3A-Detached (R7-04 with alpha=0.0 backbone gradient isolation)
    "r7_06_bias",           # R7-06: FedS^3A-Bias (R7-04 + zero-init private class bias b_k in R^C)
    "r7_07_s3a_ted",        # R7-07: S^3A + Stage-3 Private TED-IBDC (MPCR=OFF, targeted Camelyon17 structural test)
)

FEDS3A_PAPER_NAMES: dict[str, str] = {
    "r7_00_private_bn": "R6-00: Private-BN (Matched 1x Anchor)",
    "r7_00m_mpcr_only": "R6-02: Private-BN + MPCR Only (Matched Anchor)",
    "r7_01_fedper": "R7-01: FedPer-Style (Private-BN + Full Private Classifier)",
    "r7_02_dual_head": "R7-02: Dual-Head Residual (MPCR + Bounded Private Linear Residual)",
    "r7_03_s3a_only": "R7-03: S³A Only (Stage-4 Private Low-Rank Adapters, w/o MPCR)",
    "r7_04_feds3a_core": "R7-04: FedS³A-Core (MPCR + Stage-4 Dual Low-Rank Adapters + Controlled Co-Training)",
    "r7_05_detached": "R7-05: FedS³A-Detached (alpha=0.0 Backbone Gradient Isolation)",
    "r7_06_bias": "R7-06: FedS³A-Bias (FedS³A-Core + Private Class Bias b_k)",
    "r7_07_s3a_ted": "R7-07: S³A + Stage-3 Private TED-IBDC (w/o MPCR)",
}

FEDS3A_FROZEN_CONFIG: dict[str, float | int] = {
    "adapter_rank": 16,
    "backbone_grad_alpha": 0.25,
    "sample_ref_n": 512.0,
    "logit_bound_b": 1.0,
    "mpcr_total_prob": float(FEDMCA_FROZEN_CONFIG["mpcr_total_prob"]),
    "mpcr_stage1_prob": float(FEDMCA_FROZEN_CONFIG["mpcr_stage1_prob"]),
    "mpcr_max_ratio": float(FEDMCA_FROZEN_CONFIG["mpcr_max_ratio"]),
}


def feds3a_variant_spec(variant: str) -> dict[str, Any]:
    if variant not in FEDS3A_VARIANTS:
        raise ValueError(f"Unknown FedS3A variant: {variant}")
    return {
        "use_mpcr": variant in {
            "r7_00m_mpcr_only",
            "r7_02_dual_head",
            "r7_04_feds3a_core",
            "r7_05_detached",
            "r7_06_bias",
        },
        "use_adapters": variant in {
            "r7_03_s3a_only",
            "r7_04_feds3a_core",
            "r7_05_detached",
            "r7_06_bias",
            "r7_07_s3a_ted",
        },
        "use_dual_head_linear": variant == "r7_02_dual_head",
        "use_private_full_head": variant == "r7_01_fedper",
        "use_private_bias": variant == "r7_06_bias",
        "use_stage3_ted": variant == "r7_07_s3a_ted",
        "alpha": 0.0 if variant == "r7_05_detached" else float(FEDS3A_FROZEN_CONFIG["backbone_grad_alpha"]),
        "is_dual_stream": variant in {
            "r7_02_dual_head",
            "r7_03_s3a_only",
            "r7_04_feds3a_core",
            "r7_05_detached",
            "r7_06_bias",
            "r7_07_s3a_ted",
        },
    }


def grad_scale(x: Tensor, alpha: float) -> Tensor:
    """Identity in forward pass; scales backward gradient by `alpha` (`0.0` == `detach()`)."""
    if alpha == 1.0:
        return x
    if alpha == 0.0:
        return x.detach()
    return x.detach() + float(alpha) * (x - x.detach())


def compute_sample_bound_scale(
    n_samples: int,
    *,
    sample_ref: float = float(FEDS3A_FROZEN_CONFIG["sample_ref_n"]),
) -> float:
    """Compute `s_k = sqrt(n_k / (n_k + 512))` in `(0, 1)`."""
    if n_samples <= 0:
        return 0.0
    return math.sqrt(float(n_samples) / (float(n_samples) + float(sample_ref)))


def apply_bounded_logit_residual(
    z_g: Tensor,
    z_p_raw: Tensor,
    *,
    s_k: float,
    bound_b: float = float(FEDS3A_FROZEN_CONFIG["logit_bound_b"]),
) -> tuple[Tensor, dict[str, float]]:
    """Compute `z_p = sg(z_g) + s_k * B * tanh(center(z_p_raw - sg(z_g)) / B)`."""
    z_g_det = z_g.detach()
    d = z_p_raw - z_g_det
    d_bar = d - d.mean(dim=-1, keepdim=True)
    b_val = float(bound_b)
    squashed = torch.tanh(d_bar / b_val)
    delta_z = (float(s_k) * b_val) * squashed
    z_p = z_g_det + delta_z
    with torch.no_grad():
        sat_frac = float((d_bar.abs() > (1.5 * b_val)).float().mean().item())
        mean_abs_dz = float(delta_z.abs().mean().item())
        max_abs_dz = float(delta_z.abs().amax().item()) if delta_z.numel() > 0 else 0.0
    return z_p, {
        "delta_z_abs_mean": mean_abs_dz,
        "delta_z_abs_max": max_abs_dz,
        "saturation_frac": sat_frac,
    }


class LowRankSpatialAdapter(nn.Module):
    """Bias-free `1x1 Conv(C -> r) -> SiLU -> 1x1 Conv(r -> C)` with zero-initialized up-projection."""

    def __init__(self, channels: int = 192, rank: int = 16) -> None:
        super().__init__()
        self.down = nn.Conv2d(channels, rank, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=False)
        self.up = nn.Conv2d(rank, channels, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.down.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.up.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.up(self.act(self.down(x)))


class _PersonalBNRunningBuffers(nn.Module):
    """Zero-trainable-parameter BatchNorm2d buffer holder (`affine=False`) for Personalized stream after Stage-4 fork."""

    def __init__(self, channels: int = 192, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.dw_bn = nn.BatchNorm2d(channels, eps=eps, momentum=momentum, affine=False, track_running_stats=True)
        self.proj_bn = nn.BatchNorm2d(channels, eps=eps, momentum=momentum, affine=False, track_running_stats=True)
        self.final_bn = nn.BatchNorm2d(channels, eps=eps, momentum=momentum, affine=False, track_running_stats=True)


class FedS3AModel(nn.Module):
    """Wrapper around inherited `0.953M Fed-LiteViT` supporting single-backward forked dual-stream `FedS^3A`."""

    def __init__(self, base: nn.Module, variant: str, num_classes: int) -> None:
        super().__init__()
        self.base = base
        self.variant = variant
        self.num_classes = int(num_classes)
        spec = feds3a_variant_spec(variant)
        self.spec = spec
        rank = int(FEDS3A_FROZEN_CONFIG["adapter_rank"])

        if spec["use_adapters"]:
            self.private_adapter1: LowRankSpatialAdapter | None = LowRankSpatialAdapter(192, rank)
            self.private_adapter2: LowRankSpatialAdapter | None = LowRankSpatialAdapter(192, rank)
            b2 = self.base.stage4[1]
            assert isinstance(b2, LiteConv) and isinstance(b2.norm1, nn.BatchNorm2d)
            self.private_bn_buffers: _PersonalBNRunningBuffers | None = _PersonalBNRunningBuffers(
                192, eps=b2.norm1.eps, momentum=b2.norm1.momentum or 0.1
            )
        else:
            self.private_adapter1 = None
            self.private_adapter2 = None
            self.private_bn_buffers = None

        if spec["use_dual_head_linear"]:
            self.private_delta_head: nn.Linear | None = nn.Linear(192, num_classes, bias=True)
            nn.init.zeros_(self.private_delta_head.weight)
            nn.init.zeros_(self.private_delta_head.bias)
        else:
            self.private_delta_head = None

        if spec["use_private_bias"]:
            self.private_class_bias: nn.Parameter | None = nn.Parameter(torch.zeros(num_classes))
        else:
            self.private_class_bias = None

    @property
    def stage1(self) -> nn.Module:
        return self.base.stage1

    @property
    def stage2(self) -> nn.Module:
        return self.base.stage2

    def _sample_droppath_mask(self, prob: float, ref: Tensor) -> Tensor | None:
        if not self.training or prob <= 0.0:
            return None
        keep = 1.0 - float(prob)
        shape = (ref.shape[0],) + (1,) * (ref.ndim - 1)
        return ref.new_empty(shape).bernoulli_(keep).div_(keep)

    @staticmethod
    def _apply_droppath_mask(x: Tensor, mask: Tensor | None) -> Tensor:
        return x if mask is None else (x * mask)

    def _run_liteconv2_generic_and_personal(
        self,
        h1_g: Tensor,
        h1_p: Tensor,
        *,
        alpha: float,
    ) -> tuple[Tensor, Tensor]:
        """Run `stage4[1]` on both `h1_g` and `h1_p` with paired DropPath mask, separate BN buffers, and `alpha`-scaled shared params."""
        blk: LiteConv = self.base.stage4[1]
        assert isinstance(blk.norm1, nn.BatchNorm2d) and isinstance(blk.norm2, nn.BatchNorm2d)
        assert self.private_bn_buffers is not None

        # Sample ONE shared DropPath mask so zero-init adapters give bit-exact f_p == f_g!
        dp_mask = self._sample_droppath_mask(blk.drop_path.probability, h1_g)

        # 1. Generic stream through original stage4[1]
        res_g = F.relu(blk.norm1(blk.dw(h1_g)))
        res_g = F.relu(blk.expand(res_g))
        res_g = blk.norm2(blk.project(res_g))
        h2_g = h1_g + self._apply_droppath_mask(blk.gamma_lite * res_g, dp_mask)

        # 2. Personalized stream through parameter-scaled stage4[1] + dedicated non-trainable BN running buffers
        dw_w = grad_scale(blk.dw.weight, alpha)
        n1_w = grad_scale(blk.norm1.weight, alpha)
        n1_b = grad_scale(blk.norm1.bias, alpha)
        exp_w = grad_scale(blk.expand.weight, alpha)
        proj_w = grad_scale(blk.project.weight, alpha)
        n2_w = grad_scale(blk.norm2.weight, alpha)
        n2_b = grad_scale(blk.norm2.bias, alpha)
        gam = grad_scale(blk.gamma_lite, alpha)

        u1 = F.conv2d(h1_p, dw_w, bias=None, stride=1, padding=1, groups=blk.dw.groups)
        u1_bn = self.private_bn_buffers.dw_bn(u1) * n1_w.view(1, -1, 1, 1) + n1_b.view(1, -1, 1, 1)
        res_p = F.relu(u1_bn)
        res_p = F.relu(F.conv2d(res_p, exp_w, bias=None, stride=1, padding=0))
        u2 = F.conv2d(res_p, proj_w, bias=None, stride=1, padding=0)
        u2_bn = self.private_bn_buffers.proj_bn(u2) * n2_w.view(1, -1, 1, 1) + n2_b.view(1, -1, 1, 1)
        h2_p_tilde = h1_p + self._apply_droppath_mask(gam * u2_bn, dp_mask)
        return h2_g, h2_p_tilde

    def _run_se_finalbn_gap_personal(self, h2_p: Tensor, *, alpha: float) -> Tensor:
        assert self.private_bn_buffers is not None
        se_mod = self.base.se
        r_w = grad_scale(se_mod.fc1.weight, alpha)
        r_b = grad_scale(se_mod.fc1.bias, alpha) if se_mod.fc1.bias is not None else None
        e_w = grad_scale(se_mod.fc2.weight, alpha)
        e_b = grad_scale(se_mod.fc2.bias, alpha) if se_mod.fc2.bias is not None else None
        pooled = h2_p.mean(dim=(2, 3), keepdim=True)
        scale = F.hardsigmoid(F.conv2d(F.relu(F.conv2d(pooled, r_w, r_b)), e_w, e_b))
        se_out = h2_p * scale

        fn: nn.BatchNorm2d = self.base.final_norm
        fn_w = grad_scale(fn.weight, alpha)
        fn_b = grad_scale(fn.bias, alpha)
        normed = self.private_bn_buffers.final_bn(se_out) * fn_w.view(1, -1, 1, 1) + fn_b.view(1, -1, 1, 1)
        return normed.mean(dim=(2, 3))

    def forward_dual(
        self,
        x: Tensor,
        *,
        s_k: float = 1.0,
        alpha_override: float | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        """Return `(z_generic, z_personal, adapter_telemetry)`."""
        if not self.spec["is_dual_stream"]:
            z = self.base(x)
            return z, z, {"rho_a1": 0.0, "rho_a2": 0.0, "delta_z_abs_mean": 0.0, "delta_z_abs_max": 0.0, "saturation_frac": 0.0}

        alpha = float(self.spec["alpha"]) if alpha_override is None else float(alpha_override)

        # Shared prefix computed ONCE up through Stage-4 Block 1 (`h1`)!
        u = self.base.stage1(self.base.stem(x))
        u = self.base.stage2(self.base.down1(u))
        u = self.base.lean_shsa(self.base.stage3(self.base.down2(u)))
        u = self.base.down3(u)
        h1 = self.base.stage4[0](u)

        if self.spec["use_dual_head_linear"]:
            # R7-02 Dual-Head control: NO spatial adapters; personalized residual acts directly on `f_g`!
            assert self.private_delta_head is not None
            h2_g = self.base.stage4[1](h1)
            f_g = self.base.final_norm(self.base.se(h2_g)).mean(dim=(2, 3))
            z_g = self.base.classifier(f_g)

            f_g_scaled = grad_scale(f_g, alpha)
            z_g_det_readout = F.linear(
                f_g_scaled,
                self.base.classifier.weight.detach(),
                self.base.classifier.bias.detach() if self.base.classifier.bias is not None else None,
            )
            delta_lin = self.private_delta_head(f_g_scaled)
            z_p_raw = z_g_det_readout + delta_lin
            z_p, b_tele = apply_bounded_logit_residual(z_g, z_p_raw, s_k=s_k)
            return z_g, z_p, {"rho_a1": 0.0, "rho_a2": 0.0, **b_tele}

        # Stage-4 Spatial Low-Rank Adapter Dual-Stream (`R7-03, R7-04, R7-05, R7-06, R7-07`)
        assert self.private_adapter1 is not None and self.private_adapter2 is not None
        h1_scaled = grad_scale(h1, alpha)
        a1_out = self.private_adapter1(h1_scaled)
        h1_p = h1_scaled + a1_out

        h2_g, h2_p_tilde = self._run_liteconv2_generic_and_personal(h1, h1_p, alpha=alpha)
        f_g = self.base.final_norm(self.base.se(h2_g)).mean(dim=(2, 3))
        z_g = self.base.classifier(f_g)

        a2_out = self.private_adapter2(h2_p_tilde)
        h2_p = h2_p_tilde + a2_out
        f_p = self._run_se_finalbn_gap_personal(h2_p, alpha=alpha)

        z_p_raw = F.linear(
            f_p,
            self.base.classifier.weight.detach(),
            self.base.classifier.bias.detach() if self.base.classifier.bias is not None else None,
        )
        if self.private_class_bias is not None:
            z_p_raw = z_p_raw + self.private_class_bias.unsqueeze(0)

        z_p, b_tele = apply_bounded_logit_residual(z_g, z_p_raw, s_k=s_k)
        with torch.no_grad():
            rho1 = float(a1_out.detach().float().norm().item() / (h1.detach().float().norm().item() + 1e-12))
            rho2 = float(a2_out.detach().float().norm().item() / (h2_p_tilde.detach().float().norm().item() + 1e-12))
        return z_g, z_p, {"rho_a1": rho1, "rho_a2": rho2, **b_tele}

    def forward(self, x: Tensor, *, s_k: float = 1.0) -> Tensor:
        """Primary forward returns `z_personal` (which equals `z_generic` on single-stream variants)."""
        _, z_p, _ = self.forward_dual(x, s_k=s_k)
        return z_p


def build_feds3a_model(num_classes: int, variant: str = "r7_04_feds3a_core") -> FedS3AModel:
    spec = feds3a_variant_spec(variant)
    if spec["use_stage3_ted"]:
        # Build raw GN base first, replace stage3[3,4,5].norm1 with private TED-IBDC v2, then replace remaining GN with BN
        from dcrcng.models.registry import REGISTRY, create_model
        from fedarc import _LocalFedLiteViTFallback

        if "fedavg_base_stage3" in REGISTRY:
            raw = create_model(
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
            raw = _LocalFedLiteViTFallback(
                num_classes=num_classes,
                expansion=2.5,
                drop_path_rate=0.15,
                gamma_lite_init=0.01,
                max_gn_groups=8,
                gamma_attention_init=1e-5,
            )
        for idx in (3, 4, 5):
            blk = raw.stage3[idx]
            assert isinstance(blk, LiteConv) and isinstance(blk.norm1, nn.GroupNorm)
            blk.norm1 = _make_ted_ibdc_v2(blk.norm1, use_post_norm=False)
        _replace_gn_with_bn(raw)
        base = raw
    else:
        base = build_fedmca_model(num_classes)
    return FedS3AModel(base, variant, num_classes)


def feds3a_private_state_keys(model: FedS3AModel) -> set[str]:
    """Return all client-private state_dict keys (never uploaded to server FedAvg).

    - Always includes all `BatchNorm2d` and `TEDIBDCNorm2dV2` parameters/buffers, `private_adapter1/2`,
      `private_bn_buffers`, `private_delta_head`, and `private_class_bias`.
    - For `r7_01_fedper` ONLY, also includes `base.classifier.*` per original FedPer definition (Codex Section 11.4).
    """
    priv_prefixes: set[str] = {
        "private_adapter1.",
        "private_adapter2.",
        "private_bn_buffers.",
        "private_delta_head.",
    }
    priv_exact: set[str] = {"private_class_bias"}

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.modules.batchnorm._BatchNorm, TEDIBDCNorm2dV2)):
            priv_prefixes.add(f"{name}.")

    if model.spec["use_private_full_head"]:
        priv_prefixes.add("base.classifier.")

    return {
        k for k in model.state_dict()
        if k in priv_exact or any(k.startswith(p) for p in priv_prefixes)
    }


def sample_dual_gradient_conflict(
    model: FedS3AModel,
    images: Tensor,
    labels: Tensor,
    *,
    s_k: float,
    label_smoothing: float,
) -> dict[str, float]:
    """Sample `cos(g_g, g_p)` and `R_grad = 0.25 * ||g_p|| / ||g_g||` on key high-level blocks (Codex Section 13.5)."""
    if not model.spec["is_dual_stream"]:
        return {"grad_cos_s3_last": 0.0, "grad_cos_s4_b1": 0.0, "grad_cos_s4_b2": 0.0, "grad_ratio_025": 0.0}

    probe_blocks = {
        "s3_last": [p for p in model.base.stage3[-1].parameters() if p.requires_grad],
        "s4_b1": [p for p in model.base.stage4[0].parameters() if p.requires_grad],
        "s4_b2": [p for p in model.base.stage4[1].parameters() if p.requires_grad],
    }
    all_probe = [p for plist in probe_blocks.values() for p in plist]
    if not all_probe:
        return {"grad_cos_s3_last": 0.0, "grad_cos_s4_b1": 0.0, "grad_cos_s4_b2": 0.0, "grad_ratio_025": 0.0}

    was_training = model.training
    model.eval()  # Deterministic DropPath/BN so gradient comparison isn't corrupted by BN mutation
    try:
        z_g, z_p, _ = model.forward_dual(images, s_k=s_k, alpha_override=1.0)
        lg = F.cross_entropy(z_g, labels, label_smoothing=label_smoothing)
        lp = F.cross_entropy(z_p, labels, label_smoothing=label_smoothing)
        gg_list = torch.autograd.grad(lg, all_probe, retain_graph=True, allow_unused=True)
        gp_list = torch.autograd.grad(lp, all_probe, retain_graph=False, allow_unused=True)
    finally:
        model.train(was_training)

    idx = 0
    out: dict[str, float] = {}
    gg_all_chunks: list[Tensor] = []
    gp_all_chunks: list[Tensor] = []
    for bname, plist in probe_blocks.items():
        n_p = len(plist)
        g_sub = [
            (gg_list[idx + i].detach().float().reshape(-1) if gg_list[idx + i] is not None else torch.zeros(plist[i].numel(), device=images.device))
            for i in range(n_p)
        ]
        p_sub = [
            (gp_list[idx + i].detach().float().reshape(-1) if gp_list[idx + i] is not None else torch.zeros(plist[i].numel(), device=images.device))
            for i in range(n_p)
        ]
        idx += n_p
        vg = torch.cat(g_sub)
        vp = torch.cat(p_sub)
        gg_all_chunks.append(vg)
        gp_all_chunks.append(vp)
        ng = float(vg.norm().item())
        np_val = float(vp.norm().item())
        cos = float((vg * vp).sum().item() / (ng * np_val + 1e-12)) if (ng > 1e-12 and np_val > 1e-12) else 0.0
        out[f"grad_cos_{bname}"] = cos

    vg_tot = torch.cat(gg_all_chunks)
    vp_tot = torch.cat(gp_all_chunks)
    out["grad_ratio_025"] = float(0.25 * vp_tot.norm().item() / (vg_tot.norm().item() + 1e-12))
    return out


def train_local_feds3a(
    model: FedS3AModel,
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
    n_client_samples: int,
    sample_grad_conflict: bool = False,
    mpcr_total_prob: float = float(FEDS3A_FROZEN_CONFIG["mpcr_total_prob"]),
    mpcr_stage1_prob: float = float(FEDS3A_FROZEN_CONFIG["mpcr_stage1_prob"]),
    mpcr_max_ratio: float = float(FEDS3A_FROZEN_CONFIG["mpcr_max_ratio"]),
) -> dict[str, float]:
    """Single-backward-pass local training for all `FedS^3A` variants (`R7-00` .. `R7-07`)."""
    spec = model.spec
    use_mpcr = bool(spec["use_mpcr"])
    is_dual = bool(spec["is_dual_stream"])
    s_k = compute_sample_bound_scale(n_client_samples)

    resolved = dict(optimizer_config)
    opt_name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = create_local_optimizer(opt_name, trainable_params, resolved)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    mpcr_ctrl: _MPCRHookController | None = None
    mpcr_rng: torch.Generator | None = None
    if use_mpcr:
        mpcr_rng = torch.Generator(device="cpu").manual_seed(
            derived_seed(global_seed, "mpcr", round_id, client_id)
        )
        mpcr_ctrl = _MPCRHookController(model, max_ratio=mpcr_max_ratio)
        mpcr_ctrl.rng = mpcr_rng

    model.train()
    gen_loss_sum = 0.0
    pers_loss_sum = 0.0
    rho1_sum = 0.0
    rho2_sum = 0.0
    dz_mean_sum = 0.0
    sat_sum = 0.0
    visits = 0
    steps = 0
    grad_tele: dict[str, float] = {}
    sampled_conflict_done = False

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

                if sample_grad_conflict and is_dual and not sampled_conflict_done:
                    if mpcr_ctrl is not None:
                        mpcr_ctrl.active_stage = 0
                    grad_tele = sample_dual_gradient_conflict(
                        model, images, labels, s_k=s_k, label_smoothing=label_smoothing
                    )
                    optimizer.zero_grad(set_to_none=True)
                    sampled_conflict_done = True

                if mpcr_ctrl is not None and mpcr_rng is not None and bsz >= 2 and mpcr_total_prob > 0.0:
                    r_draw = float(torch.rand(1, generator=mpcr_rng).item())
                    if r_draw < float(mpcr_stage1_prob):
                        mpcr_ctrl.active_stage = 1
                    elif r_draw < float(mpcr_total_prob):
                        mpcr_ctrl.active_stage = 2
                    else:
                        mpcr_ctrl.active_stage = 0
                elif mpcr_ctrl is not None:
                    mpcr_ctrl.active_stage = 0

                with eval_bn_for_singleton_batch(model, bsz):
                    optimizer.zero_grad(set_to_none=True)
                    if not is_dual:
                        z = model.base(images)
                        loss_g = criterion(z, labels)
                        if not torch.isfinite(loss_g):
                            raise FloatingPointError("non-finite single-stream FedS3A loss")
                        loss_g.backward()
                        loss_p_val = float(loss_g.detach().item())
                        loss_g_val = loss_p_val
                    else:
                        z_g, z_p, ad_tele = model.forward_dual(images, s_k=s_k)
                        loss_g = criterion(z_g, labels)
                        loss_p = criterion(z_p, labels)
                        loss_total = loss_g + loss_p
                        if not torch.isfinite(loss_total):
                            raise FloatingPointError("non-finite dual-stream FedS3A loss")
                        loss_total.backward()
                        loss_g_val = float(loss_g.detach().item())
                        loss_p_val = float(loss_p.detach().item())
                        rho1_sum += ad_tele["rho_a1"]
                        rho2_sum += ad_tele["rho_a2"]
                        dz_mean_sum += ad_tele["delta_z_abs_mean"]
                        sat_sum += ad_tele["saturation_frac"]

                    gnorm = torch.nn.utils.clip_grad_norm_(
                        trainable_params, grad_clip_norm, error_if_nonfinite=True
                    )
                    if not torch.isfinite(gnorm):
                        raise FloatingPointError("non-finite FedS3A gradient norm")
                    optimizer.step()

                gen_loss_sum += loss_g_val * bsz
                pers_loss_sum += loss_p_val * bsz
                visits += bsz
                steps += 1
    finally:
        if mpcr_ctrl is not None:
            mpcr_ctrl.active_stage = 0
            mpcr_ctrl.remove()
        del optimizer

    dv = max(visits, 1)
    ds = max(steps, 1)
    return {
        "loss": pers_loss_sum / dv,
        "generic_train_loss": gen_loss_sum / dv,
        "personal_train_loss": pers_loss_sum / dv,
        "s_k": s_k,
        "rho_a1_mean": rho1_sum / ds,
        "rho_a2_mean": rho2_sum / ds,
        "delta_z_abs_mean": dz_mean_sum / ds,
        "saturation_frac_mean": sat_sum / ds,
        "sample_visits": float(visits),
        **grad_tele,
    }
