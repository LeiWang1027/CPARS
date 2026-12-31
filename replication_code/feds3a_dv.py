"""FedS^3A-DV: Dual-View Federated Spatial & Boundary Adaptation for Natural-Shift FL.

Co-designed by Antigravity x Codex 6.3-Astra (Round-9 Structural Negative-Interaction Resolution)
on top of the inherited <1.0M `Fed-LiteViT` (`fedavg_base_stage3`, 0.953M) backbone:

  1. Resolving the `-2.97 pp` MPCR x S^3A Negative Interaction via Dual-View Feature Decoupling (`R9-01: FedS^3A-DV`):
     - Revokes ALL Round-8 personalization dampers (`q^2` OFF, `mu_res = 0`, `WD_private = 0`, `0%` step skipping,
       restoring `100%` private update steps and fixed `alpha = 0.25` shared-backbone co-shaping).
     - Generic Robustness View (`z_g`): applies original `R6-02` Stage-1 (`p=0.25`) / Stage-2 (`p=0.25`) `MPCR`
       (`50%` clean) to train shared backbone `theta` (`1.0x`) and shared semantic classifier `(W_g, b_g)` (`1.0x`).
     - Clean Personalization View (`z_0`, `z_p`): ALWAYS consumes unperturbed (`MPCR = OFF`) clean features across
       `100%` of training steps and anchors the bounded personalized residual strictly to the CLEAN generic reference
       prediction `sg(z_0)` (never the MPCR-perturbed `z_g^MPCR`):
         `z_{p,k} = sg(z_0) + s_k * B * tanh(center(u_k - sg(z_0)) / B)`,  `s_k = sqrt(n_k / (n_k + 512))`, `B = 1.0`.
     - Strict BN Running-Stat Hygiene: on MPCR-triggered batches, shared prefix features prior to the perturbation stage
       are computed once and reused; every shared & private `BatchNorm2d` updates its running statistics strictly `1x`
       per batch from the CLEAN view ONLY, while the MPCR-perturbed generic suffix normalizes with live batch statistics
       (`training=True`) under exact running-buffer preservation (zero double-counting, zero style-perturbation BN drift).

  2. Spatial Representation vs. Decision-Boundary Decoupling (`R9-02: FedS^3A-DV-H`):
     - Single structural addition over `R9-01`: zero-initialized client-private full linear residual head
       `(Delta W_k in R^{C x 192}, Delta b_k in R^C)` (`never uploaded`, `WD = 0`), forming:
         `u_k = (sg(W_g) + Delta W_k) f_{p,k} + sg(b_g) + Delta b_k`.
     - Frees Stage-4 spatial low-rank adapters from distorting 192-D representations merely to rotate/shift local
       decision hyperplanes (`+386` params on `Camelyon17`, `+1,930` on `OC10/DomainNet-10`, `+12,545` at `C=65`).

  3. Paired Zero-Gradient Post-Aggregation Clean-TRAIN BN Recalibration Diagnostic (`VAL-A0` vs `VAL-A1`):
     - `VAL-A0`: standard post-FedAvg evaluation (primary comparison protocol matched to `R6`, `R7`, `FedPer`).
     - `VAL-A1`: zero-SGD, `DropPath=OFF`, `MPCR=OFF`, deterministic full-client clean-`TRAIN` multi-pass exact Welford
       population moment recalibration (`mean` & population `var` over exact element counts `M`) on an evaluation copy.

  Hard Invariants:
     - Total trainable parameters at `C = 65` (`Office-Home`): `976,073 < 1,000,000` (`R9-01`) and `988,618 < 1,000,000` (`R9-02`).
     - `0 Bytes` extra communication over `Private-BN`; 100% unmodified sample-weighted `FedAvg` on server.
     - Strict TEST isolation (`test_access_allowed = False`, zero `build_authorized_test_loaders` import).
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dcrcng.models.blocks import LiteConv
from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed

from fedarc import eval_bn_for_singleton_batch
from fedmca import (
    FEDMCA_FROZEN_CONFIG,
    ChannelMoments,
    apply_mpcr_tensor,
    build_fedmca_model,
)
from feds3a import (
    FEDS3A_FROZEN_CONFIG,
    LowRankSpatialAdapter,
    _PersonalBNRunningBuffers,
    compute_sample_bound_scale,
    grad_scale,
)


FEDS3A_DV_VARIANTS: tuple[str, ...] = (
    "r9_01_feds3a_dv",    # R9-01 [PRIMARY]: Dual-View (MPCR Generic View + 100%-Step Clean S^3A Private View, alpha=0.25)
    "r9_02_feds3a_dv_h",  # R9-02 [COMPETITOR]: R9-01 + Zero-Init Client-Private Full Residual Classifier Head (Delta W_k, Delta b_k)
)

FEDS3A_DV_PAPER_NAMES: dict[str, str] = {
    "r9_01_feds3a_dv": "R9-01: FedS³A-DV (Dual-View Clean Spatial Adaptation + Perturbed Generic Co-Training)",
    "r9_02_feds3a_dv_h": "R9-02: FedS³A-DV-H (FedS³A-DV + Zero-Init Private Residual Classifier Head)",
}


@dataclass(frozen=True)
class S3ADVConfig:
    adapter_rank: int = int(FEDS3A_FROZEN_CONFIG["adapter_rank"])          # 16
    backbone_grad_alpha: float = float(FEDS3A_FROZEN_CONFIG["backbone_grad_alpha"])  # 0.25
    sample_ref_n: float = float(FEDS3A_FROZEN_CONFIG["sample_ref_n"])      # 512.0
    logit_bound_b: float = float(FEDS3A_FROZEN_CONFIG["logit_bound_b"])    # 1.0
    mpcr_total_prob: float = float(FEDMCA_FROZEN_CONFIG["mpcr_total_prob"])    # 0.50
    mpcr_stage1_prob: float = float(FEDMCA_FROZEN_CONFIG["mpcr_stage1_prob"])  # 0.25
    mpcr_max_ratio: float = float(FEDMCA_FROZEN_CONFIG["mpcr_max_ratio"])      # 1.25
    mpcr_eps: float = float(FEDMCA_FROZEN_CONFIG["mpcr_eps"])                  # 1e-6
    private_weight_decay: float = 0.0                                      # Restored to R7 WD=0 (Codex Sec 5.2 & 6.3)
    bn_recal_eval_passes: int = 3                                          # 1 bootstrap + 3 pure-eval Welford passes


FEDS3A_DV_FROZEN_CONFIG: dict[str, float | int] = {
    "adapter_rank": 16,
    "backbone_grad_alpha": 0.25,
    "sample_ref_n": 512.0,
    "logit_bound_b": 1.0,
    "mpcr_total_prob": float(FEDMCA_FROZEN_CONFIG["mpcr_total_prob"]),
    "mpcr_stage1_prob": float(FEDMCA_FROZEN_CONFIG["mpcr_stage1_prob"]),
    "mpcr_max_ratio": float(FEDMCA_FROZEN_CONFIG["mpcr_max_ratio"]),
    "mpcr_eps": float(FEDMCA_FROZEN_CONFIG["mpcr_eps"]),
    "private_weight_decay": 0.0,
    "residual_mu": 0.0,
    "private_step_skip": 0,
    "q_squared_gating": 0,
    "balance_mix": 0.0,
    "bn_recal_eval_passes": 3,
}


def feds3a_dv_variant_spec(variant: str) -> dict[str, Any]:
    if variant not in FEDS3A_DV_VARIANTS:
        raise ValueError(f"Unknown FedS3A-DV variant: {variant}")
    return {
        "variant": variant,
        "enable_mpcr": True,
        "dual_view_clean_private": True,
        "use_adapters": True,
        "use_private_residual_head": variant == "r9_02_feds3a_dv_h",
        "alpha": float(FEDS3A_DV_FROZEN_CONFIG["backbone_grad_alpha"]),
        "private_weight_decay": 0.0,
    }


def apply_bounded_logit_residual_dv(
    z_0_ref: Tensor,
    u_k_raw: Tensor,
    *,
    s_k: float,
    bound_b: float = float(FEDS3A_DV_FROZEN_CONFIG["logit_bound_b"]),
) -> tuple[Tensor, dict[str, float]]:
    """Exact R7 bounded logit residual anchored strictly to CLEAN reference `sg(z_0)` + Codex Sec 11.5 `|tanh(v)| > 0.95` saturation."""
    z_0_det = z_0_ref.detach()
    d = u_k_raw - z_0_det
    d_bar = d - d.mean(dim=-1, keepdim=True)
    b_val = float(bound_b)
    v = d_bar / b_val
    squashed = torch.tanh(v)
    delta_z = (float(s_k) * b_val) * squashed
    z_p = z_0_det + delta_z
    with torch.no_grad():
        sat_legacy = float((d_bar.abs() > (1.5 * b_val)).float().mean().item())
        sat_tanh95 = float((squashed.abs() > 0.95).float().mean().item())
        mean_abs_dz = float(delta_z.abs().mean().item())
        max_abs_dz = float(delta_z.abs().amax().item()) if delta_z.numel() > 0 else 0.0
    return z_p, {
        "delta_z_abs_mean": mean_abs_dz,
        "delta_z_abs_max": max_abs_dz,
        "saturation_frac": sat_legacy,
        "sat_tanh95_frac": sat_tanh95,
    }


@contextmanager
def preserve_bn_running_stats(modules: Iterable[nn.Module]) -> Any:
    """Keep `BatchNorm` in live batch-statistics mode (`training=True`) while preventing running-buffer mutation.

    Rebinds `mod._buffers` to throwaway cloned tensors on entry and restores the original buffer references on exit.
    This avoids any in-place `.copy_()` mutation after forward, keeping PyTorch C++ autograd tensor version counters
    100% intact across BOTH the clean-view graph and the MPCR-perturbed generic graph!
    """
    snapshots: list[tuple[nn.modules.batchnorm._BatchNorm, Tensor | None, Tensor | None, Tensor | None]] = []
    seen: set[int] = set()
    for root in modules:
        for mod in root.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.track_running_stats and id(mod) not in seen:
                seen.add(id(mod))
                orig_rm = mod._buffers.get("running_mean")
                orig_rv = mod._buffers.get("running_var")
                orig_nbt = mod._buffers.get("num_batches_tracked")
                snapshots.append((mod, orig_rm, orig_rv, orig_nbt))
                if orig_rm is not None:
                    mod._buffers["running_mean"] = orig_rm.detach().clone()
                if orig_rv is not None:
                    mod._buffers["running_var"] = orig_rv.detach().clone()
                if orig_nbt is not None:
                    mod._buffers["num_batches_tracked"] = orig_nbt.detach().clone()
    try:
        yield
    finally:
        for mod, orig_rm, orig_rv, orig_nbt in snapshots:
            if orig_rm is not None:
                mod._buffers["running_mean"] = orig_rm
            if orig_rv is not None:
                mod._buffers["running_var"] = orig_rv
            if orig_nbt is not None:
                mod._buffers["num_batches_tracked"] = orig_nbt


class FedS3ADVModel(nn.Module):
    """Round-9 Dual-View Federated Spatial (& Optional Residual Classifier Head) Adaptation Model (`< 1.0M` up to `C=65`)."""

    def __init__(self, base: nn.Module, variant: str, num_classes: int) -> None:
        super().__init__()
        self.base = base
        self.variant = variant
        self.num_classes = int(num_classes)
        self.dv_spec = feds3a_dv_variant_spec(variant)
        rank = int(FEDS3A_DV_FROZEN_CONFIG["adapter_rank"])

        self.private_adapter1 = LowRankSpatialAdapter(192, rank)
        self.private_adapter2 = LowRankSpatialAdapter(192, rank)
        b2 = self.base.stage4[1]
        assert isinstance(b2, LiteConv) and isinstance(b2.norm1, nn.BatchNorm2d)
        self.private_bn_buffers = _PersonalBNRunningBuffers(
            192, eps=b2.norm1.eps, momentum=b2.norm1.momentum or 0.1
        )

        if self.dv_spec["use_private_residual_head"]:
            self.private_delta_head: nn.Linear | None = nn.Linear(192, num_classes, bias=True)
            nn.init.zeros_(self.private_delta_head.weight)
            nn.init.zeros_(self.private_delta_head.bias)
        else:
            self.private_delta_head = None

    def _sample_droppath_mask(self, prob: float, ref: Tensor) -> Tensor | None:
        if not self.training or prob <= 0.0:
            return None
        keep = 1.0 - float(prob)
        shape = (ref.shape[0],) + (1,) * (ref.ndim - 1)
        return ref.new_empty(shape).bernoulli_(keep).div_(keep)

    @staticmethod
    def _apply_droppath_mask(x: Tensor, mask: Tensor | None) -> Tensor:
        return x if mask is None else (x * mask)

    def _run_liteconv2_clean_ref_and_personal(
        self,
        h1_clean: Tensor,
        h1_p: Tensor,
        *,
        alpha: float,
        detach_clean_ref: bool,
    ) -> tuple[Tensor, Tensor]:
        """Run `stage4[1]` on clean reference `h1_clean` (updating generic BN `1x`) and personal `h1_p` with paired DropPath mask."""
        blk: LiteConv = self.base.stage4[1]
        assert isinstance(blk.norm1, nn.BatchNorm2d) and isinstance(blk.norm2, nn.BatchNorm2d)

        dp_mask = self._sample_droppath_mask(blk.drop_path.probability, h1_clean)

        if detach_clean_ref:
            with torch.no_grad():
                h1_ref = h1_clean.detach()
                res_0 = F.relu(blk.norm1(blk.dw(h1_ref)))
                res_0 = F.relu(blk.expand(res_0))
                res_0 = blk.norm2(blk.project(res_0))
                h2_0 = h1_ref + self._apply_droppath_mask(blk.gamma_lite * res_0, dp_mask)
        else:
            res_0 = F.relu(blk.norm1(blk.dw(h1_clean)))
            res_0 = F.relu(blk.expand(res_0))
            res_0 = blk.norm2(blk.project(res_0))
            h2_0 = h1_clean + self._apply_droppath_mask(blk.gamma_lite * res_0, dp_mask)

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
        return h2_0, h2_p_tilde

    def _run_se_finalbn_gap_personal(self, h2_p: Tensor, *, alpha: float) -> Tensor:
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

    def _run_perturbed_generic_from_s1(self, u1_mpcr: Tensor) -> Tensor:
        """Run generic suffix from perturbed Stage-1 output with live batch stats (`training=True`) & preserved BN running buffers."""
        mods_after_s1 = (
            self.base.down1,
            self.base.stage2,
            self.base.down2,
            self.base.stage3,
            self.base.lean_shsa,
            self.base.down3,
            self.base.stage4,
            self.base.se,
            self.base.final_norm,
        )
        with preserve_bn_running_stats(mods_after_s1):
            u2_g = self.base.stage2(self.base.down1(u1_mpcr))
            u3_g = self.base.lean_shsa(self.base.stage3(self.base.down2(u2_g)))
            h1_g = self.base.stage4[0](self.base.down3(u3_g))
            h2_g = self.base.stage4[1](h1_g)
            f_g = self.base.final_norm(self.base.se(h2_g)).mean(dim=(2, 3))
            return self.base.classifier(f_g)

    def _run_perturbed_generic_from_s2(self, u2_mpcr: Tensor) -> Tensor:
        """Run generic suffix from perturbed Stage-2 output with live batch stats (`training=True`) & preserved BN running buffers."""
        mods_after_s2 = (
            self.base.down2,
            self.base.stage3,
            self.base.lean_shsa,
            self.base.down3,
            self.base.stage4,
            self.base.se,
            self.base.final_norm,
        )
        with preserve_bn_running_stats(mods_after_s2):
            u3_g = self.base.lean_shsa(self.base.stage3(self.base.down2(u2_mpcr)))
            h1_g = self.base.stage4[0](self.base.down3(u3_g))
            h2_g = self.base.stage4[1](h1_g)
            f_g = self.base.final_norm(self.base.se(h2_g)).mean(dim=(2, 3))
            return self.base.classifier(f_g)

    def forward_dual_view(
        self,
        x: Tensor,
        *,
        s_k: float = 1.0,
        mpcr_stage: int = 0,
        mpcr_rng: torch.Generator | None = None,
        mpcr_max_ratio: float = float(FEDS3A_DV_FROZEN_CONFIG["mpcr_max_ratio"]),
        mpcr_eps: float = float(FEDS3A_DV_FROZEN_CONFIG["mpcr_eps"]),
        alpha_override: float | None = None,
        disable_private_head: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, float]]:
        """Execute Dual-View forward returning `(z_g, z_0_clean_ref, z_p, telemetry)`.

        - When `mpcr_stage == 0` (or `not self.training` or `bsz < 2`): single clean shared prefix (`z_g` IS `z_0`).
        - When `mpcr_stage in {1, 2}` (during `self.training` and `bsz >= 2`):
            * Clean path computes `z_0` (updating all shared & private BN running buffers `1x`) and clean `z_p`
              anchored strictly to `sg(z_0)`.
            * Perturbed generic suffix branches from `u1_clean` (`stage=1`) or `u2_clean` (`stage=2`) via
              `apply_mpcr_tensor`, normalizing with live batch statistics while preserving BN running buffers!
        """
        alpha = float(self.dv_spec["alpha"]) if alpha_override is None else float(alpha_override)
        use_mpcr_now = bool(self.training and mpcr_stage in {1, 2} and int(x.size(0)) >= 2)

        # 1. Clean Backbone Prefix (updates shared BN running stats strictly 1x per batch!)
        u0 = self.base.stem(x)
        u1_clean = self.base.stage1(u0)
        u2_clean = self.base.stage2(self.base.down1(u1_clean))
        u3_clean = self.base.lean_shsa(self.base.stage3(self.base.down2(u2_clean)))
        h1_clean = self.base.stage4[0](self.base.down3(u3_clean))

        # 2. Clean Personalization Fork + Clean Reference `z_0`
        h1_scaled = grad_scale(h1_clean, alpha)
        a1_out = self.private_adapter1(h1_scaled)
        h1_p = h1_scaled + a1_out

        h2_0, h2_p_tilde = self._run_liteconv2_clean_ref_and_personal(
            h1_clean,
            h1_p,
            alpha=alpha,
            detach_clean_ref=use_mpcr_now,
        )
        if use_mpcr_now:
            with torch.no_grad():
                f_0 = self.base.final_norm(self.base.se(h2_0)).mean(dim=(2, 3))
                z_0 = self.base.classifier(f_0)
        else:
            f_0 = self.base.final_norm(self.base.se(h2_0)).mean(dim=(2, 3))
            z_0 = self.base.classifier(f_0)

        a2_out = self.private_adapter2(h2_p_tilde)
        h2_p = h2_p_tilde + a2_out
        f_p = self._run_se_finalbn_gap_personal(h2_p, alpha=alpha)

        w_g_det = self.base.classifier.weight.detach()
        b_g_det = self.base.classifier.bias.detach() if self.base.classifier.bias is not None else None
        u_spatial = F.linear(f_p, w_g_det, b_g_det)

        if self.private_delta_head is not None and not disable_private_head:
            delta_head = self.private_delta_head(f_p)
            u_k = u_spatial + delta_head
        else:
            delta_head = None
            u_k = u_spatial

        # Anchor personalized residual strictly to CLEAN `sg(z_0)` (Codex Sec 5.2 Eq 797)
        z_p, b_tele = apply_bounded_logit_residual_dv(z_0, u_k, s_k=s_k)

        # 3. Generic Robustness View `z_g`
        if not use_mpcr_now:
            z_g = z_0
            d_view = 0.0
            r_view = 0.0
            mpcr_d_feat = 0.0
        else:
            if mpcr_stage == 1:
                u1_mpcr, m_tele = apply_mpcr_tensor(
                    u1_clean, rng=mpcr_rng, max_ratio=mpcr_max_ratio, eps=mpcr_eps
                )
                z_g = self._run_perturbed_generic_from_s1(u1_mpcr)
            else:
                u2_mpcr, m_tele = apply_mpcr_tensor(
                    u2_clean, rng=mpcr_rng, max_ratio=mpcr_max_ratio, eps=mpcr_eps
                )
                z_g = self._run_perturbed_generic_from_s2(u2_mpcr)
            mpcr_d_feat = float(m_tele["d_feature_rel"])
            with torch.no_grad():
                zg_f = z_g.detach().float()
                z0_f = z_0.detach().float()
                d_view = float((zg_f.argmax(dim=-1) != z0_f.argmax(dim=-1)).float().mean().item())
                diff_v = (zg_f - z0_f) - (zg_f - z0_f).mean(dim=-1, keepdim=True)
                r_view = float(diff_v.square().mean().sqrt().item())

        # 4. Codex Sec 11.4 Spatial vs Head Residual Decomposition & Adapter Ratios
        with torch.no_grad():
            rho1 = float(a1_out.detach().float().norm().item() / (h1_clean.detach().float().norm().item() + 1e-12))
            rho2 = float(a2_out.detach().float().norm().item() / (h2_p_tilde.detach().float().norm().item() + 1e-12))

            r_sp_raw = (u_spatial.detach().float() - z_0.detach().float())
            r_sp_c = r_sp_raw - r_sp_raw.mean(dim=-1, keepdim=True)
            r_sp_rms = float(r_sp_c.square().mean().sqrt().item())

            if delta_head is not None:
                r_hd_raw = delta_head.detach().float()
                r_hd_c = r_hd_raw - r_hd_raw.mean(dim=-1, keepdim=True)
                r_hd_rms = float(r_hd_c.square().mean().sqrt().item())
                sp_flat = r_sp_c.reshape(-1)
                hd_flat = r_hd_c.reshape(-1)
                nsp = float(sp_flat.norm().item())
                nhd = float(hd_flat.norm().item())
                r_sp_hd_cos = float((sp_flat * hd_flat).sum().item() / (nsp * nhd + 1e-12)) if (nsp > 1e-12 and nhd > 1e-12) else 0.0
            else:
                r_hd_rms = 0.0
                r_sp_hd_cos = 0.0

            dp_c = (z_p.detach().float() - z_0.detach().float())
            dp_c = dp_c - dp_c.mean(dim=-1, keepdim=True)
            res_logit_rms = float(dp_c.square().mean().sqrt().item())

        tele = {
            "rho_a1": rho1,
            "rho_a2": rho2,
            "residual_logit_rms": res_logit_rms,
            "r_spatial_rms": r_sp_rms,
            "r_head_rms": r_hd_rms,
            "r_spatial_head_cos": r_sp_hd_cos,
            "d_view_disagree": d_view,
            "r_view_rms": r_view,
            "mpcr_d_feature_rel": mpcr_d_feat,
            **b_tele,
        }
        return z_g, z_0, z_p, tele

    def forward_dual(
        self,
        x: Tensor,
        *,
        s_k: float = 1.0,
        alpha_override: float | None = None,
        disable_private_head: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        """Clean dual-stream interface compatible with `VAL` / forgetting probe evaluators (`mpcr_stage=0`)."""
        z_g, _, z_p, tele = self.forward_dual_view(
            x,
            s_k=s_k,
            mpcr_stage=0,
            alpha_override=alpha_override,
            disable_private_head=disable_private_head,
        )
        return z_g, z_p, tele

    def forward(self, x: Tensor, *, s_k: float = 1.0) -> Tensor:
        """Primary forward returns `z_personal` (clean view)."""
        _, _, z_p, _ = self.forward_dual_view(x, s_k=s_k, mpcr_stage=0)
        return z_p


def build_feds3a_dv_model(num_classes: int, variant: str = "r9_01_feds3a_dv") -> FedS3ADVModel:
    feds3a_dv_variant_spec(variant)
    base = build_fedmca_model(num_classes)
    return FedS3ADVModel(base, variant, num_classes)


def feds3a_dv_private_state_keys(model: FedS3ADVModel) -> set[str]:
    """Return all client-private state_dict keys (never uploaded to server FedAvg; `0 Bytes` extra comm over Private-BN)."""
    priv_prefixes: set[str] = {
        "private_adapter1.",
        "private_adapter2.",
        "private_bn_buffers.",
        "private_delta_head.",
    }
    for name, mod in model.named_modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            priv_prefixes.add(f"{name}.")
    return {k for k in model.state_dict() if any(k.startswith(p) for p in priv_prefixes)}


def build_feds3a_dv_optimizer(
    model: FedS3ADVModel,
    *,
    lr: float,
    optimizer_config: dict[str, object],
    private_weight_decay: float = float(FEDS3A_DV_FROZEN_CONFIG["private_weight_decay"]),
) -> tuple[torch.optim.Optimizer, list[nn.Parameter]]:
    """Build local optimizer preserving frozen shared recipe while enforcing exact `WD = 0.0` on all client-private modules."""
    resolved = dict(optimizer_config)
    opt_name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)
    global_wd = float(resolved["weight_decay"])

    private_params: list[nn.Parameter] = []
    for mod in (model.private_adapter1, model.private_adapter2, model.private_delta_head):
        if mod is not None:
            private_params.extend(p for p in mod.parameters() if p.requires_grad)
    priv_ids = {id(p) for p in private_params}
    shared_and_bn = [p for p in model.parameters() if p.requires_grad and id(p) not in priv_ids]

    if float(private_weight_decay) != 0.0:
        raise ValueError(f"Round-9 freezes private_weight_decay == 0.0, got {private_weight_decay}")

    param_groups: list[dict[str, Any]] = []
    if shared_and_bn:
        param_groups.append({"params": shared_and_bn, "weight_decay": global_wd})
    if private_params:
        param_groups.append({"params": private_params, "weight_decay": 0.0})

    all_trainable = [p for g in param_groups for p in g["params"]]
    optimizer = create_local_optimizer(opt_name, param_groups, resolved)
    return optimizer, all_trainable


def probe_dual_view_gradient_conflict(
    model: FedS3ADVModel,
    images: Tensor,
    labels: Tensor,
    *,
    s_k: float,
    label_smoothing: float,
    probe_seed: int,
) -> dict[str, float]:
    """Codex Sec 11.1 side-effect-free shared-backbone gradient conflict probe comparing Clean (`stage=0`) vs MPCR (`stage=1,2`)."""
    s3_params = [
        p for mod in (model.base.down2, model.base.stage3, model.base.lean_shsa)
        for p in mod.parameters() if p.requires_grad
    ]
    s4_params = [
        p for mod in (model.base.down3, model.base.stage4, model.base.se, model.base.final_norm)
        for p in mod.parameters() if p.requires_grad
    ]
    early_params = [
        p for mod in (model.base.stem, model.base.stage1, model.base.down1, model.base.stage2)
        for p in mod.parameters() if p.requires_grad
    ]
    all_shared = early_params + s3_params + s4_params
    n_e = len(early_params)
    n_s3 = len(s3_params)

    def _flat(g_list: tuple[Tensor | None, ...], start: int, count: int) -> Tensor:
        chunks = []
        for k in range(start, start + count):
            g = g_list[k]
            p = all_shared[k]
            chunks.append(g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=images.device))
        return torch.cat(chunks) if chunks else torch.zeros(1, device=images.device)

    def _cos(a: Tensor, b: Tensor) -> float:
        na = float(a.norm().item())
        nb = float(b.norm().item())
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float((a * b).sum().item() / (na * nb + 1e-12))

    # Keep DropPath OFF (`model.eval()`), except for MPCR probe we enable BN batch-stats WITH `preserve_bn_running_stats`
    # and `DropPath=OFF` so zero-side-effect probe faithfully tests MPCR vs Clean gradient directions!
    was_training = model.training
    out: dict[str, float] = {}
    try:
        model.eval()
        for tag, stage in (("clean", 0), ("mpcr_s1", 1), ("mpcr_s2", 2)):
            with preserve_bn_running_stats([model]):
                if stage in {1, 2} and int(images.size(0)) >= 2:
                    # Enable training flag ONLY on BatchNorm2d (keeping DropPath strictly `.eval()`) and set model.training=True
                    # temporarily while forcing all DropPath modules to `.eval()` so probe is deterministic & side-effect-free!
                    model.train(True)
                    for mod in model.modules():
                        if mod.__class__.__name__ == "DropPath":
                            mod.eval()
                else:
                    model.eval()

                p_rng = torch.Generator(device="cpu").manual_seed(int(probe_seed) + stage * 997)
                z_g, z_0, z_p, v_tele = model.forward_dual_view(
                    images,
                    s_k=s_k,
                    mpcr_stage=stage,
                    mpcr_rng=p_rng,
                    alpha_override=1.0,
                )
                lg = F.cross_entropy(z_g, labels, label_smoothing=float(label_smoothing))
                lp = F.cross_entropy(z_p, labels, label_smoothing=float(label_smoothing))
                gg = torch.autograd.grad(lg, all_shared, retain_graph=True, allow_unused=True)
                gp = torch.autograd.grad(lp, all_shared, retain_graph=False, allow_unused=True)

                vg_all = _flat(gg, 0, len(all_shared))
                vp_all = _flat(gp, 0, len(all_shared))
                vg_s3 = _flat(gg, n_e, n_s3)
                vp_s3 = _flat(gp, n_e, n_s3)
                vg_s4 = _flat(gg, n_e + n_s3, len(s4_params))
                vp_s4 = _flat(gp, n_e + n_s3, len(s4_params))

                out[f"grad_cos_{tag}_all"] = _cos(vg_all, vp_all)
                out[f"grad_cos_{tag}_s3"] = _cos(vg_s3, vp_s3)
                out[f"grad_cos_{tag}_s4"] = _cos(vg_s4, vp_s4)
                out[f"grad_neg_{tag}_all"] = 1.0 if out[f"grad_cos_{tag}_all"] < 0.0 else 0.0
                out[f"r_grad_{tag}"] = float(0.25 * vp_all.norm().item() / (vg_all.norm().item() + 1e-12))
                if stage in {1, 2}:
                    out[f"probe_d_view_{tag}"] = float(v_tele["d_view_disagree"])
                    out[f"probe_r_view_{tag}"] = float(v_tele["r_view_rms"])
        model.zero_grad(set_to_none=True)
    finally:
        model.train(was_training)

    out["grad_cos_mpcr_mean"] = 0.5 * (out["grad_cos_mpcr_s1_all"] + out["grad_cos_mpcr_s2_all"])
    out["grad_neg_mpcr_mean"] = 0.5 * (out["grad_neg_mpcr_s1_all"] + out["grad_neg_mpcr_s2_all"])
    out["r_grad_mpcr_mean"] = 0.5 * (out["r_grad_mpcr_s1"] + out["r_grad_mpcr_s2"])
    out["probe_d_view_mpcr_mean"] = 0.5 * (out.get("probe_d_view_mpcr_s1", 0.0) + out.get("probe_d_view_mpcr_s2", 0.0))
    out["probe_r_view_mpcr_mean"] = 0.5 * (out.get("probe_r_view_mpcr_s1", 0.0) + out.get("probe_r_view_mpcr_s2", 0.0))
    return out


@torch.no_grad()
def recalibrate_feds3a_dv_bn_clean_train(
    model: FedS3ADVModel,
    clean_train_loader: Any,
    *,
    s_k: float,
    device: torch.device,
    eval_refinement_passes: int = int(FEDS3A_DV_FROZEN_CONFIG["bn_recal_eval_passes"]),
) -> OrderedDict[str, Tensor]:
    """Codex Sec 4.3 Direction-A zero-gradient full-client clean-TRAIN BN recalibration (`VAL-A1`).

    - Uses deterministic unaugmented full client `TRAIN` (`MPCR = OFF`, `DropPath = OFF`, `0` SGD updates).
    - Accumulates exact FP64 Welford population moments (`mean` and `1/M sum (a - mean)^2`, `correction=0` per Codex Eq 602-613)
      weighted by exact spatial/sample element counts `M` across uneven batch sizes (incl. singleton tail batches).
    - Executes `1` live-batch-stat bootstrap pass (`DropPath=OFF`) followed by `eval_refinement_passes` pure-`eval()`
      passes so downstream BN statistics converge consistently to the exact `eval()` distribution of upstream BNs!
    - Calibrates BOTH shared-backbone `Private-BN` buffers AND personalized `private_bn_buffers` via `forward_dual`.
    """
    model.eval()
    bn_mods: list[nn.modules.batchnorm._BatchNorm] = [
        mod for mod in model.modules()
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.track_running_stats
    ]

    total_passes = 1 + max(1, int(eval_refinement_passes))
    for pass_idx in range(total_passes):
        banks: dict[nn.modules.batchnorm._BatchNorm, ChannelMoments] = {}
        hooks: list[Any] = []
        model.eval()  # Guarantees DropPath and all other layers are strictly in deterministic eval() mode!

        for mod in bn_mods:
            bank = ChannelMoments()
            banks[mod] = bank

            def _pre_hook(_m: nn.Module, inputs: tuple[Any, ...], _b: ChannelMoments = bank) -> None:
                _b.add(inputs[0])

            hooks.append(mod.register_forward_pre_hook(_pre_hook))
            if pass_idx == 0:
                mod.reset_running_stats()
                mod.train(True)

        try:
            for images, *_ in clean_train_loader:
                bsz = int(images.size(0))
                if bsz == 0:
                    continue
                imgs = images.to(device, non_blocking=device.type == "cuda")
                if pass_idx == 0:
                    with eval_bn_for_singleton_batch(model, bsz):
                        model.forward_dual(imgs, s_k=s_k)
                else:
                    model.forward_dual(imgs, s_k=s_k)
        finally:
            for h in hooks:
                h.remove()

        for mod, bank in banks.items():
            if bank.n < 2 or bank.mean is None or bank.m2 is None:
                raise RuntimeError(f"Insufficient elements ({bank.n}) during FedS3A-DV clean-TRAIN BN recalibration")
            assert mod.running_mean is not None and mod.running_var is not None
            mod.running_mean.copy_(bank.mean.to(device=mod.running_mean.device, dtype=mod.running_mean.dtype))
            # Codex Sec 4.3 Eq 608-613: exact population second central moment `1/M sum_{i=1}^M (a_{i,c} - mu_{k,c})^2`
            pop_var = bank.m2 / float(bank.n)
            mod.running_var.copy_(pop_var.to(device=mod.running_var.device, dtype=mod.running_var.dtype))
            if mod.num_batches_tracked is not None:
                mod.num_batches_tracked.fill_(int(bank.n))

    model.eval()
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())


def train_local_feds3a_dv(
    model: FedS3ADVModel,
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
    cfg: S3ADVConfig = S3ADVConfig(),
) -> dict[str, float]:
    """Single-backward-pass Dual-View local training for Round-9 `FedS^3A-DV` (`R9-01`) & `FedS^3A-DV-H` (`R9-02`)."""
    s_k = compute_sample_bound_scale(n_client_samples, sample_ref=cfg.sample_ref_n)
    alpha = float(cfg.backbone_grad_alpha)
    p_total = float(cfg.mpcr_total_prob)
    p_s1 = float(cfg.mpcr_stage1_prob)

    optimizer, trainable_params = build_feds3a_dv_optimizer(
        model,
        lr=lr,
        optimizer_config=optimizer_config,
        private_weight_decay=cfg.private_weight_decay,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    # Isolated deterministic RNG streams for MPCR stage routing vs MPCR derangement/scale draws (pause/resume invariant!)
    route_rng = torch.Generator(device="cpu").manual_seed(
        derived_seed(global_seed, "feds3a_dv_route", round_id, client_id)
    )
    mpcr_tensor_rng = torch.Generator(device="cpu").manual_seed(
        derived_seed(global_seed, "feds3a_dv_mpcr_tensor", round_id, client_id)
    )

    model.train()
    gen_loss_sum = 0.0
    pers_loss_sum = 0.0
    res_rms_sum = 0.0
    r_sp_rms_sum = 0.0
    r_hd_rms_sum = 0.0
    r_sp_hd_cos_sum = 0.0
    rho1_sum = 0.0
    rho2_sum = 0.0
    dz_mean_sum = 0.0
    sat_legacy_sum = 0.0
    sat_tanh95_sum = 0.0
    d_view_mpcr_sum = 0.0
    r_view_mpcr_sum = 0.0
    mpcr_dfeat_sum = 0.0

    visits = 0
    total_steps = 0
    s1_steps = 0
    s2_steps = 0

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

                mpcr_stage = 0
                if bsz >= 2 and p_total > 0.0:
                    r_draw = float(torch.rand(1, generator=route_rng).item())
                    if r_draw < p_s1:
                        mpcr_stage = 1
                        s1_steps += 1
                    elif r_draw < p_total:
                        mpcr_stage = 2
                        s2_steps += 1

                with eval_bn_for_singleton_batch(model, bsz):
                    optimizer.zero_grad(set_to_none=True)
                    z_g, _z_0, z_p, tele = model.forward_dual_view(
                        images,
                        s_k=s_k,
                        mpcr_stage=mpcr_stage,
                        mpcr_rng=mpcr_tensor_rng,
                        mpcr_max_ratio=cfg.mpcr_max_ratio,
                        mpcr_eps=cfg.mpcr_eps,
                        alpha_override=alpha,
                    )
                    loss_g = criterion(z_g, labels)
                    loss_p = criterion(z_p, labels)
                    loss_total = loss_g + loss_p
                    if not torch.isfinite(loss_total):
                        raise FloatingPointError("non-finite dual-view loss in FedS3A-DV")
                    loss_total.backward()

                    gnorm = torch.nn.utils.clip_grad_norm_(
                        trainable_params, grad_clip_norm, error_if_nonfinite=True
                    )
                    if not torch.isfinite(gnorm):
                        raise FloatingPointError("non-finite FedS3A-DV gradient norm")
                    optimizer.step()

                lg_val = float(loss_g.detach().item())
                lp_val = float(loss_p.detach().item())
                gen_loss_sum += lg_val * bsz
                pers_loss_sum += lp_val * bsz
                res_rms_sum += tele["residual_logit_rms"]
                r_sp_rms_sum += tele["r_spatial_rms"]
                r_hd_rms_sum += tele["r_head_rms"]
                r_sp_hd_cos_sum += tele["r_spatial_head_cos"]
                rho1_sum += tele["rho_a1"]
                rho2_sum += tele["rho_a2"]
                dz_mean_sum += tele["delta_z_abs_mean"]
                sat_legacy_sum += tele["saturation_frac"]
                sat_tanh95_sum += tele["sat_tanh95_frac"]
                if mpcr_stage in {1, 2}:
                    d_view_mpcr_sum += tele["d_view_disagree"]
                    r_view_mpcr_sum += tele["r_view_rms"]
                    mpcr_dfeat_sum += tele["mpcr_d_feature_rel"]

                visits += bsz
                total_steps += 1
    finally:
        del optimizer

    dv = max(visits, 1)
    dts = max(total_steps, 1)
    mpcr_steps = s1_steps + s2_steps
    dmp = max(mpcr_steps, 1)

    return {
        "loss": pers_loss_sum / dv,
        "generic_train_loss": gen_loss_sum / dv,
        "personal_train_loss": pers_loss_sum / dv,
        "residual_logit_rms": res_rms_sum / dts,
        "r_spatial_rms": r_sp_rms_sum / dts,
        "r_head_rms": r_hd_rms_sum / dts,
        "r_spatial_head_cos": r_sp_hd_cos_sum / dts,
        "s_k": s_k,
        "alpha_nominal": alpha,
        "mpcr_realized_rate": float(mpcr_steps) / float(dts),
        "mpcr_stage1_rate": float(s1_steps) / float(dts),
        "mpcr_stage2_rate": float(s2_steps) / float(dts),
        "d_view_mpcr_mean": (d_view_mpcr_sum / dmp) if mpcr_steps > 0 else 0.0,
        "r_view_mpcr_mean": (r_view_mpcr_sum / dmp) if mpcr_steps > 0 else 0.0,
        "mpcr_d_feature_rel": (mpcr_dfeat_sum / dmp) if mpcr_steps > 0 else 0.0,
        "private_update_steps": float(total_steps),
        "total_steps": float(total_steps),
        "rho_a1_mean": rho1_sum / dts,
        "rho_a2_mean": rho2_sum / dts,
        "delta_z_abs_mean": dz_mean_sum / dts,
        "saturation_frac_mean": sat_legacy_sum / dts,
        "sat_tanh95_frac_mean": sat_tanh95_sum / dts,
        "sample_visits": float(visits),
    }


__all__ = [
    "FEDS3A_DV_FROZEN_CONFIG",
    "FEDS3A_DV_PAPER_NAMES",
    "FEDS3A_DV_VARIANTS",
    "FedS3ADVModel",
    "S3ADVConfig",
    "apply_bounded_logit_residual_dv",
    "build_feds3a_dv_model",
    "build_feds3a_dv_optimizer",
    "compute_sample_bound_scale",
    "feds3a_dv_private_state_keys",
    "feds3a_dv_variant_spec",
    "grad_scale",
    "preserve_bn_running_stats",
    "probe_dual_view_gradient_conflict",
    "recalibrate_feds3a_dv_bn_clean_train",
    "train_local_feds3a_dv",
]
