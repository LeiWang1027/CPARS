"""Unified 4-Track Baseline & 2x2 Factorial Ablation Model/Training Suite for KBS Submission.

Covers all 14 configurations approved in the Antigravity x Codex 6.3-Astra joint plan while keeping
`FedTED^2 v1.0` strictly frozen:
  Batch 1 (Attribution & Strongest Combination Rivals):
    - ablation_ted_ibdc_only      : 0.953M Hybrid + Private-BN + TED-IBDC (no TES-GASD)
    - ablation_tes_gasd_only      : 0.953M Hybrid + Private-BN + TES-GASD (no TED-IBDC)
    - combo_fedbn_fedprox         : 0.953M Hybrid + Private-BN + FedProx (mu=0.01 on shared params)
    - combo_fedbn_moon            : 0.953M Hybrid + Private-BN + MOON (mu=1.0, tau=0.5)
    - ext_fedbn_rn10_1m           : 1.230M ResNet10-Tiny + FedBN (to complete OC10 & PACS 3-seed)
  Batch 2 (Cross-Paradigm External Federated Algorithms on Matched 0.95M Backbone):
    - local_only                  : Standalone local training (500 local epochs, no FedAvg)
    - fedprox                     : Shared-BN + FedProx (mu=0.01)
    - moon                        : Shared-BN + MOON (mu=1.0, tau=0.5)
    - harmofl                     : FFT Amplitude Normalization + Weight Perturbation (alpha=0.05) + Shared-BN
    - fedwon                      : Normalization-Free Weight-Standardized Conv (WSConv2d, ICLR'24)
    - fedrep                      : Shared-BN backbone + Client-Private Head alternating (1 ep head + 4 ep body)
    - fedproto                    : Private-BN & Private Head + Global Class-Prototype Alignment (lambda=1.0)
  Batch 3 (Budget-Matched Classic Lightweight Backbones + FedBN):
    - ext_fedbn_mobilenetv3_small : MobileNetV3-Small (width_mult=0.75, 0.893M, scratch) + FedBN
    - ext_fedbn_shufflenetv2      : ShuffleNetV2-x1.0 (1.264M, scratch) + FedBN
"""
from __future__ import annotations

import copy
import math
from collections import OrderedDict
from collections.abc import Mapping, Sized
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models import mobilenet_v3_small, shufflenet_v2_x1_0

from dcrcng.federated.local_train import train_local
from dcrcng.models.blocks import DropPath, LiteConv
from dcrcng.models.registry import create_model
from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed

from models_exp import (
    TES_GASD_FROZEN,
    ImageNetStemResNet10Lite,
    TEDIBDCNorm2d,
    _configure_stateless_anchor,
    _make_bn,
    _make_ted_ibdc,
    _replace_gn_with_bn,
    aggregate_shared_states,
    train_local_fedted2,
)

KBS_METHODS: tuple[str, ...] = (
    # Batch 1
    "ablation_ted_ibdc_only",
    "ablation_tes_gasd_only",
    "combo_fedbn_fedprox",
    "combo_fedbn_moon",
    "ext_fedbn_rn10_1m",
    # Batch 2
    "local_only",
    "fedprox",
    "moon",
    "harmofl",
    "fedwon",
    "fedrep",
    "fedproto",
    # Batch 3
    "ext_fedbn_mobilenetv3_small",
    "ext_fedbn_shufflenetv2",
)

KBS_METHOD_PAPER_NAMES: dict[str, str] = {
    "ablation_ted_ibdc_only": "Ablation M2: w/ TED-IBDC Only (0.953M, w/o TES-GASD)",
    "ablation_tes_gasd_only": "Ablation M3: w/ TES-GASD Only (0.953M, w/o TED-IBDC)",
    "combo_fedbn_fedprox": "FedBN + FedProx (0.953M Matched Backbone, mu=0.01)",
    "combo_fedbn_moon": "FedBN + MOON (0.953M Matched Backbone, mu=1.0, tau=0.5)",
    "ext_fedbn_rn10_1m": "FedBN (ResNet10-Tiny, 1.23M Near-Budget)",
    "local_only": "Local-Only (0.953M Standalone, No Communication)",
    "fedprox": "FedProx (MLSys'20, 0.953M Shared-BN, mu=0.01)",
    "moon": "MOON (CVPR'21, 0.953M Shared-BN, mu=1.0, tau=0.5)",
    "harmofl": "HarmoFL (AAAI'22, 0.953M FFT AmpNorm + Perturbation)",
    "fedwon": "FedWon (ICLR'24, 0.95M Normalization-Free WSConv)",
    "fedrep": "FedRep (ICML'21, 0.953M Private Head Alternating)",
    "fedproto": "FedProto (AAAI'22, 0.953M Class-Prototype Alignment)",
    "ext_fedbn_mobilenetv3_small": "MobileNetV3-Small (0.75x, 0.893M Strict-Budget) + FedBN",
    "ext_fedbn_shufflenetv2": "ShuffleNetV2-x1.0 (1.264M Near-Budget) + FedBN",
}

HYPERPARAM_REGISTRY: dict[str, dict[str, Any]] = {
    "ablation_ted_ibdc_only": {"w_max": 0.30, "tau_init": 0.45, "gain_init": 0.60, "soft_temp": 0.05},
    "ablation_tes_gasd_only": dict(TES_GASD_FROZEN),
    "combo_fedbn_fedprox": {"mu": 0.01, "prox_target": "shared_only"},
    "combo_fedbn_moon": {"mu": 1.0, "temperature": 0.5, "private_bn": True},
    "ext_fedbn_rn10_1m": {"backbone": "ResNet10-Tiny", "widths": [32, 64, 128, 256]},
    "local_only": {"aggregation": "none", "total_local_epochs": 500},
    "fedprox": {"mu": 0.01, "prox_target": "all_shared"},
    "moon": {"mu": 1.0, "temperature": 0.5, "private_bn": False},
    "harmofl": {"amp_momentum": 0.1, "perturbation_alpha": 0.05},
    "fedwon": {"ws_eps": 1e-5, "norm_layers": "Identity"},
    "fedrep": {"head_epochs": 1, "body_epochs": 4},
    "fedproto": {"lambda_proto": 1.0, "feat_dim": 192},
    "ext_fedbn_mobilenetv3_small": {"backbone": "mobilenet_v3_small", "width_mult": 0.75},
    "ext_fedbn_shufflenetv2": {"backbone": "shufflenet_v2_x1_0", "width_mult": 1.0},
}


# ==============================================================================
# SPECIALIZED ARCHITECTURAL WRAPPERS (FedWon WSConv, HarmoFL AmpNorm, MobileCNN)
# ==============================================================================
class WSConv2d(nn.Conv2d):
    """Weight-Standardized Conv2d for FedWon (ICLR 2024, Zhuang et al.)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Any,
        stride: Any = 1,
        padding: Any = 0,
        dilation: Any = 1,
        groups: int = 1,
        bias: bool = True,
        ws_eps: float = 1e-5,
    ) -> None:
        super().__init__(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, dilation=dilation, groups=groups, bias=bias,
        )
        self.ws_eps = float(ws_eps)
        self.gain = nn.Parameter(torch.ones(out_channels, 1, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight
        fan_in = w.shape[1] * w.shape[2] * w.shape[3]
        mean = w.mean(dim=(1, 2, 3), keepdim=True)
        var = w.var(dim=(1, 2, 3), unbiased=False, keepdim=True)
        w_hat = (w - mean) / torch.sqrt(var * fan_in + self.ws_eps)
        w_hat = w_hat * self.gain
        return F.conv2d(x, w_hat, self.bias, self.stride, self.padding, self.dilation, self.groups)


def _convert_to_fedwon(module: nn.Module) -> None:
    """Replace all GroupNorm/BatchNorm2d with Identity and all Conv2d with WSConv2d."""
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.GroupNorm, nn.BatchNorm2d)):
            setattr(module, name, nn.Identity())
        elif isinstance(child, nn.Conv2d):
            ws = WSConv2d(
                child.in_channels,
                child.out_channels,
                child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                dilation=child.dilation,
                groups=child.groups,
                bias=(child.bias is not None),
            )
            with torch.no_grad():
                ws.weight.copy_(child.weight)
                if child.bias is not None and ws.bias is not None:
                    ws.bias.copy_(child.bias)
            setattr(module, name, ws)
        else:
            _convert_to_fedwon(child)


class FFTAmplitudeNorm(nn.Module):
    """Frequency-space Amplitude Normalization layer for HarmoFL (AAAI 2022, Jiang et al.).
    Maintains a shared running amplitude buffer aggregated across silos via FedAvg so all
    institutions reconstruct images under a harmonized amplitude spectrum while preserving phase.
    """

    def __init__(self, channels: int = 3, image_size: int = 224, momentum: float = 0.1) -> None:
        super().__init__()
        self.momentum = float(momentum)
        freq_w = image_size // 2 + 1
        self.register_buffer("running_amp", torch.ones(1, channels, image_size, freq_w))
        self.register_buffer("amp_initialized", torch.tensor(0, dtype=torch.long))

    def forward(self, x: Tensor) -> Tensor:
        fft = torch.fft.rfft2(x.float(), norm="backward")
        amp = torch.abs(fft)
        phase = torch.angle(fft)
        if self.training:
            batch_amp = amp.detach().mean(dim=0, keepdim=True)
            if int(self.amp_initialized.item()) == 0:
                self.running_amp.copy_(batch_amp)
                self.amp_initialized.fill_(1)
            else:
                self.running_amp.mul_(1.0 - self.momentum).add_(batch_amp, alpha=self.momentum)
        target_amp = self.running_amp if int(self.amp_initialized.item()) == 1 else amp
        # Blend 50% harmonized amplitude during early warmup, full harmonized once initialized
        harm_fft = torch.polar(target_amp.expand_as(amp), phase)
        out = torch.fft.irfft2(harm_fft, s=x.shape[-2:], norm="backward")
        return out.to(dtype=x.dtype)


class HarmoFLModelWrapper(nn.Module):
    def __init__(self, base_model: nn.Module, image_size: int = 224) -> None:
        super().__init__()
        self.amp_norm = FFTAmplitudeNorm(channels=3, image_size=image_size, momentum=0.1)
        self.backbone = base_model

    def forward_features(self, x: Tensor) -> Tensor:
        return self.backbone.forward_features(self.amp_norm(x))  # type: ignore[operator]

    @property
    def classifier(self) -> nn.Module:
        return self.backbone.classifier  # type: ignore[return-value]

    def forward(self, x: Tensor) -> Tensor:
        feats = self.forward_features(x)
        return self.classifier(feats)


class MobileNetV3SmallFedWrapper(nn.Module):
    """Strict-budget (~0.893M at width_mult=0.75) MobileNetV3-Small exposing forward_features & classifier."""

    def __init__(self, num_classes: int, width_mult: float = 0.75) -> None:
        super().__init__()
        net = mobilenet_v3_small(weights=None, num_classes=num_classes, width_mult=width_mult)
        self.features = net.features
        self.avgpool = net.avgpool
        # Keep MLP bottleneck before final classification layer inside forward_features or classifier
        self.pre_head = nn.Sequential(net.classifier[0], net.classifier[1], net.classifier[2])
        self.classifier = net.classifier[3]

    def forward_features(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.pre_head(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.forward_features(x))


class ShuffleNetV2FedWrapper(nn.Module):
    """Near-budget (~1.264M) ShuffleNetV2-x1.0 exposing forward_features & classifier."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        net = shufflenet_v2_x1_0(weights=None, num_classes=num_classes)
        self.conv1 = net.conv1
        self.maxpool = net.maxpool
        self.stage2 = net.stage2
        self.stage3 = net.stage3
        self.stage4 = net.stage4
        self.conv5 = net.conv5
        self.classifier = net.fc

    def forward_features(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        return x.mean(dim=(2, 3))

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.forward_features(x))


# ==============================================================================
# MODEL BUILDER & PRIVATE-STATE PARTITIONING
# ==============================================================================
def build_kbs_model(num_classes: int, method: str) -> nn.Module:
    if method not in KBS_METHODS:
        raise ValueError(f"Unknown KBS method: {method}")

    if method == "ext_fedbn_rn10_1m":
        return ImageNetStemResNet10Lite(num_classes=num_classes)
    if method == "ext_fedbn_mobilenetv3_small":
        return MobileNetV3SmallFedWrapper(num_classes=num_classes, width_mult=0.75)
    if method == "ext_fedbn_shufflenetv2":
        return ShuffleNetV2FedWrapper(num_classes=num_classes)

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

    if method == "fedwon":
        _convert_to_fedwon(base)
        return base

    if method == "ablation_ted_ibdc_only":
        for idx in (3, 4, 5):
            blk = base.stage3[idx]
            assert isinstance(blk, LiteConv) and isinstance(blk.norm1, nn.GroupNorm)
            blk.norm1 = _make_ted_ibdc(blk.norm1)

    _replace_gn_with_bn(base)

    if method == "harmofl":
        return HarmoFLModelWrapper(base, image_size=224)
    return base


def kbs_private_state_keys(model: nn.Module, method: str) -> set[str]:
    # 1. Standalone Local-Only: ENTIRE model is client-private (zero cross-client averaging)
    if method == "local_only":
        return set(model.state_dict().keys())

    # 2. Pure global methods (Shared-BN or Normalization-Free): zero private state
    if method in {"fedprox", "moon", "harmofl", "fedwon"}:
        return set()

    # 3. FedRep: Shared-BN backbone + strictly client-private linear classifier head
    if method == "fedrep":
        return {k for k in model.state_dict() if k.startswith("classifier.")}

    # 4. Private-BN methods (+ FedProto which keeps both Private-BN and Private Head)
    private_prefixes: set[str] = set()
    private_exact: set[str] = set()
    wrapped_bns: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, TEDIBDCNorm2d):
            private_prefixes.add(f"{name}.private_bn.")
            private_exact.add(f"{name}.weight")
            private_exact.add(f"{name}.bias")
            wrapped_bns.add(f"{name}.private_bn")
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d) and name not in wrapped_bns:
            private_prefixes.add(f"{name}.")
    if method == "fedproto":
        private_prefixes.add("classifier.")
    return {
        key
        for key in model.state_dict()
        if key in private_exact or any(key.startswith(p) for p in private_prefixes)
    }


# ==============================================================================
# SPECIALIZED LOCAL TRAINING LOOPS
# ==============================================================================
def _make_opt_and_crit(
    params: Any, lr: float, optimizer_config: dict[str, object], label_smoothing: float
) -> tuple[torch.optim.Optimizer, nn.CrossEntropyLoss]:
    resolved = dict(optimizer_config)
    opt_name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)
    opt = create_local_optimizer(opt_name, params, resolved)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    return opt, crit


def _seed_loader(loader: Any, global_seed: int, round_id: int, client_id: str, local_epoch: int) -> None:
    sampler = getattr(loader, "sampler", None)
    generator = getattr(sampler, "generator", None)
    if generator is not None:
        generator.manual_seed(derived_seed(global_seed, round_id, client_id, local_epoch))


def train_local_kbs(
    model: nn.Module,
    loader: Any,
    *,
    method: str,
    device: torch.device,
    epochs: int,
    lr: float,
    optimizer_config: dict[str, object],
    label_smoothing: float,
    grad_clip_norm: float,
    global_seed: int,
    round_id: int,
    client_id: str,
    priv_keys: set[str],
    prev_client_state: Mapping[str, Tensor] | None = None,
    global_prototypes: dict[int, Tensor] | None = None,
    num_classes: int = 10,
) -> dict[str, Any]:
    # 1. Standard CE methods (TED-IBDC Only, Local-Only, FedWon, External FedBN backbones)
    if method in {
        "ablation_ted_ibdc_only",
        "ext_fedbn_rn10_1m",
        "local_only",
        "fedwon",
        "ext_fedbn_mobilenetv3_small",
        "ext_fedbn_shufflenetv2",
    }:
        return train_local(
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

    # 2. TES-GASD Only (exact frozen TES-GASD objective on plain Private-BN backbone)
    if method == "ablation_tes_gasd_only":
        return train_local_fedted2(
            model,
            loader,
            method="ours_fedted2",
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

    # 3. FedProx & FedBN + FedProx (proximal L2 on shared parameters only)
    if method in {"fedprox", "combo_fedbn_fedprox"}:
        mu = float(HYPERPARAM_REGISTRY[method]["mu"])
        shared_refs: list[tuple[nn.Parameter, Tensor]] = [
            (p, p.detach().clone())
            for name, p in model.named_parameters()
            if p.requires_grad and name not in priv_keys
        ]
        optimizer, criterion = _make_opt_and_crit(model.parameters(), lr, optimizer_config, label_smoothing)
        model.train()
        loss_sum, prox_sum, visits = 0.0, 0.0, 0
        for ep in range(epochs):
            _seed_loader(loader, global_seed, round_id, client_id, ep)
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                ce = criterion(logits, labels)
                prox = sum((p - p0).pow(2).sum() for p, p0 in shared_refs)
                loss = ce + 0.5 * mu * prox
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
                optimizer.step()
                n = labels.numel()
                loss_sum += float(loss.detach()) * n
                prox_sum += float(prox.detach()) * n
                visits += n
        return {"loss": loss_sum / max(visits, 1), "prox_term": prox_sum / max(visits, 1)}

    # 4. MOON & FedBN + MOON (CVPR'21 model-contrastive learning on 192-D pooled features)
    if method in {"moon", "combo_fedbn_moon"}:
        mu = float(HYPERPARAM_REGISTRY[method]["mu"])
        tau = float(HYPERPARAM_REGISTRY[method]["temperature"])
        global_ref: nn.Module | None = None
        prev_ref: nn.Module | None = None
        if prev_client_state is not None and round_id > 0:
            global_ref = copy.deepcopy(model).to(device)
            global_ref.eval()
            global_ref.requires_grad_(False)
            prev_ref = copy.deepcopy(model)
            prev_ref.load_state_dict(prev_client_state, strict=True)
            prev_ref.to(device)
            prev_ref.eval()
            prev_ref.requires_grad_(False)

        optimizer, criterion = _make_opt_and_crit(model.parameters(), lr, optimizer_config, label_smoothing)
        model.train()
        loss_sum, con_sum, visits = 0.0, 0.0, 0
        for ep in range(epochs):
            _seed_loader(loader, global_seed, round_id, client_id, ep)
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                feats = model.forward_features(images)  # type: ignore[operator]
                logits = model.classifier(feats)  # type: ignore[operator]
                ce = criterion(logits, labels)
                if prev_ref is not None and global_ref is not None:
                    with torch.no_grad():
                        g_feats = global_ref.forward_features(images)  # type: ignore[operator]
                        p_feats = prev_ref.forward_features(images)  # type: ignore[operator]
                    sim_pos = F.cosine_similarity(feats, g_feats, dim=-1) / tau
                    sim_neg = F.cosine_similarity(feats, p_feats, dim=-1) / tau
                    con_logits = torch.stack([sim_pos, sim_neg], dim=1)
                    con_targets = torch.zeros(images.size(0), dtype=torch.long, device=device)
                    con_loss = F.cross_entropy(con_logits, con_targets)
                    loss = ce + mu * con_loss
                else:
                    con_loss = logits.new_zeros(())
                    loss = ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
                optimizer.step()
                n = labels.numel()
                loss_sum += float(loss.detach()) * n
                con_sum += float(con_loss.detach()) * n
                visits += n
        del global_ref, prev_ref
        return {"loss": loss_sum / max(visits, 1), "moon_con_loss": con_sum / max(visits, 1)}

    # 5. HarmoFL (AAAI'22: FFT Amplitude Normalization + neighborhood weight perturbation)
    if method == "harmofl":
        alpha_p = float(HYPERPARAM_REGISTRY["harmofl"]["perturbation_alpha"])
        optimizer, criterion = _make_opt_and_crit(model.parameters(), lr, optimizer_config, label_smoothing)
        model.train()
        loss_sum, visits = 0.0, 0
        trainable = [p for p in model.parameters() if p.requires_grad]
        for ep in range(epochs):
            _seed_loader(loader, global_seed, round_id, client_id, ep)
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                # Step 1: ascent perturbation to flatten sharp cross-hospital minima
                optimizer.zero_grad(set_to_none=True)
                loss_clean = criterion(model(images), labels)
                loss_clean.backward()
                grad_norm = torch.norm(
                    torch.stack([p.grad.detach().norm(2) for p in trainable if p.grad is not None]), 2
                )
                scale = alpha_p / (grad_norm + 1e-12)
                e_ws: list[Tensor] = []
                with torch.no_grad():
                    for p in trainable:
                        if p.grad is not None:
                            ew = p.grad * scale
                            p.add_(ew)
                            e_ws.append(ew)
                        else:
                            e_ws.append(torch.zeros_like(p))
                # Step 2: descent gradient evaluated at perturbed weights
                optimizer.zero_grad(set_to_none=True)
                loss_pert = criterion(model(images), labels)
                loss_pert.backward()
                with torch.no_grad():
                    for p, ew in zip(trainable, e_ws, strict=True):
                        p.sub_(ew)
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip_norm, error_if_nonfinite=True)
                optimizer.step()
                n = labels.numel()
                loss_sum += float(loss_pert.detach()) * n
                visits += n
        return {"loss": loss_sum / max(visits, 1)}

    # 6. FedRep (ICML'21: 1 epoch private head adaptation + (E-1) epochs shared body representation)
    if method == "fedrep":
        head_eps = int(HYPERPARAM_REGISTRY["fedrep"]["head_epochs"])
        optimizer, criterion = _make_opt_and_crit(model.parameters(), lr, optimizer_config, label_smoothing)
        model.train()
        loss_sum, visits = 0.0, 0
        for ep in range(epochs):
            train_head_only = ep < head_eps
            for name, p in model.named_parameters():
                is_head = name.startswith("classifier.")
                p.requires_grad_(is_head if train_head_only else (not is_head))
            _seed_loader(loader, global_seed, round_id, client_id, ep)
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), labels)
                loss.backward()
                active_params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                if active_params:
                    torch.nn.utils.clip_grad_norm_(active_params, grad_clip_norm, error_if_nonfinite=True)
                optimizer.step()
                n = labels.numel()
                loss_sum += float(loss.detach()) * n
                visits += n
        for p in model.parameters():
            p.requires_grad_(True)
        return {"loss": loss_sum / max(visits, 1)}

    # 7. FedProto (AAAI'22: local private BN & head + global class-prototype MSE alignment)
    if method == "fedproto":
        lam_p = float(HYPERPARAM_REGISTRY["fedproto"]["lambda_proto"])
        proto_bank: dict[int, Tensor] = (
            {c: v.to(device) for c, v in global_prototypes.items()} if global_prototypes else {}
        )
        optimizer, criterion = _make_opt_and_crit(model.parameters(), lr, optimizer_config, label_smoothing)
        model.train()
        loss_sum, proto_sum, visits = 0.0, 0.0, 0
        for ep in range(epochs):
            _seed_loader(loader, global_seed, round_id, client_id, ep)
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                feats = model.forward_features(images)  # type: ignore[operator]
                logits = model.classifier(feats)  # type: ignore[operator]
                ce = criterion(logits, labels)
                if proto_bank:
                    valid_mask = [int(y.item()) in proto_bank for y in labels]
                    if any(valid_mask):
                        idx_t = torch.tensor(
                            [i for i, ok in enumerate(valid_mask) if ok], dtype=torch.long, device=device
                        )
                        target_p = torch.stack([proto_bank[int(labels[i].item())] for i in idx_t], dim=0)
                        p_loss = F.mse_loss(feats.index_select(0, idx_t), target_p)
                        loss = ce + lam_p * p_loss
                    else:
                        p_loss = logits.new_zeros(())
                        loss = ce
                else:
                    p_loss = logits.new_zeros(())
                    loss = ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
                optimizer.step()
                n = labels.numel()
                loss_sum += float(loss.detach()) * n
                proto_sum += float(p_loss.detach()) * n
                visits += n

        # Collect post-round local class centroids (192-D) for server prototype aggregation
        model.eval()
        feat_accum: dict[int, Tensor] = {}
        cnt_accum: dict[int, int] = {}
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                feats = model.forward_features(images).detach().cpu()  # type: ignore[operator]
                for c in range(num_classes):
                    mask = (labels == c)
                    n_c = int(mask.sum().item())
                    if n_c > 0:
                        s_c = feats[mask].sum(dim=0)
                        feat_accum[c] = feat_accum[c] + s_c if c in feat_accum else s_c
                        cnt_accum[c] = cnt_accum.get(c, 0) + n_c
        local_protos = {c: (feat_accum[c] / cnt_accum[c]) for c in feat_accum}
        return {
            "loss": loss_sum / max(visits, 1),
            "proto_loss": proto_sum / max(visits, 1),
            "local_prototypes": local_protos,
            "local_proto_counts": cnt_accum,
        }

    raise ValueError(f"Unhandled KBS method: {method}")


def aggregate_global_prototypes(
    client_proto_list: list[dict[int, Tensor]],
    client_count_list: list[dict[int, int]],
) -> dict[int, Tensor]:
    sum_by_c: dict[int, Tensor] = {}
    cnt_by_c: dict[int, int] = {}
    for pmap, cmap in zip(client_proto_list, client_count_list, strict=True):
        for c, vec in pmap.items():
            w = int(cmap.get(c, 0))
            if w <= 0:
                continue
            sum_by_c[c] = sum_by_c[c] + vec.float() * w if c in sum_by_c else vec.float() * w
            cnt_by_c[c] = cnt_by_c.get(c, 0) + w
    return {c: (sum_by_c[c] / cnt_by_c[c]) for c in sum_by_c if cnt_by_c[c] > 0}
