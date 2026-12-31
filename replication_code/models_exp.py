"""Models and unified `FedTED^2` (`TED-IBDC` + `TES-GASD`) training for the 3 new blind benchmarks."""
from __future__ import annotations

import copy
import math
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence, Sized
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dcrcng.federated.local_train import train_local
from dcrcng.models.blocks import DropPath, LiteConv
from dcrcng.models.registry import create_model
from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed


METHODS = ("ext_fedbn_rn10_1m", "ours_shared_bn", "ours_private_bn", "ours_fedted2")
METHOD_PAPER_NAMES = {
    "ext_fedbn_rn10_1m": "External FedBN (ResNet10-1.2M, 同预算外部基线)",
    "ours_shared_bn": "Ours-Backbone + Shared-BN (0.95M, 单全局模型)",
    "ours_private_bn": "Ours-Backbone + Private-BN (0.95M, 仅创新点1:轻量混合骨干)",
    "ours_fedted2": "FedTED² (0.95M, 完整新模型: 创新点1骨干 + 创新点2分歧校准 + 创新点3防漂移)",
}

# Frozen zero-tuning TES-GASD hyperparameters locked on PACS/Office-Caltech10 VAL before any new benchmark run
TES_GASD_FROZEN = {
    "lambda_kd": 1.40,
    "lambda_feat": 0.80,
    "temperature": 2.0,
    "warmup_start": 5.0,
    "warmup_ramp": 20.0,
    "base_batch_threshold": 7.0,
    "excess_batch_scale": 10.0,
    "rho_max": 1.50,
}


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


class TEDIBDCNorm2d(nn.Module):
    """Forward-pass Smooth Thresholded Excess-Disagreement BN-IN Calibration (Innovation 2)."""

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
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.w_max = float(w_max)
        self.soft_temp = float(soft_temp)
        self.private_bn = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=False, track_running_stats=True
        )
        self.instance_norm = nn.InstanceNorm2d(num_features, eps=eps, affine=False, track_running_stats=False)
        self.tau = nn.Parameter(torch.full((1, num_features), float(tau_init)))
        self.theta_gain = nn.Parameter(torch.full((1, num_features), _inv_softplus(gain_init)))
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self._last_stats: dict[str, float] = {}

    def forward(self, u: Tensor) -> Tensor:
        u_bn = self.private_bn(u)
        u_in = self.instance_norm(u)
        d = (u_bn - u_in).detach().abs().mean(dim=(2, 3))
        excess = self.soft_temp * F.softplus((d - self.tau) / self.soft_temp)
        gain = F.softplus(self.theta_gain)
        w = self.w_max * torch.tanh(gain * excess)
        if not self.training:
            w_det = w.detach().float()
            w_mean = float(w_det.mean().cpu())
            w_std = float(w_det.var(unbiased=False).sqrt().cpu())
            self._last_stats = {
                "disagreement_mean": float(d.detach().float().mean().cpu()),
                "tau_mean": float(self.tau.detach().float().mean().cpu()),
                "w_mean": w_mean,
                "w_max_obs": float(w_det.amax().cpu()),
                "w_cv": w_std / max(w_mean, 1e-8),
                "active_frac_gt_2pct": float((w_det > 0.02).float().mean().cpu()),
            }
        w_4d = w.unsqueeze(-1).unsqueeze(-1)
        fused = u_bn + w_4d * (u_in - u_bn)
        return fused * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class ResNetBasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: Tensor) -> Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=False)
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity, inplace=False)


class ImageNetStemResNet10Lite(nn.Module):
    """Standard ImageNet-stem ResNet-10 with matched ~1.23M parameter budget (widths 32/64/128/256)."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.in_planes = 32
        self.conv1 = nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(32, stride=1)
        self.layer2 = self._make_layer(64, stride=2)
        self.layer3 = self._make_layer(128, stride=2)
        self.layer4 = self._make_layer(256, stride=2)
        self.classifier = nn.Linear(256, int(num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _make_layer(self, planes: int, stride: int) -> nn.Sequential:
        blk = ResNetBasicBlock(self.in_planes, planes, stride=stride)
        self.in_planes = planes
        return nn.Sequential(blk)

    def forward_features(self, x: Tensor) -> Tensor:
        x = F.relu(self.bn1(self.conv1(x)), inplace=False)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x.mean(dim=(2, 3))

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.forward_features(x))


def _make_bn(gn: nn.GroupNorm) -> nn.BatchNorm2d:
    bn = nn.BatchNorm2d(gn.num_channels, eps=gn.eps, momentum=0.1, affine=gn.affine, track_running_stats=True)
    if gn.affine:
        with torch.no_grad():
            bn.weight.copy_(gn.weight)
            bn.bias.copy_(gn.bias)
    return bn


def _make_ted_ibdc(gn: nn.GroupNorm) -> TEDIBDCNorm2d:
    mod = TEDIBDCNorm2d(gn.num_channels, eps=gn.eps, momentum=0.1)
    if gn.affine:
        with torch.no_grad():
            mod.weight.copy_(gn.weight)
            mod.bias.copy_(gn.bias)
    return mod


def _replace_gn_with_bn(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.GroupNorm):
            setattr(module, name, _make_bn(child))
        else:
            _replace_gn_with_bn(child)


def build_expansion_model(num_classes: int, method: str) -> nn.Module:
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if method == "ext_fedbn_rn10_1m":
        return ImageNetStemResNet10Lite(num_classes=num_classes)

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
    if method == "ours_fedted2":
        for idx in (3, 4, 5):
            blk = model.stage3[idx]
            assert isinstance(blk, LiteConv) and isinstance(blk.norm1, nn.GroupNorm)
            blk.norm1 = _make_ted_ibdc(blk.norm1)
    _replace_gn_with_bn(model)
    return model


def private_state_keys(model: nn.Module, method: str) -> set[str]:
    if method == "ours_shared_bn":
        return set()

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
    return {
        key
        for key in model.state_dict()
        if key in private_exact or any(key.startswith(p) for p in private_prefixes)
    }


def _configure_stateless_anchor(anchor_model: nn.Module) -> nn.Module:
    anchor_model.requires_grad_(False)
    anchor_model.train()
    for m in anchor_model.modules():
        if isinstance(m, DropPath):
            m.eval()
        elif isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.0
    return anchor_model


def train_local_fedted2(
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
    heartbeat: Callable[[int], None] | None = None,
) -> dict[str, float]:
    if method != "ours_fedted2":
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
            heartbeat=heartbeat,
        )

    cfg = TES_GASD_FROZEN
    ramp = min(1.0, max(0.0, (float(round_id) - cfg["warmup_start"]) / cfg["warmup_ramp"]))
    num_batches = max(1, len(loader) if isinstance(loader, Sized) else 8)
    # Thresholded Excess-Step Exposure: rho_k = min(1.5, max(0, (B_k - 7) / 10))
    rho_k = min(cfg["rho_max"], max(0.0, (float(num_batches) - cfg["base_batch_threshold"]) / cfg["excess_batch_scale"]))
    eff_scale = ramp * rho_k

    if eff_scale <= 0.0:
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
            heartbeat=heartbeat,
        )
        res.update({"kd_loss": 0.0, "feat_loss": 0.0, "rho_k": rho_k, "eff_scale": 0.0})
        return res

    anchor_model = _configure_stateless_anchor(copy.deepcopy(model)).to(device)
    resolved = dict(optimizer_config)
    opt_name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)
    optimizer = create_local_optimizer(opt_name, model.parameters(), resolved)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    temp = cfg["temperature"]
    lam_kd = cfg["lambda_kd"]
    lam_ft = cfg["lambda_feat"]

    model.train()
    loss_sum = 0.0
    kd_sum = 0.0
    ft_sum = 0.0
    visits = 0
    for local_epoch in range(epochs):
        if heartbeat:
            heartbeat(local_epoch)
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
            ce_loss = criterion(logits, labels)

            with torch.no_grad():
                a_feats = anchor_model.forward_features(images)  # type: ignore[operator]
                a_logits = anchor_model.classifier(a_feats)  # type: ignore[operator]

            kd_loss = (temp * temp) * F.kl_div(
                F.log_softmax(logits / temp, dim=-1),
                F.softmax(a_logits / temp, dim=-1),
                reduction="batchmean",
            )
            ft_loss = (1.0 - F.cosine_similarity(feats, a_feats, dim=-1, eps=1e-6)).mean()
            loss = ce_loss + eff_scale * (lam_kd * kd_loss + lam_ft * ft_loss)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite local loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite gradient norm")
            optimizer.step()
            n = labels.numel()
            loss_sum += float(loss.detach()) * n
            kd_sum += float(kd_loss.detach()) * n
            ft_sum += float(ft_loss.detach()) * n
            visits += n

    del optimizer, anchor_model
    denom = max(visits, 1)
    return {
        "loss": loss_sum / denom,
        "kd_loss": kd_sum / denom,
        "feat_loss": ft_sum / denom,
        "rho_k": rho_k,
        "eff_scale": eff_scale,
        "sample_visits": float(visits),
    }


def collect_mechanism_telemetry(model: nn.Module) -> dict[str, Any]:
    out: dict[str, Any] = {}
    w_means: list[float] = []
    taus: list[float] = []
    actives: list[float] = []
    for _n, m in model.named_modules():
        if isinstance(m, TEDIBDCNorm2d) and m._last_stats:
            w_means.append(m._last_stats["w_mean"])
            taus.append(m._last_stats["tau_mean"])
            actives.append(m._last_stats["active_frac_gt_2pct"])
    if w_means:
        out["ted_w_mean"] = sum(w_means) / len(w_means)
        out["ted_tau_mean"] = sum(taus) / len(taus)
        out["ted_active_frac"] = sum(actives) / len(actives)
    return out


def aggregate_shared_states(
    states: Sequence[Mapping[str, Tensor]], sample_counts: Sequence[int]
) -> OrderedDict[str, Tensor]:
    keys = tuple(states[0])
    total = sum(sample_counts)
    result: OrderedDict[str, Tensor] = OrderedDict()
    for key in keys:
        ref = states[0][key]
        if ref.is_floating_point() or ref.is_complex():
            acc = torch.zeros_like(ref, dtype=torch.float64, device="cpu")
            for state, count in zip(states, sample_counts, strict=True):
                acc.add_(state[key].detach().cpu().to(torch.float64), alpha=count / total)
            result[key] = acc.to(dtype=ref.dtype, device=ref.device)
        elif key.endswith(".num_batches_tracked"):
            result[key] = torch.stack([s[key].detach().cpu() for s in states]).amax(dim=0).to(
                dtype=ref.dtype, device=ref.device
            )
        else:
            result[key] = ref.detach().clone()
    return result
