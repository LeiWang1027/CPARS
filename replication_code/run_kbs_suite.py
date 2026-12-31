"""Unified 5-Benchmark x 14-Method Training, Telemetry & Profiling Runner for KBS Submission.

Strictly preserves `FedTED^2 v1.0` frozen status and `test_access_allowed = False` during training:
  - Tier-1 datasets (`officecaltech10`, `pacs`): loads frozen Fair-Controls JSON configs under `DCR-CNG/configs/fair_controls/`.
  - Tier-2 datasets (`domainnet10`, `camelyon17`, `fedisic2019`): uses frozen zero-tuning `build_benchmark_config`.
  - Checkpoint selection: strictly `validation_tuple` (`macro_domain_accuracy`, tie-break `worst_domain_accuracy`, `-loss`, `-round`).
  - Logs extended clinical & efficiency diagnostics: Balanced Accuracy, Macro-F1, per-block TED-IBDC gate telemetry,
    relative shared parameter drift norm, pairwise update cosine, parameter/upload-byte breakdown, MACs, and peak VRAM.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import traceback
from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dcrcng.config import load_config
from dcrcng.data.dataset import read_jsonl
from dcrcng.data.loaders import build_train_val_loaders
from dcrcng.federated.aggregation import mean_pairwise_delta_cosine, state_delta_norm
from dcrcng.federated.trainer import is_better_validation, validation_tuple
from dcrcng.hashing import atomic_write_bytes, atomic_write_json, hash_json, sha256_file
from dcrcng.optimization import round_learning_rate
from dcrcng.reproducibility import derived_seed, seed_everything

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from kbs_suite_models import (  # type: ignore[no-redef]
        HYPERPARAM_REGISTRY,
        KBS_METHOD_PAPER_NAMES,
        KBS_METHODS,
        aggregate_global_prototypes,
        build_kbs_model,
        kbs_private_state_keys,
        train_local_kbs,
    )
    from models_exp import (  # type: ignore[no-redef]
        TEDIBDCNorm2d,
        TES_GASD_FROZEN,
        aggregate_shared_states,
    )
    from train_exp import (  # type: ignore[no-redef]
        BENCHMARK_SPECS,
        FROZEN_RECIPE,
        build_benchmark_config,
        compose_state,
        cpu_state,
        save_torch,
        split_state,
    )
else:
    from .kbs_suite_models import (
        HYPERPARAM_REGISTRY,
        KBS_METHOD_PAPER_NAMES,
        KBS_METHODS,
        aggregate_global_prototypes,
        build_kbs_model,
        kbs_private_state_keys,
        train_local_kbs,
    )
    from .models_exp import (
        TEDIBDCNorm2d,
        TES_GASD_FROZEN,
        aggregate_shared_states,
    )
    from .train_exp import (
        BENCHMARK_SPECS,
        FROZEN_RECIPE,
        build_benchmark_config,
        compose_state,
        cpu_state,
        save_torch,
        split_state,
    )


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT / "DCR-CNG"

ALL_DATASETS: tuple[str, ...] = ("officecaltech10", "pacs", "domainnet10", "camelyon17", "fedisic2019")


def _resolve_manifest_path(project_root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else project_root / p


def load_unified_dataset_config(dataset: str, seed: int, workers: int) -> tuple[dict[str, Any], Path, dict[str, str]]:
    """Return `(config, project_root, hash_meta)` for any of the 5 benchmarks."""
    if dataset in {"officecaltech10", "pacs"}:
        cfg_path = PROJECT / f"configs/fair_controls/{dataset}_fedavg_base_stage3_seed{seed}.json"
        cfg = load_config(cfg_path, verify_sidecar=True, verify_data_hashes=True)
        num_cls = int(cfg["model"]["num_classes"])
        cfg["num_classes"] = num_cls
        hash_meta = {
            "config_sha256": sha256_file(cfg_path),
            "content_manifest_sha256": str(cfg["content_manifest_hash"]),
            "assignment_manifest_sha256": str(cfg["assignment_manifest_hash"]),
        }
        return cfg, PROJECT, hash_meta

    if dataset in BENCHMARK_SPECS:
        cfg = build_benchmark_config(dataset, seed, workers)
        hash_meta = {
            "content_manifest_sha256": str(cfg["content_manifest_sha256"]),
            "assignment_manifest_sha256": str(cfg["assignment_manifest_sha256"]),
        }
        return cfg, ROOT, hash_meta

    raise ValueError(f"Unsupported dataset: {dataset}")


def unified_domain_client_map(config: dict[str, Any], project_root: Path) -> dict[str, str]:
    c_path = _resolve_manifest_path(project_root, str(config["content_manifest"]))
    a_path = _resolve_manifest_path(project_root, str(config["assignment_manifest"]))
    rows = {str(r["sample_id"]): r for r in read_jsonl(c_path) if r["split"] == "train"}
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for a in read_jsonl(a_path):
        s = rows.get(str(a["sample_id"]))
        if s is not None:
            counts[str(a["client_id"])][str(s["domain"])] += 1
    out: dict[str, str] = {}
    for client, dmap in counts.items():
        dom, cnt = max(dmap.items(), key=lambda x: x[1])
        if cnt != sum(dmap.values()) or dom in out:
            raise ValueError(f"domain/client mapping not 1-to-1: {counts}")
        out[dom] = client
    if set(out) != set(config["domain_mapping"].values()):
        raise ValueError(f"domain mapping mismatch: {out}")
    return out


def collect_kbs_telemetry(model: nn.Module) -> dict[str, Any]:
    out: dict[str, Any] = {}
    w_means: list[float] = []
    taus: list[float] = []
    actives: list[float] = []
    per_block: dict[str, dict[str, float]] = {}
    for name, m in model.named_modules():
        if isinstance(m, TEDIBDCNorm2d) and m._last_stats:
            st = {k: float(v) for k, v in m._last_stats.items()}
            per_block[name] = st
            w_means.append(st["w_mean"])
            taus.append(st["tau_mean"])
            actives.append(st["active_frac_gt_2pct"])
    if w_means:
        out["ted_w_mean"] = sum(w_means) / len(w_means)
        out["ted_tau_mean"] = sum(taus) / len(taus)
        out["ted_active_frac"] = sum(actives) / len(actives)
        out["per_block"] = per_block
    return out


def _confusion_to_balanced_acc_and_f1(cm: Tensor) -> tuple[float, float]:
    """Compute Balanced Accuracy (mean recall over present true classes) and Macro-F1 from [C, C] confusion matrix."""
    cm_f = cm.to(torch.float64)
    tp = torch.diag(cm_f)
    support = cm_f.sum(dim=1)
    pred_cnt = cm_f.sum(dim=0)

    present = support > 0
    if int(present.sum().item()) > 0:
        recalls = tp[present] / support[present]
        bal_acc = float(recalls.mean().item())
    else:
        bal_acc = 0.0

    f1_mask = (support + pred_cnt) > 0
    if int(present.sum().item()) > 0:
        denom = 2.0 * tp[present] + (pred_cnt[present] - tp[present]) + (support[present] - tp[present])
        f1s = torch.where(denom > 0, (2.0 * tp[present]) / denom.clamp_min(1e-12), torch.zeros_like(denom))
        macro_f1 = float(f1s.mean().item())
    elif int(f1_mask.sum().item()) > 0:
        denom = 2.0 * tp[f1_mask] + (pred_cnt[f1_mask] - tp[f1_mask]) + (support[f1_mask] - tp[f1_mask])
        f1s = torch.where(denom > 0, (2.0 * tp[f1_mask]) / denom.clamp_min(1e-12), torch.zeros_like(denom))
        macro_f1 = float(f1s.mean().item())
    else:
        macro_f1 = 0.0
    return bal_acc, macro_f1


@torch.no_grad()
def evaluate_composed_kbs(
    model: nn.Module,
    method: str,
    priv_keys: set[str],
    shared: Mapping[str, Tensor],
    private_by_client: Mapping[str, Mapping[str, Tensor]],
    all_keys: list[str],
    loaders: dict[str, Any],
    domain_clients: Mapping[str, str],
    device: torch.device,
    num_classes: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not loaders:
        raise ValueError("evaluation loaders cannot be empty")
    criterion = nn.CrossEntropyLoss(reduction="sum")

    per_domain_acc: dict[str, float] = {}
    per_domain_bal_acc: dict[str, float] = {}
    per_domain_f1: dict[str, float] = {}
    domain_counts: dict[str, int] = {}
    domain_tele: dict[str, Any] = {}

    pooled_cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    zero_private = len(priv_keys) == 0
    if zero_private:
        model.load_state_dict(compose_state(shared, {}, all_keys), strict=True)
        model.eval()

    for dom, loader in sorted(loaders.items()):
        if not zero_private:
            client = domain_clients[dom]
            model.load_state_dict(compose_state(shared, private_by_client[client], all_keys), strict=True)
            model.eval()

        dom_cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
        dom_loss = 0.0
        dom_correct = 0
        dom_count = 0

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite evaluation logits")
            dom_loss += float(criterion(logits, labels))
            preds = logits.argmax(1)
            dom_correct += int((preds == labels).sum())
            dom_count += int(labels.numel())
            idx = (labels.detach().cpu().long() * num_classes + preds.detach().cpu().long()).view(-1)
            dom_cm.view(-1).scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.long))

        if dom_count == 0:
            raise ValueError(f"empty evaluation domain: {dom}")

        per_domain_acc[dom] = dom_correct / dom_count
        bal_d, f1_d = _confusion_to_balanced_acc_and_f1(dom_cm)
        per_domain_bal_acc[dom] = bal_d
        per_domain_f1[dom] = f1_d
        domain_counts[dom] = dom_count
        pooled_cm.add_(dom_cm)
        total_loss += dom_loss
        total_correct += dom_correct
        total_count += dom_count
        domain_tele[dom] = collect_kbs_telemetry(model)

    acc_vals = list(per_domain_acc.values())
    bal_vals = list(per_domain_bal_acc.values())
    f1_vals = list(per_domain_f1.values())
    pooled_bal_acc, pooled_f1 = _confusion_to_balanced_acc_and_f1(pooled_cm)

    agg_tele: dict[str, Any] = {"by_domain": domain_tele}
    for f in ("ted_w_mean", "ted_tau_mean", "ted_active_frac"):
        fv = [t[f] for t in domain_tele.values() if f in t]
        if fv:
            agg_tele[f] = sum(fv) / len(fv)

    return {
        "loss": total_loss / total_count,
        "per_domain_accuracy": per_domain_acc,
        "macro_domain_accuracy": sum(acc_vals) / len(acc_vals),
        "worst_domain_accuracy": min(acc_vals),
        "pooled_accuracy": total_correct / total_count,
        "per_domain_balanced_accuracy": per_domain_bal_acc,
        "macro_domain_balanced_accuracy": sum(bal_vals) / len(bal_vals),
        "worst_domain_balanced_accuracy": min(bal_vals),
        "pooled_balanced_accuracy": pooled_bal_acc,
        "per_domain_macro_f1": per_domain_f1,
        "macro_domain_f1": sum(f1_vals) / len(f1_vals),
        "pooled_macro_f1": pooled_f1,
        "sample_count": total_count,
        "domain_sample_count": domain_counts,
    }, agg_tele


@torch.no_grad()
def profile_model_complexity_and_comm(
    model: nn.Module,
    method: str,
    priv_keys: set[str],
    num_classes: int,
    device: torch.device,
    image_size: int = 224,
) -> dict[str, Any]:
    """Compute exact parameter counts, shared FP32 upload bytes/round, Conv+Linear MACs, and single-batch latency."""
    sd = model.state_dict()
    total_params = sum(p.numel() for p in model.parameters())
    shared_param_tensors = [v for k, v in sd.items() if k not in priv_keys]
    priv_param_tensors = [v for k, v in sd.items() if k in priv_keys]

    shared_elements = sum(t.numel() for t in shared_param_tensors)
    private_elements = sum(t.numel() for t in priv_param_tensors)
    shared_upload_bytes = 0 if method == "local_only" else sum(t.numel() * t.element_size() for t in shared_param_tensors)
    extra_proto_bytes = (num_classes * 192 * 4) if method == "fedproto" else 0

    macs = 0
    hooks = []

    def _conv_hook(m: nn.Conv2d, inp: tuple[Tensor, ...], out: Tensor) -> None:
        nonlocal macs
        # out shape: [B, C_out, H_out, W_out]
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
        macs += int(c_out * h_out * w_out * (m.in_channels // m.groups) * k_h * k_w)

    def _lin_hook(m: nn.Linear, inp: tuple[Tensor, ...], out: Tensor) -> None:
        nonlocal macs
        macs += int(m.in_features * m.out_features)

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_lin_hook))

    was_training = model.training
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    _ = model(dummy)
    for h in hooks:
        h.remove()

    # Measure inference latency (batch=32, 10 timed iterations after 3 warmup)
    dummy_b32 = torch.randn(32, 3, image_size, image_size, device=device)
    for _ in range(3):
        _ = model(dummy_b32)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        _ = model(dummy_b32)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    latency_ms_per_img = elapsed_ms / (iters * 32.0)

    model.train(was_training)
    return {
        "total_parameters": int(total_params),
        "shared_state_elements": int(shared_elements),
        "private_state_elements": int(private_elements),
        "shared_upload_bytes_per_round": int(shared_upload_bytes),
        "extra_payload_bytes_per_round": int(extra_proto_bytes),
        "total_upload_mib_per_round": float((shared_upload_bytes + extra_proto_bytes) / (1024.0 * 1024.0)),
        "total_upload_mb_decimal_per_round": float((shared_upload_bytes + extra_proto_bytes) / 1e6),
        "macs_224x224": int(macs),
        "macs_millions": float(macs / 1e6),
        "eval_latency_ms_per_image_b32": float(latency_ms_per_img),
    }


def summarize_kbs_campaign(root: Path) -> None:
    plan_path = root / "study_plan.json"
    if not plan_path.exists():
        return
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for p in sorted((root / "runs").glob("*/result.json")):
        res = json.loads(p.read_text(encoding="utf-8"))
        hist = json.loads((p.parent / "metrics.json").read_text(encoding="utf-8"))
        l20 = hist[-20:]
        prof = res.get("hardware_profile", {})
        records.append({
            "order": res["identity"]["order"],
            "batch": res["identity"].get("batch", "custom"),
            "dataset": res["identity"]["dataset"],
            "seed": res["identity"]["seed"],
            "method": res["method"],
            "paper_name": res["paper_name"],
            "total_params": res["total_parameters"],
            "upload_mib": prof.get("total_upload_mib_per_round", 0.0),
            "macs_m": prof.get("macs_millions", 0.0),
            "peak_vram_mb": res.get("peak_train_vram_mb", 0.0),
            "macro_pct": 100.0 * float(res["macro_domain_accuracy"]),
            "pooled_pct": 100.0 * float(res["pooled_accuracy"]),
            "worst_pct": 100.0 * float(res["worst_domain_accuracy"]),
            "bal_acc_macro_pct": 100.0 * float(res.get("macro_domain_balanced_accuracy", 0.0)),
            "bal_acc_pooled_pct": 100.0 * float(res.get("pooled_balanced_accuracy", 0.0)),
            "f1_macro_pct": 100.0 * float(res.get("macro_domain_f1", 0.0)),
            "per_domain": {k: 100.0 * float(v) for k, v in res["per_domain_accuracy"].items()},
            "best_round": int(res["best_round"]),
            "last20_macro_pct": 100.0 * statistics.mean(float(x["macro_domain_accuracy"]) for x in l20),
            "cos_last20": statistics.mean(float(x["client_delta_mean_pairwise_cosine"]) for x in l20),
            "drift_ratio_last20": statistics.mean(float(x.get("mean_client_rel_drift", 0.0)) for x in l20),
            "train_wall_sec": float(res["training_wall_seconds"]),
        })

    if records:
        flat = []
        for r in records:
            row = {k: v for k, v in r.items() if k != "per_domain"}
            for d, val in sorted(r["per_domain"].items()):
                row[f"dom_{d}_pct"] = val
            flat.append(row)
        fnames: list[str] = []
        for row in flat:
            for k in row:
                if k not in fnames:
                    fnames.append(k)
        import io
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fnames)
        w.writeheader()
        w.writerows(flat)
        atomic_write_bytes(root / "run_results.csv", buf.getvalue().encode("utf-8"))

    lines = [
        f"# KBS Baseline & Factorial Ablation Suite Report (`{plan.get('study_id', root.name)}`)",
        "",
        f"Completed **{len(records)} / {len(plan['runs'])}** runs. Zero test-split access during training (`test_access_allowed=False`).",
        "",
        "| Dataset | Method | Params | Upload/Rnd | n | VAL Macro (%) | VAL Worst (%) | VAL Bal-Acc (%) | VAL Macro-F1 (%) | Last-20 (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    seen_pairs: list[tuple[str, str]] = []
    for r in plan["runs"]:
        pair = (str(r["dataset"]), str(r["method"]))
        if pair not in seen_pairs:
            seen_pairs.append(pair)
    for ds, m in seen_pairs:
        sel = [r for r in records if r["dataset"] == ds and r["method"] == m]
        if not sel:
            continue
        mac_m = statistics.mean(r["macro_pct"] for r in sel)
        mac_sd = f" ± {statistics.stdev(r['macro_pct'] for r in sel):.2f}" if len(sel) > 1 else ""
        wst_m = statistics.mean(r["worst_pct"] for r in sel)
        bal_m = statistics.mean(r["bal_acc_macro_pct"] for r in sel)
        f1_m = statistics.mean(r["f1_macro_pct"] for r in sel)
        l20_m = statistics.mean(r["last20_macro_pct"] for r in sel)
        pm_m = sel[0]["total_params"] / 1e6
        up_mib = sel[0]["upload_mib"]
        lines.append(
            f"| `{ds}` | {KBS_METHOD_PAPER_NAMES[m]} | `{pm_m:.3f}M` | `{up_mib:.2f} MiB` | {len(sel)} | "
            f"**{mac_m:.2f}{mac_sd}** | **{wst_m:.2f}** | {bal_m:.2f} | {f1_m:.2f} | {l20_m:.2f} |"
        )
    atomic_write_bytes(root / "REPORT.md", ("\n".join(lines) + "\n").encode("utf-8"))


def train_one_kbs_run(
    model: nn.Module,
    method: str,
    train_loaders: dict[str, Any],
    val_loaders: dict[str, Any],
    counts: dict[str, int],
    config: dict[str, Any],
    directory: Path,
    identity: dict[str, Any],
    device: torch.device,
    domain_clients: dict[str, str],
    *,
    deadline: float,
) -> bool:
    directory.mkdir(parents=True, exist_ok=True)
    all_keys = list(model.state_dict())
    priv_keys = kbs_private_state_keys(model, method)
    num_classes = int(config["num_classes"])
    rounds = int(config["global_rounds"])
    local_epochs = int(config["local_epochs"])
    clients = sorted(train_loaders)

    model.to(device)
    hw_profile = profile_model_complexity_and_comm(
        model, method, priv_keys, num_classes, device, image_size=int(config["image_size"])
    )
    atomic_write_json(directory / "profile.json", hw_profile)

    last_path = directory / "last.pt"
    history: list[dict[str, Any]] = []
    best: tuple[float, float, float, int] | None = None
    best_shared: OrderedDict[str, Tensor] | None = None
    best_private: dict[str, OrderedDict[str, Tensor]] = {}
    prev_by_client: dict[str, OrderedDict[str, Tensor]] = {}
    global_prototypes: dict[int, Tensor] = {}

    if last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        if ckpt["identity"] != identity:
            raise ValueError("resume identity mismatch")
        history = ckpt["history"]
        best = tuple(ckpt["best"]) if ckpt["best"] is not None else None
        best_shared = OrderedDict(ckpt["best_shared"]) if ckpt["best_shared"] is not None else None
        best_private = {c: OrderedDict(s) for c, s in ckpt["best_private"].items()}
        private_by_client = {c: OrderedDict(s) for c, s in ckpt["private_by_client"].items()}
        current_shared = OrderedDict(ckpt["shared_state"])
        prev_by_client = {c: OrderedDict(s) for c, s in ckpt.get("prev_by_client", {}).items()}
        global_prototypes = {int(k): v.cpu() for k, v in ckpt.get("global_prototypes", {}).items()}
    else:
        init_sd = cpu_state(model)
        current_shared, init_priv = split_state(init_sd, priv_keys)
        private_by_client = {c: OrderedDict(init_priv) for c in clients}

    start = len(history)
    weights = [counts[c] for c in clients]
    total_w = sum(weights)
    shared_param_names = sorted(n for n, _ in model.named_parameters() if n not in priv_keys)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for round_id in range(start, rounds):
        if time.time() >= deadline:
            return False
        began = time.monotonic()
        local_states: list[OrderedDict[str, Tensor]] = []
        local_private: dict[str, OrderedDict[str, Tensor]] = {}
        c_stats: list[dict[str, Any]] = []
        client_rel_drifts: list[float] = []
        proto_list: list[dict[int, Tensor]] = []
        proto_cnt_list: list[dict[int, int]] = []

        lr = round_learning_rate(float(config["optimizer"]["lr"]), round_id, rounds, config["scheduler"])
        global_norm_sq = sum(
            float(current_shared[n].float().pow(2).sum().item())
            for n in shared_param_names
            if n in current_shared
        )
        global_norm = global_norm_sq ** 0.5

        for client in clients:
            start_composed = compose_state(current_shared, private_by_client[client], all_keys)
            model.load_state_dict(start_composed, strict=True)
            seed_everything(derived_seed(int(config["training_seed"]), "client_round", round_id, client))
            st = train_local_kbs(
                model,
                train_loaders[client],
                method=method,
                device=device,
                epochs=local_epochs,
                lr=lr,
                optimizer_config=config["optimizer"],
                label_smoothing=float(config["regularization"]["label_smoothing"]),
                grad_clip_norm=float(config["regularization"]["grad_clip_norm"]),
                global_seed=int(config["training_seed"]),
                round_id=round_id,
                client_id=client,
                priv_keys=priv_keys,
                prev_client_state=prev_by_client.get(client),
                global_prototypes=global_prototypes if method == "fedproto" else None,
                num_classes=num_classes,
            )
            c_stats.append(st)
            end_full_cpu = cpu_state(model)
            if method in {"moon", "combo_fedbn_moon"}:
                prev_by_client[client] = OrderedDict((k, v.clone()) for k, v in end_full_cpu.items())
            if method == "fedproto":
                proto_list.append(st["local_prototypes"])
                proto_cnt_list.append(st["local_proto_counts"])

            s_out, p_out = split_state(end_full_cpu, priv_keys)
            local_states.append(s_out)
            local_private[client] = p_out

            if shared_param_names and global_norm > 0.0:
                diff_sq = sum(
                    float((s_out[n].float() - current_shared[n].float()).pow(2).sum().item())
                    for n in shared_param_names
                    if n in s_out
                )
                client_rel_drifts.append((diff_sq ** 0.5) / (global_norm + 1e-12))
            else:
                client_rel_drifts.append(0.0)

        prev_shared = current_shared
        current_shared = aggregate_shared_states(local_states, weights) if local_states and len(local_states[0]) > 0 else OrderedDict()
        private_by_client = local_private
        if method == "fedproto" and proto_list:
            global_prototypes = aggregate_global_prototypes(proto_list, proto_cnt_list)

        val_metrics, round_tele = evaluate_composed_kbs(
            model, method, priv_keys, current_shared, private_by_client, all_keys,
            val_loaders, domain_clients, device, num_classes,
        )

        if shared_param_names:
            before = {n: prev_shared[n] for n in shared_param_names if n in prev_shared}
            after = {n: current_shared[n] for n in shared_param_names if n in current_shared}
            g_upd_norm = state_delta_norm(before, after) if before else 0.0
            cos_sim = mean_pairwise_delta_cosine(
                after,
                [{n: s[n] for n in shared_param_names if n in s} for s in local_states],
            )
        else:
            g_upd_norm = 0.0
            cos_sim = 0.0

        record: dict[str, Any] = {
            "round": round_id,
            "learning_rate": lr,
            **val_metrics,
            "global_update_norm": g_upd_norm,
            "client_delta_mean_pairwise_cosine": cos_sim,
            "mean_client_rel_drift": sum(d * w for d, w in zip(client_rel_drifts, weights, strict=True)) / total_w,
            "train_loss": sum(float(s.get("loss", 0.0)) * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "kd_loss": sum(float(s.get("kd_loss", 0.0)) * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "feat_loss": sum(float(s.get("feat_loss", 0.0)) * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "prox_term": sum(float(s.get("prox_term", 0.0)) * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "moon_con_loss": sum(float(s.get("moon_con_loss", 0.0)) * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "proto_loss": sum(float(s.get("proto_loss", 0.0)) * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "telemetry": {k: v for k, v in round_tele.items() if k != "by_domain"},
        }
        if is_better_validation(record, best):
            best = validation_tuple(record)
            best_shared = OrderedDict(current_shared)
            best_private = {c: OrderedDict(s) for c, s in private_by_client.items()}
        assert best is not None and best_shared is not None
        record["round_wall_seconds"] = time.monotonic() - began
        history.append(record)

        ckpt_payload: dict[str, Any] = {
            "identity": identity,
            "round": round_id,
            "shared_state": current_shared,
            "private_by_client": private_by_client,
            "history": history,
            "best": list(best),
            "best_shared": best_shared,
            "best_private": best_private,
            "method": method,
        }
        if prev_by_client:
            ckpt_payload["prev_by_client"] = prev_by_client
        if global_prototypes:
            ckpt_payload["global_prototypes"] = global_prototypes
        save_torch(last_path, ckpt_payload)
        atomic_write_json(directory / "metrics.json", history)
        print(json.dumps({
            "run": directory.name,
            "round": round_id + 1,
            "method": method,
            "val_macro": round(record["macro_domain_accuracy"], 4),
            "best_macro": round(best[0], 4),
            "worst": round(record["worst_domain_accuracy"], 4),
            "bal_acc": round(record["macro_domain_balanced_accuracy"], 4),
            "sec": round(record["round_wall_seconds"], 1),
        }), flush=True)

    assert best is not None and best_shared is not None
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    final_metrics, final_tele = evaluate_composed_kbs(
        model, method, priv_keys, best_shared, best_private, all_keys,
        val_loaders, domain_clients, device, num_classes,
    )
    save_torch(directory / "best_val.pt", {
        "identity": identity,
        "round": -best[3],
        "shared_state": best_shared,
        "private_by_client": best_private,
        "method": method,
        "selection": "validation_only",
    })
    res = {
        "identity": identity,
        "method": method,
        "paper_name": KBS_METHOD_PAPER_NAMES[method],
        "hyperparameters": HYPERPARAM_REGISTRY[method],
        "total_parameters": hw_profile["total_parameters"],
        "hardware_profile": hw_profile,
        "peak_train_vram_mb": peak_vram_mb,
        "split": "val",
        "confirmatory_eligible": identity["dataset"] in {"domainnet10", "camelyon17", "fedisic2019"},
        "test_accessed_by_this_campaign": False,
        "best_round": -best[3],
        **final_metrics,
        "telemetry": final_tele,
        "rounds_completed": rounds,
        "training_wall_seconds": sum(float(r["round_wall_seconds"]) for r in history),
        "checkpoint_sha256": sha256_file(directory / "best_val.pt"),
    }
    atomic_write_json(directory / "result.json", res)
    # Remove intermediate last.pt once best_val.pt & result.json are safely persisted to save SSD space across 200+ runs
    if last_path.exists():
        last_path.unlink()
    return True


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _try_claim_run(directory: Path, gpu: int) -> bool:
    """Atomically claim `directory` for this worker process; reclaim if previous claiming PID died."""
    if (directory / "result.json").exists():
        return False
    claim_path = directory / "claimed.json"
    payload = {"pid": os.getpid(), "gpu": int(gpu), "claimed_at": time.time()}
    try:
        atomic_write_json(claim_path, payload, exclusive=True)
        return True
    except FileExistsError:
        if (directory / "result.json").exists():
            return False
        try:
            existing = json.loads(claim_path.read_text(encoding="utf-8"))
            old_pid = int(existing.get("pid", -1))
        except Exception:
            old_pid = -1
        if old_pid == os.getpid():
            return True
        if _pid_is_alive(old_pid):
            return False
        # Previous worker died mid-run -> reclaim and resume from last.pt
        atomic_write_json(claim_path, {**payload, "reclaimed_from_dead_pid": old_pid})
        return True


def _maybe_trigger_batch_guarded_test(
    campaign_dir: Path, plan: dict[str, Any], batch_name: str, eval_output: Path, gpu: int
) -> None:
    if not batch_name:
        return
    batch_rows = [r for r in plan["runs"] if str(r.get("batch", "")) == batch_name]
    if not batch_rows:
        return
    for r in batch_rows:
        rname = f"{int(r['order']):03d}_{r['dataset']}_seed{r['seed']}_{r['method']}"
        if not (campaign_dir / "runs" / rname / "result.json").exists():
            return
    lock_path = campaign_dir / "eval_locks" / f"{batch_name}_test_eval.lock.json"
    try:
        atomic_write_json(
            lock_path,
            {"batch": batch_name, "pid": os.getpid(), "gpu": int(gpu), "triggered_at": time.time()},
            exclusive=True,
        )
    except FileExistsError:
        return
    import subprocess
    eval_script = HERE / "eval_kbs_suite_guarded_test.py"
    cmd = [
        sys.executable,
        str(eval_script),
        "--campaign-dirs",
        str(campaign_dir),
        "--output",
        str(eval_output),
        "--gpu",
        str(gpu),
    ]
    print(f"BATCH_COMPLETE [{batch_name}] -> Running guarded TEST evaluation: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--runs-json", type=Path, default=None, help="Optional explicit ordered list of run specs")
    parser.add_argument("--datasets", type=str, default=",".join(ALL_DATASETS))
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--methods", type=str, default=",".join(KBS_METHODS[:4]))
    parser.add_argument("--study-id", type=str, default="kbs-baseline-ablation-suite-20261214")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-hours", type=float, default=96.0)
    parser.add_argument("--shared-queue", action="store_true", help="Enable multi-GPU atomic run claiming")
    parser.add_argument("--auto-eval-output", type=Path, default=None, help="Run guarded TEST eval as each batch completes")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    eval_out = args.auto_eval_output.resolve() if args.auto_eval_output is not None else None

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    plan_path = args.output / "study_plan.json"

    if (args.resume or args.shared_queue) and plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        if args.runs_json is not None:
            raw_specs = json.loads(args.runs_json.read_text(encoding="utf-8"))
            for idx, sp in enumerate(raw_specs, 1):
                ds = str(sp["dataset"])
                seed = int(sp["seed"])
                m = str(sp["method"])
                if ds not in ALL_DATASETS:
                    raise ValueError(f"Unknown dataset in runs-json: {ds}")
                if m not in KBS_METHODS:
                    raise ValueError(f"Unknown method in runs-json: {m}")
                _, _, hmeta = load_unified_dataset_config(ds, seed, args.workers)
                rows.append({
                    "order": idx,
                    "batch": str(sp.get("batch", "custom")),
                    "dataset": ds,
                    "seed": seed,
                    "method": m,
                    **hmeta,
                })
        else:
            datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
            seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
            methods = [x.strip() for x in args.methods.split(",") if x.strip()]
            for ds in datasets:
                if ds not in ALL_DATASETS:
                    raise ValueError(f"Unknown dataset: {ds}")
            for m in methods:
                if m not in KBS_METHODS:
                    raise ValueError(f"Unknown method: {m}")
            order = 0
            for seed in seeds:
                for ds in datasets:
                    _, _, hmeta = load_unified_dataset_config(ds, seed, args.workers)
                    for m in methods:
                        order += 1
                        rows.append({
                            "order": order,
                            "batch": "cli",
                            "dataset": ds,
                            "seed": seed,
                            "method": m,
                            **hmeta,
                        })
        plan = {
            "study_id": args.study_id,
            "rounds": int(args.rounds),
            "workers": int(args.workers),
            "max_active_hours": float(args.max_hours),
            "frozen_recipe": FROZEN_RECIPE,
            "tes_gasd_frozen": TES_GASD_FROZEN,
            "hyperparam_registry": HYPERPARAM_REGISTRY,
            "test_access_allowed": False,
            "runs": rows,
        }
        try:
            atomic_write_json(plan_path, plan, exclusive=True)
        except FileExistsError:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))

    fingerprint = hash_json(plan)
    worker_status_path = args.output / f"worker_gpu{args.gpu}_status.json"
    status_path = args.output / "campaign_status.json"
    started = time.time()
    deadline = started + float(plan["max_active_hours"]) * 3600.0
    my_completed = 0

    def _count_global_completed() -> int:
        return len(list((args.output / "runs").glob("*/result.json")))

    def set_status(phase: str, **extra: Any) -> None:
        g_done = _count_global_completed()
        payload = {
            "status": phase,
            "pid": os.getpid(),
            "gpu": int(args.gpu),
            "plan_sha256": fingerprint,
            "worker_completed_runs": my_completed,
            "completed_runs": g_done,
            "total_runs": len(plan["runs"]),
            "active_seconds": time.time() - started,
            "updated_at": time.time(),
            **extra,
        }
        atomic_write_json(worker_status_path, payload)
        atomic_write_json(status_path, payload)

    try:
        summarize_kbs_campaign(args.output)
        for row in plan["runs"]:
            pause_file = args.output / "pause_after_batch.json"
            if pause_file.exists():
                p_cfg = json.loads(pause_file.read_text(encoding="utf-8"))
                allowed = set(p_cfg.get("allowed_batches", []))
                if allowed and str(row.get("batch", "")) not in allowed:
                    continue
            name = f"{int(row['order']):03d}_{row['dataset']}_seed{row['seed']}_{row['method']}"
            directory = args.output / "runs" / name
            identity = {**row, "study_plan_sha256": fingerprint}
            if (directory / "result.json").exists():
                continue
            if args.shared_queue and not _try_claim_run(directory, args.gpu):
                continue

            cfg, proj_root, _ = load_unified_dataset_config(row["dataset"], int(row["seed"]), int(plan["workers"]))
            cfg["global_rounds"] = int(plan["rounds"])
            seed_everything(int(row["seed"]), deterministic=True)
            model = build_kbs_model(int(cfg["num_classes"]), row["method"]).to(device)
            train_ld, val_ld, counts = build_train_val_loaders(cfg, proj_root, num_workers_override=int(plan["workers"]))
            dmap = unified_domain_client_map(cfg, proj_root)

            set_status(
                "running",
                active_run=name,
                batch=row.get("batch", ""),
                dataset=row["dataset"],
                method=row["method"],
                seed=row["seed"],
            )
            print(f"START [GPU {args.gpu}] {name} ({KBS_METHOD_PAPER_NAMES[row['method']]})", flush=True)
            ok = train_one_kbs_run(
                model, row["method"], train_ld, val_ld, counts, cfg,
                directory, identity, device, dmap, deadline=deadline,
            )
            if not ok:
                set_status("budget_stopped", active_run=name)
                return

            my_completed += 1
            summarize_kbs_campaign(args.output)
            del model, train_ld, val_ld
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if eval_out is not None:
                _maybe_trigger_batch_guarded_test(args.output, plan, str(row.get("batch", "")), eval_out, args.gpu)

        summarize_kbs_campaign(args.output)
        if eval_out is not None:
            for bname in ("batch1", "batch2", "batch3", "cli", "custom"):
                _maybe_trigger_batch_guarded_test(args.output, plan, bname, eval_out, args.gpu)
        set_status("complete")
    except BaseException as err:
        set_status("failed", error=str(err), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
