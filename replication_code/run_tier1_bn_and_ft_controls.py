"""Tier-1 Development-Only (`Zero TEST Access`) BN-Recalibration & Post-PBN Short Local Fine-Tuning Controls.

Addresses pre-submission external review recommendations strictly on the 5 Tier-1 development benchmarks
(`officecaltech10`, `pacs`, `camelyon17`, `fedisic2019`, `domainnet10` x seeds `{45, 46, 47}`, `test_access_allowed = False`):
  1. `SBN_LocalStat` (Training-only local BN running-statistics recalibration of locked `A_shared_bn` checkpoints):
     - Keeps all shared weights and shared BN affine `(gamma, beta)` 100% frozen.
     - Computes one-pass cumulative local BN running statistics (`momentum = None`) on each silo's `train` split ONLY
       (zero gradient steps, zero `VAL` or `TEST` access during calibration), then evaluates once on `VAL`.
     - Cleanly separates statistical moment recalibration from in-training local BN + private affine adaptation (`PBN`).
  2. `PBN_FT_Head` & `PBN_FT_Full` (Matched 1-round = 5-local-epoch post-`PBN` local fine-tuning from locked `B_private_bn`):
     - `PBN_FT_Head`: Freezes converged `PBN` backbone & local BN (`52.8 KB` private state, identical to `FedPer`) and
       adapts each silo's linear classifier `(U_k, b_k)` for `E_ft = 5` local epochs on `train` (`lr = 0.1 * base_lr`,
       cosine decay over 5 epochs, identical AdamW/label-smoothing/clipping), evaluated at fixed epoch 5 on `VAL`.
     - `PBN_FT_Full`: Updates all local parameters (`Motley`-style full-model fine-tuning; `3,746 KB` private state/silo)
       for `E_ft = 5` local epochs on `train` under the same schedule, evaluated at fixed epoch 5 on `VAL`.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dcrcng.data.dataset import ManifestDataset, read_jsonl
from dcrcng.data.transforms import evaluation_transform
from dcrcng.hashing import atomic_write_json, sha256_file
from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed, seed_everything

from fedarc import eval_bn_for_singleton_batch
from kbs_scheme2a_protocol import DEV_5_DATASETS, SCHEME2A_SEEDS, build_scheme2a_model
from run_feds3a_bakeoff import _score_stream
from run_kbs_scheme2a import (
    _build_eval_split_loaders,
    _resolve_manifest_path,
    build_deterministic_scheme2a_loaders,
    evaluate_scheme2a_split,
    load_scheme2a_dataset_config,
    scheme2a_domain_client_map,
)
from train_exp import compose_state


def _dl_random_effects(means: list[float], sds: list[float], n: int = 3) -> dict[str, float]:
    yi = np.asarray(means, dtype=np.float64)
    vi = np.maximum((np.asarray(sds, dtype=np.float64) ** 2) / float(n), 1e-10)
    wi = 1.0 / vi
    mu_fe = float(np.sum(wi * yi) / np.sum(wi))
    q = float(np.sum(wi * ((yi - mu_fe) ** 2)))
    df = max(1, len(yi) - 1)
    c_val = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
    tau2 = max(0.0, (q - df) / c_val) if c_val > 0 else 0.0
    wi_re = 1.0 / (vi + tau2)
    mu_re = float(np.sum(wi_re * yi) / np.sum(wi_re))
    se_re = math.sqrt(1.0 / float(np.sum(wi_re)))
    i2 = max(0.0, 100.0 * (q - df) / q) if q > 0 else 0.0
    return {
        "pooled_mean_pp": mu_re,
        "ci95_lo_pp": mu_re - 1.96 * se_re,
        "ci95_hi_pp": mu_re + 1.96 * se_re,
        "tau_pp": math.sqrt(tau2),
        "Q": q,
        "df": float(df),
        "I2_pct": i2,
    }


def _find_completed_runs(study_roots: list[Path]) -> dict[tuple[str, int, str], tuple[dict[str, Any], Path]]:
    found: dict[tuple[str, int, str], tuple[dict[str, Any], Path]] = {}
    for root in study_roots:
        runs_dir = root / "runs" if (root / "runs").is_dir() else root
        for res_p in sorted(runs_dir.glob("*/result.json")):
            obj = json.loads(res_p.read_text(encoding="utf-8"))
            if obj.get("status") != "completed":
                continue
            ds = str(obj["dataset"])
            sd = int(obj["seed"])
            arm = str(obj["arm"])
            if ds in DEV_5_DATASETS and arm in {"A_shared_bn", "B_private_bn"}:
                ckpt_p = res_p.parent / "selected_val_checkpoint.pt"
                if not ckpt_p.is_file():
                    ckpt_p = Path(str(obj["selected_checkpoint_path"]))
                if ckpt_p.is_file():
                    found[(ds, sd, arm)] = (obj, ckpt_p)
    return found


def _build_clean_train_eval_loaders(
    rows_train_only: list[dict[str, Any]],
    domains: list[str],
    data_root: Path,
    image_size: int,
    batch_size: int,
) -> dict[str, DataLoader]:
    """Deterministic unaugmented `train`-split loaders (`split == 'train'` ONLY) for exact BN moment recalibration."""
    # Remap tag in memory to 'val' solely for ManifestDataset's split-string check on already-filtered train rows
    remapped = [{**r, "split": "val"} for r in rows_train_only if r["split"] == "train"]
    return _build_eval_split_loaders(
        remapped,
        split_name="val",
        domains=domains,
        data_root=data_root,
        image_size=image_size,
        batch_size=batch_size,
        cache_in_ram=True,
    )


@torch.no_grad()
def _eval_sbn_local_stat_recalibration(
    model: nn.Module,
    shared_state: OrderedDict[str, Tensor],
    all_keys: list[str],
    clean_train_by_dom: dict[str, DataLoader],
    aug_train_by_cid: dict[str, Any],
    val_loaders: dict[str, DataLoader],
    domain_clients: dict[str, str],
    *,
    num_classes: int,
    seed: int,
    use_augmented_train: bool,
    device: torch.device,
) -> dict[str, Any]:
    z_pred_dom: dict[str, Tensor] = {}
    y_dom: dict[str, Tensor] = {}
    sup_dom: dict[str, Tensor] = {}

    for dom in sorted(val_loaders):
        cid = domain_clients[dom]
        model.load_state_dict(compose_state(shared_state, {}, all_keys), strict=True)
        model.requires_grad_(False)
        model.eval()
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.reset_running_stats()
                m.momentum = None
                m.train(True)

        if use_augmented_train:
            ldr = aug_train_by_cid[cid]
            ldr.sampler.generator.manual_seed(derived_seed(seed, "sbn_bn_recal_aug", cid))
            for images, labels in ldr:
                bsz = int(labels.size(0))
                if bsz <= 1:
                    continue
                _ = model(images.to(device, non_blocking=True))
        else:
            for images, labels in clean_train_by_dom[dom]:
                bsz = int(labels.size(0))
                if bsz <= 1:
                    continue
                _ = model(images.to(device, non_blocking=True))

        model.eval()
        zp_list: list[Tensor] = []
        yl_list: list[Tensor] = []
        for images, labels in val_loaders[dom]:
            if labels.numel() == 0:
                continue
            zp_list.append(model(images.to(device, non_blocking=True)).detach().cpu())
            yl_list.append(labels.detach().cpu().long())
        z_pred_dom[dom] = torch.cat(zp_list, dim=0)
        y_c = torch.cat(yl_list, dim=0)
        y_dom[dom] = y_c
        sup_dom[dom] = torch.bincount(y_c, minlength=num_classes) > 0

    sc, _ = _score_stream(z_pred_dom, y_dom, sup_dom, num_classes)
    return sc


def _eval_pbn_short_finetune(
    arm_mode: str,  # "head_only" or "full_model"
    shared_state: OrderedDict[str, Tensor],
    private_states: dict[str, OrderedDict[str, Tensor]],
    all_keys: list[str],
    train_loaders: dict[str, Any],
    val_loaders: dict[str, DataLoader],
    domain_clients: dict[str, str],
    *,
    num_classes: int,
    seed: int,
    cfg: dict[str, Any],
    ft_epochs: int,
    ft_lr_ratio: float,
    device: torch.device,
) -> dict[int, dict[str, Any]]:
    """Fine-tune locked `PBN` locally on `train` for `ft_epochs` (recording epoch-1 and final `ft_epochs` on `VAL`)."""
    base_lr = float(cfg["optimizer"]["lr"]) * float(ft_lr_ratio)
    min_lr = base_lr * 0.01
    label_smoothing = float(cfg["regularization"]["label_smoothing"])
    grad_clip_norm = float(cfg["regularization"]["grad_clip_norm"])
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    snap_epochs = sorted({1, int(ft_epochs)})
    z_by_ep_dom: dict[int, dict[str, Tensor]] = {ep: {} for ep in snap_epochs}
    y_dom: dict[str, Tensor] = {}
    sup_dom: dict[str, Tensor] = {}

    model = build_scheme2a_model("B_private_bn", num_classes).to(device)

    for dom in sorted(val_loaders):
        cid = domain_clients[dom]
        model.load_state_dict(compose_state(shared_state, private_states[cid], all_keys), strict=True)
        seed_everything(derived_seed(seed, f"pbn_ft_{arm_mode}", cid), deterministic=True)

        if arm_mode == "head_only":
            model.requires_grad_(False)
            model.base.classifier.requires_grad_(True)
            trainable_params = [p for p in model.base.classifier.parameters() if p.requires_grad]
        elif arm_mode == "full_model":
            model.requires_grad_(True)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
        else:
            raise ValueError(arm_mode)

        opt_cfg = dict(cfg["optimizer"])
        opt_name = str(opt_cfg.pop("name"))
        opt_cfg["lr"] = base_lr
        optimizer = create_local_optimizer(opt_name, trainable_params, opt_cfg)

        ldr = train_loaders[cid]
        for ep_idx in range(int(ft_epochs)):
            if ft_epochs > 1:
                cos_w = 0.5 * (1.0 + math.cos(math.pi * float(ep_idx) / float(ft_epochs - 1)))
                cur_lr = min_lr + (base_lr - min_lr) * cos_w
            else:
                cur_lr = base_lr
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            if arm_mode == "head_only":
                # Keep converged feature extractor & local BN running stats fixed; train linear head only
                model.eval()
                model.base.classifier.train(True)
            else:
                model.train(True)

            ldr.sampler.generator.manual_seed(derived_seed(seed, f"pbn_ft_{arm_mode}", cid, ep_idx))
            for images, labels in ldr:
                bsz = int(labels.size(0))
                if bsz == 0:
                    continue
                imgs = images.to(device, non_blocking=True)
                lbls = labels.to(device, non_blocking=True)
                ctx = eval_bn_for_singleton_batch(model, bsz) if arm_mode == "full_model" else torch.enable_grad()
                with ctx:
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(imgs)
                    loss = criterion(logits, lbls)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm, error_if_nonfinite=True)
                    optimizer.step()

            ep_num = ep_idx + 1
            if ep_num in z_by_ep_dom:
                model.eval()
                with torch.no_grad():
                    zp_list: list[Tensor] = []
                    yl_list: list[Tensor] = []
                    for images, labels in val_loaders[dom]:
                        if labels.numel() == 0:
                            continue
                        zp_list.append(model(images.to(device, non_blocking=True)).detach().cpu())
                        if dom not in y_dom:
                            yl_list.append(labels.detach().cpu().long())
                    z_by_ep_dom[ep_num][dom] = torch.cat(zp_list, dim=0)
                    if dom not in y_dom:
                        y_c = torch.cat(yl_list, dim=0)
                        y_dom[dom] = y_c
                        sup_dom[dom] = torch.bincount(y_c, minlength=num_classes) > 0

        del optimizer

    del model
    return {ep: _score_stream(z_by_ep_dom[ep], y_dom, sup_dom, num_classes)[0] for ep in snap_epochs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-roots", type=Path, nargs="+", default=[])
    parser.add_argument("--ledger-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--datasets", type=str, nargs="+", default=list(DEV_5_DATASETS))
    parser.add_argument("--merge-jsons", type=Path, nargs="+", default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--ft-epochs", type=int, default=5)
    parser.add_argument("--ft-lr-ratio", type=float, default=0.10)
    parser.add_argument("--pool-workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.time()
    if args.merge_jsons:
        per_run_records = []
        per_dataset_summary = {}
        ft_ep = int(args.ft_epochs)
        ft_lr = float(args.ft_lr_ratio)
        for jp in args.merge_jsons:
            sub = json.loads(jp.read_text(encoding="utf-8"))
            per_run_records.extend(sub["per_run_records"])
            per_dataset_summary.update(sub["per_dataset_summary"])
            ft_ep = int(sub["ft_epochs"])
            ft_lr = float(sub["ft_lr_ratio"])
        target_datasets = list(DEV_5_DATASETS)
    else:
        assert args.ledger_json is not None and args.study_roots
        target_datasets = [str(d) for d in args.datasets]
        for ds in target_datasets:
            if ds not in DEV_5_DATASETS:
                raise ValueError(f"Forbidden non-Tier-1 dataset: {ds}")
        device = torch.device(args.device)
        ledger = json.loads(args.ledger_json.read_text(encoding="utf-8"))
        ledger_by_key = {(str(r["dataset"]), int(r["seed"]), str(r["arm"])): r for r in ledger}
        found = _find_completed_runs(list(args.study_roots))

        for ds in target_datasets:
            for sd in SCHEME2A_SEEDS:
                for arm in ("A_shared_bn", "B_private_bn"):
                    if (ds, sd, arm) not in found:
                        raise FileNotFoundError(f"Missing locked Tier-1 checkpoint for {(ds, sd, arm)}")

        per_run_records = []
        per_dataset_summary = {}

    for ds in ([] if args.merge_jsons else target_datasets):
        cfg0, proj_root, _ = load_scheme2a_dataset_config(ds, 45, workers=0)
        c_path = _resolve_manifest_path(proj_root, str(cfg0["content_manifest"]))
        # HARD SEAL: filter strictly to split in {'train', 'val'} — NEVER read 'test' rows!
        rows_tv = [r for r in read_jsonl(c_path) if r["split"] in {"train", "val"}]
        assert all(r["split"] != "test" for r in rows_tv)
        domains = sorted(cfg0["domain_mapping"].values())
        data_root = Path(str(cfg0["data_root"])).resolve(strict=True)
        clean_train_by_dom = _build_clean_train_eval_loaders(
            rows_tv,
            domains=domains,
            data_root=data_root,
            image_size=int(cfg0["image_size"]),
            batch_size=int(cfg0["batch_size"]),
        )

        ds_runs: dict[int, dict[str, Any]] = {}
        shared_cache: dict[str, Any] = {}
        try:
            for sd in SCHEME2A_SEEDS:
                cfg, proj_r, _ = load_scheme2a_dataset_config(ds, sd, workers=0)
                domain_clients = scheme2a_domain_client_map(cfg, proj_r)
                if ds in shared_cache:
                    train_loaders, val_loaders, _, client_sizes, pool_handle = shared_cache[ds]
                else:
                    train_loaders, val_loaders, _, client_sizes, pool_handle = build_deterministic_scheme2a_loaders(
                        cfg,
                        proj_r,
                        num_pool_workers=int(args.pool_workers),
                        cache_raw_in_ram=True,
                        target_device=device,
                    )
                    shared_cache[ds] = (train_loaders, val_loaders, None, client_sizes, pool_handle)

                num_classes = int(cfg["num_classes"])

                # 1. Load & SHA-256 verify locked SBN (`A_shared_bn`)
                res_a, ckpt_a_p = found[(ds, sd, "A_shared_bn")]
                assert sha256_file(ckpt_a_p) == str(res_a["selected_checkpoint_sha256"])
                ckpt_a = torch.load(ckpt_a_p, map_location="cpu", weights_only=False)
                model_a = build_scheme2a_model("A_shared_bn", num_classes).to(device)
                sbn_base_sc, _ = evaluate_scheme2a_split(
                    "A_shared_bn",
                    model_a,
                    ckpt_a["shared_state"],
                    ckpt_a["private_states"],
                    ckpt_a["all_keys"],
                    val_loaders,
                    domain_clients,
                    client_sizes,
                    num_classes=num_classes,
                    device=device,
                )
                assert abs(sbn_base_sc["macro_domain_accuracy"] - float(res_a["best_val_macro_acc"])) < 1e-6

                sbn_recal_clean = _eval_sbn_local_stat_recalibration(
                    model_a,
                    ckpt_a["shared_state"],
                    ckpt_a["all_keys"],
                    clean_train_by_dom,
                    train_loaders,
                    val_loaders,
                    domain_clients,
                    num_classes=num_classes,
                    seed=sd,
                    use_augmented_train=False,
                    device=device,
                )
                sbn_recal_aug = _eval_sbn_local_stat_recalibration(
                    model_a,
                    ckpt_a["shared_state"],
                    ckpt_a["all_keys"],
                    clean_train_by_dom,
                    train_loaders,
                    val_loaders,
                    domain_clients,
                    num_classes=num_classes,
                    seed=sd,
                    use_augmented_train=True,
                    device=device,
                )
                del model_a

                # 2. Load & SHA-256 verify locked PBN (`B_private_bn`)
                res_b, ckpt_b_p = found[(ds, sd, "B_private_bn")]
                assert sha256_file(ckpt_b_p) == str(res_b["selected_checkpoint_sha256"])
                ckpt_b = torch.load(ckpt_b_p, map_location="cpu", weights_only=False)
                model_b = build_scheme2a_model("B_private_bn", num_classes).to(device)
                pbn_base_sc, _ = evaluate_scheme2a_split(
                    "B_private_bn",
                    model_b,
                    ckpt_b["shared_state"],
                    ckpt_b["private_states"],
                    ckpt_b["all_keys"],
                    val_loaders,
                    domain_clients,
                    client_sizes,
                    num_classes=num_classes,
                    device=device,
                )
                assert abs(pbn_base_sc["macro_domain_accuracy"] - float(res_b["best_val_macro_acc"])) < 1e-6
                del model_b

                ft_head = _eval_pbn_short_finetune(
                    "head_only",
                    ckpt_b["shared_state"],
                    ckpt_b["private_states"],
                    ckpt_b["all_keys"],
                    train_loaders,
                    val_loaders,
                    domain_clients,
                    num_classes=num_classes,
                    seed=sd,
                    cfg=cfg,
                    ft_epochs=int(args.ft_epochs),
                    ft_lr_ratio=float(args.ft_lr_ratio),
                    device=device,
                )
                ft_full = _eval_pbn_short_finetune(
                    "full_model",
                    ckpt_b["shared_state"],
                    ckpt_b["private_states"],
                    ckpt_b["all_keys"],
                    train_loaders,
                    val_loaders,
                    domain_clients,
                    num_classes=num_classes,
                    seed=sd,
                    cfg=cfg,
                    ft_epochs=int(args.ft_epochs),
                    ft_lr_ratio=float(args.ft_lr_ratio),
                    device=device,
                )

                fedper_led = ledger_by_key[(ds, sd, "D_fedper")]
                rec = {
                    "dataset": ds,
                    "seed": sd,
                    "test_access_allowed": False,
                    "sbn_locked_round": int(res_a["best_round"]),
                    "pbn_locked_round": int(res_b["best_round"]),
                    "sbn_val": sbn_base_sc,
                    "sbn_local_stat_clean_val": sbn_recal_clean,
                    "sbn_local_stat_aug_val": sbn_recal_aug,
                    "pbn_val": pbn_base_sc,
                    "pbn_ft_head_ep1_val": ft_head[1],
                    "pbn_ft_head_ep5_val": ft_head[int(args.ft_epochs)],
                    "pbn_ft_full_ep1_val": ft_full[1],
                    "pbn_ft_full_ep5_val": ft_full[int(args.ft_epochs)],
                    "fedper_best_val_macro": float(fedper_led["best_val"]),
                    "fedper_last20_val_macro": float(fedper_led["last20_val"]),
                    "fedper_bal_val": float(fedper_led["bal_val"]),
                    "fedper_worst_val": float(fedper_led["worst_val"]),
                    "fedper_per_domain": fedper_led["per_domain"],
                }
                ds_runs[sd] = rec
                per_run_records.append(rec)
                print(
                    f"[{ds} s={sd}] SBN={100*sbn_base_sc['macro_domain_accuracy']:.2f}% "
                    f"-> SBN+LocalStat={100*sbn_recal_clean['macro_domain_accuracy']:.2f}% "
                    f"(aug={100*sbn_recal_aug['macro_domain_accuracy']:.2f}%) "
                    f"| PBN={100*pbn_base_sc['macro_domain_accuracy']:.2f}% "
                    f"-> FT-Head(5ep)={100*ft_head[int(args.ft_epochs)]['macro_domain_accuracy']:.2f}% "
                    f"FT-Full(5ep)={100*ft_full[int(args.ft_epochs)]['macro_domain_accuracy']:.2f}% "
                    f"| FedPer={100*float(fedper_led['best_val']):.2f}%",
                    flush=True,
                )
        finally:
            for _, (_, _, _, _, ph) in shared_cache.items():
                if ph is not None:
                    ph.close()
                    ph.join()

        def _agg_arm(get_sc: Any) -> dict[str, Any]:
            macs = [100.0 * float(get_sc(ds_runs[s])["macro_domain_accuracy"]) for s in SCHEME2A_SEEDS]
            bals = [100.0 * float(get_sc(ds_runs[s])["macro_domain_balanced_accuracy"]) for s in SCHEME2A_SEEDS]
            f1s = [100.0 * float(get_sc(ds_runs[s])["macro_domain_f1"]) for s in SCHEME2A_SEEDS]
            w1s = [100.0 * float(get_sc(ds_runs[s])["worst_domain_accuracy"]) for s in SCHEME2A_SEEDS]
            doms = sorted(get_sc(ds_runs[45])["per_domain_accuracy"])
            per_dom_mean = {
                d: statistics.mean(100.0 * float(get_sc(ds_runs[s])["per_domain_accuracy"][d]) for s in SCHEME2A_SEEDS)
                for d in doms
            }
            return {
                "macro_mean": statistics.mean(macs),
                "macro_sd": statistics.stdev(macs),
                "bal_mean": statistics.mean(bals),
                "bal_sd": statistics.stdev(bals),
                "f1_mean": statistics.mean(f1s),
                "w1_mean": statistics.mean(w1s),
                "w2_mean": min(per_dom_mean.values()),
                "per_domain_mean": per_dom_mean,
                "seed_macros": macs,
            }

        per_dataset_summary[ds] = {
            "SBN": _agg_arm(lambda r: r["sbn_val"]),
            "SBN_LocalStat_Clean": _agg_arm(lambda r: r["sbn_local_stat_clean_val"]),
            "SBN_LocalStat_Aug": _agg_arm(lambda r: r["sbn_local_stat_aug_val"]),
            "PBN": _agg_arm(lambda r: r["pbn_val"]),
            "PBN_FT_Head_1ep": _agg_arm(lambda r: r["pbn_ft_head_ep1_val"]),
            "PBN_FT_Head_5ep": _agg_arm(lambda r: r["pbn_ft_head_ep5_val"]),
            "PBN_FT_Full_1ep": _agg_arm(lambda r: r["pbn_ft_full_ep1_val"]),
            "PBN_FT_Full_5ep": _agg_arm(lambda r: r["pbn_ft_full_ep5_val"]),
        }

    # Meta-analysis across the 5 Tier-1 development benchmarks
    contrast_defs = {
        "SBN_LocalStat_Clean_minus_SBN": lambda r: 100.0 * (
            r["sbn_local_stat_clean_val"]["macro_domain_accuracy"] - r["sbn_val"]["macro_domain_accuracy"]
        ),
        "SBN_LocalStat_Aug_minus_SBN": lambda r: 100.0 * (
            r["sbn_local_stat_aug_val"]["macro_domain_accuracy"] - r["sbn_val"]["macro_domain_accuracy"]
        ),
        "PBN_minus_SBN_LocalStat_Clean": lambda r: 100.0 * (
            r["pbn_val"]["macro_domain_accuracy"] - r["sbn_local_stat_clean_val"]["macro_domain_accuracy"]
        ),
        "PBN_FT_Head_5ep_minus_PBN": lambda r: 100.0 * (
            r["pbn_ft_head_ep5_val"]["macro_domain_accuracy"] - r["pbn_val"]["macro_domain_accuracy"]
        ),
        "PBN_FT_Full_5ep_minus_PBN": lambda r: 100.0 * (
            r["pbn_ft_full_ep5_val"]["macro_domain_accuracy"] - r["pbn_val"]["macro_domain_accuracy"]
        ),
        "PBN_FT_Head_5ep_minus_FedPer_Best": lambda r: 100.0 * (
            r["pbn_ft_head_ep5_val"]["macro_domain_accuracy"] - r["fedper_best_val_macro"]
        ),
        "PBN_FT_Full_5ep_minus_FedPer_Best": lambda r: 100.0 * (
            r["pbn_ft_full_ep5_val"]["macro_domain_accuracy"] - r["fedper_best_val_macro"]
        ),
    }

    by_ds_sd = {(r["dataset"], int(r["seed"])): r for r in per_run_records}
    active_ds_list = [d for d in DEV_5_DATASETS if (d, 45) in by_ds_sd]
    meta_contrasts: dict[str, Any] = {}
    for cname, fn in contrast_defs.items():
        per_ds: dict[str, Any] = {}
        means_l, sds_l = [], []
        for ds in active_ds_list:
            vals = [float(fn(by_ds_sd[(ds, s)])) for s in SCHEME2A_SEEDS]
            m_v = statistics.mean(vals)
            sd_v = statistics.stdev(vals)
            means_l.append(m_v)
            sds_l.append(sd_v)
            per_ds[ds] = {
                "mean_pp": m_v,
                "sd_pp": sd_v,
                "pos_seeds": sum(v > 1e-9 for v in vals),
                "neg_seeds": sum(v < -1e-9 for v in vals),
                "seed_values_pp": vals,
            }
        meta_contrasts[cname] = {
            "per_dataset": per_ds,
            "random_effects_pooled": _dl_random_effects(means_l, sds_l),
        }

    report = {
        "protocol": "KBS_SCHEME2A_TIER1_DEV_ONLY_BN_AND_FT_CONTROLS",
        "test_access_allowed": False,
        "ft_epochs": ft_ep if args.merge_jsons else int(args.ft_epochs),
        "ft_lr_ratio": ft_lr if args.merge_jsons else float(args.ft_lr_ratio),
        "wall_seconds": round(time.time() - t0, 2),
        "per_dataset_summary": per_dataset_summary,
        "meta_contrasts": meta_contrasts,
        "per_run_records": per_run_records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out_json, report)
    print(f"[TIER1-CONTROLS-DONE] Saved {args.out_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
