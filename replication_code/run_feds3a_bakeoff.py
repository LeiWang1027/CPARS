"""Dual-RTX-5080 VAL-Only Bake-Off & Causal Mechanism Runner for Round-7 `FedS^3A` (Zero TEST Access).

Co-designed per Antigravity x Codex 6.3-Astra Round-7 Structural Subspace Decoupling Plan:
  - Compares against completed Round-6 same-pipeline anchors `R6-00 (Private-BN: 84.14%)` & `R6-02 (MPCR: 84.55%)`.
  - Wave 1 (Runs 01-10): Core structural verdict (`R7-04 FedS^3A-Core`, `R7-03 S^3A Only`, `DomainNet R7-05 Detached`,
    plus `Office-Caltech10` `R7-04` + matched `R6-00/R6-02` anchors to verify `DSLR n=108` small-client safety).
  - Wave 2 (Runs 11-20): Competitive personalization controls (`R7-01 FedPer-Style` & `R7-02 Dual-Head Residual`).
  - Wave 3 (Runs 21-31): Complete causal ablations (`R7-03`, `R7-05`, `R7-06 Bias`, & `Camelyon17 R7-07 S^3A+TED`).
  - STRICT TEST ISOLATION: Does NOT import `build_authorized_test_loaders`; `test_access_allowed = False`.
"""
from __future__ import annotations

import argparse
import csv
import io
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
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dcrcng.data.dataset import ManifestDataset, read_jsonl
from dcrcng.data.loaders import build_train_val_loaders
from dcrcng.data.transforms import evaluation_transform
from dcrcng.federated.aggregation import mean_pairwise_delta_cosine, state_delta_norm
from dcrcng.federated.trainer import is_better_validation, validation_tuple
from dcrcng.hashing import atomic_write_bytes, atomic_write_json, hash_json
from dcrcng.optimization import round_learning_rate
from dcrcng.reproducibility import derived_seed, seed_everything

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fedarc import extract_client_class_counts  # type: ignore[no-redef]
    from feds3a import (  # type: ignore[no-redef]
        FEDS3A_FROZEN_CONFIG,
        FEDS3A_PAPER_NAMES,
        FEDS3A_VARIANTS,
        FedS3AModel,
        build_feds3a_model,
        compute_sample_bound_scale,
        feds3a_private_state_keys,
        feds3a_variant_spec,
        train_local_feds3a,
    )
    from models_exp import aggregate_shared_states  # type: ignore[no-redef]
    from run_kbs_suite import (  # type: ignore[no-redef]
        ALL_DATASETS,
        _confusion_to_balanced_acc_and_f1,
        _try_claim_run,
        load_unified_dataset_config,
        profile_model_complexity_and_comm,
        unified_domain_client_map,
    )
    from train_exp import (  # type: ignore[no-redef]
        compose_state,
        cpu_state,
        save_torch,
        split_state,
    )
else:
    from .fedarc import extract_client_class_counts
    from .feds3a import (
        FEDS3A_FROZEN_CONFIG,
        FEDS3A_PAPER_NAMES,
        FEDS3A_VARIANTS,
        FedS3AModel,
        build_feds3a_model,
        compute_sample_bound_scale,
        feds3a_private_state_keys,
        feds3a_variant_spec,
        train_local_feds3a,
    )
    from .models_exp import aggregate_shared_states
    from .run_kbs_suite import (
        ALL_DATASETS,
        _confusion_to_balanced_acc_and_f1,
        _try_claim_run,
        load_unified_dataset_config,
        profile_model_complexity_and_comm,
        unified_domain_client_map,
    )
    from .train_exp import (
        compose_state,
        cpu_state,
        save_torch,
        split_state,
    )


# Completed Round-6 same-pipeline anchors (`seed 42 VAL`)
R6_SAME_PIPELINE_ANCHORS: dict[str, dict[str, dict[str, float]]] = {
    "r6_00_private_bn": {
        "pacs": {"macro": 87.95, "worst": 78.33, "bal": 87.80},
        "camelyon17": {"macro": 93.57, "worst": 85.67, "bal": 93.30},
        "domainnet10": {"macro": 80.43, "worst": 49.54, "bal": 79.69},
        "fedisic2019": {"macro": 74.62, "worst": 54.24, "bal": 53.56},
    },
    "r6_02_mpcr_only": {
        "pacs": {"macro": 88.92, "worst": 77.34, "bal": 88.71},
        "camelyon17": {"macro": 93.17, "worst": 87.33, "bal": 93.03},
        "domainnet10": {"macro": 80.33, "worst": 48.92, "bal": 79.67},
        "fedisic2019": {"macro": 75.78, "worst": 60.15, "bal": 57.25},
    },
}

FEDS3A_DEFAULT_SPECS: tuple[dict[str, Any], ...] = (
    # Wave 1 (Runs 01-10): Core Structural Verdict across all 5 development benchmarks!
    {"wave": "wave1_core", "dataset": "pacs", "seed": 42, "variant": "r7_04_feds3a_core"},
    {"wave": "wave1_core", "dataset": "domainnet10", "seed": 42, "variant": "r7_04_feds3a_core"},
    {"wave": "wave1_core", "dataset": "pacs", "seed": 42, "variant": "r7_03_s3a_only"},
    {"wave": "wave1_core", "dataset": "fedisic2019", "seed": 42, "variant": "r7_04_feds3a_core"},
    {"wave": "wave1_core", "dataset": "camelyon17", "seed": 42, "variant": "r7_03_s3a_only"},
    {"wave": "wave1_core", "dataset": "camelyon17", "seed": 42, "variant": "r7_04_feds3a_core"},
    {"wave": "wave1_core", "dataset": "domainnet10", "seed": 42, "variant": "r7_05_detached"},
    {"wave": "wave1_core", "dataset": "officecaltech10", "seed": 42, "variant": "r7_04_feds3a_core"},
    {"wave": "wave1_core", "dataset": "officecaltech10", "seed": 42, "variant": "r7_00_private_bn"},
    {"wave": "wave1_core", "dataset": "officecaltech10", "seed": 42, "variant": "r7_00m_mpcr_only"},
    # Wave 2 (Runs 11-20): Competitive Personalization Controls (R7-01 FedPer-Style & R7-02 Dual-Head Residual)
    {"wave": "wave2_comp", "dataset": "pacs", "seed": 42, "variant": "r7_01_fedper"},
    {"wave": "wave2_comp", "dataset": "domainnet10", "seed": 42, "variant": "r7_01_fedper"},
    {"wave": "wave2_comp", "dataset": "pacs", "seed": 42, "variant": "r7_02_dual_head"},
    {"wave": "wave2_comp", "dataset": "domainnet10", "seed": 42, "variant": "r7_02_dual_head"},
    {"wave": "wave2_comp", "dataset": "fedisic2019", "seed": 42, "variant": "r7_01_fedper"},
    {"wave": "wave2_comp", "dataset": "camelyon17", "seed": 42, "variant": "r7_01_fedper"},
    {"wave": "wave2_comp", "dataset": "fedisic2019", "seed": 42, "variant": "r7_02_dual_head"},
    {"wave": "wave2_comp", "dataset": "camelyon17", "seed": 42, "variant": "r7_02_dual_head"},
    {"wave": "wave2_comp", "dataset": "officecaltech10", "seed": 42, "variant": "r7_01_fedper"},
    {"wave": "wave2_comp", "dataset": "officecaltech10", "seed": 42, "variant": "r7_02_dual_head"},
    # Wave 3 (Runs 21-31): Remaining Causal Ablations (R7-03, R7-05, R7-06 Bias, & Camelyon17 R7-07 S^3A+TED)
    {"wave": "wave3_causal", "dataset": "domainnet10", "seed": 42, "variant": "r7_03_s3a_only"},
    {"wave": "wave3_causal", "dataset": "fedisic2019", "seed": 42, "variant": "r7_03_s3a_only"},
    {"wave": "wave3_causal", "dataset": "officecaltech10", "seed": 42, "variant": "r7_03_s3a_only"},
    {"wave": "wave3_causal", "dataset": "pacs", "seed": 42, "variant": "r7_05_detached"},
    {"wave": "wave3_causal", "dataset": "fedisic2019", "seed": 42, "variant": "r7_05_detached"},
    {"wave": "wave3_causal", "dataset": "camelyon17", "seed": 42, "variant": "r7_05_detached"},
    {"wave": "wave3_causal", "dataset": "officecaltech10", "seed": 42, "variant": "r7_05_detached"},
    {"wave": "wave3_causal", "dataset": "fedisic2019", "seed": 42, "variant": "r7_06_bias"},
    {"wave": "wave3_causal", "dataset": "pacs", "seed": 42, "variant": "r7_06_bias"},
    {"wave": "wave3_causal", "dataset": "domainnet10", "seed": 42, "variant": "r7_06_bias"},
    {"wave": "wave3_causal", "dataset": "camelyon17", "seed": 42, "variant": "r7_07_s3a_ted"},
)


def _resolve_manifest_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def build_train_probe_loaders(
    config: dict[str, Any],
    project_root: Path,
    *,
    probe_max_samples: int = 256,
) -> dict[str, DataLoader]:
    """Build deterministic unaugmented `TRAIN` probe loaders (`split == 'train'` ONLY; zero VAL/TEST access!)."""
    rows = read_jsonl(_resolve_manifest_path(project_root, config["content_manifest"]))
    assignments = read_jsonl(_resolve_manifest_path(project_root, config["assignment_manifest"]))
    by_sample = {str(r["sample_id"]): r for r in rows if r["split"] == "train"}
    by_client: dict[str, list[dict[str, object]]] = defaultdict(list)
    for a in assignments:
        sid = str(a["sample_id"])
        if sid not in by_sample:
            raise ValueError("assignment references a non-train sample")
        by_client[str(a["client_id"])].append(by_sample[sid])

    eval_tf = evaluation_transform(int(config["image_size"]))
    data_root = Path(config["data_root"])
    out: dict[str, DataLoader] = {}
    for client, client_rows in sorted(by_client.items()):
        sorted_rows = sorted(client_rows, key=lambda r: str(r["sample_id"]))
        if len(sorted_rows) <= probe_max_samples:
            p_rows = sorted_rows
        else:
            step = max(1, len(sorted_rows) // probe_max_samples)
            p_rows = sorted_rows[::step][:probe_max_samples]
        out[client] = DataLoader(
            ManifestDataset(data_root, p_rows, "train", eval_tf),
            batch_size=int(config["batch_size"]),
            shuffle=False,
            drop_last=False,
            num_workers=0,
            pin_memory=True,
        )
    return out


@torch.no_grad()
def measure_dual_aggregation_forgetting(
    model: FedS3AModel,
    all_keys: list[str],
    local_shared_by_client: Mapping[str, Mapping[str, Tensor]],
    aggregated_shared: Mapping[str, Tensor],
    private_by_client: Mapping[str, Mapping[str, Tensor]],
    probe_loaders: Mapping[str, Any],
    counts: Mapping[str, int],
    *,
    label_smoothing: float,
    device: torch.device,
) -> dict[str, Any]:
    """Measure pre- vs post-aggregation loss forgetting `D_{k,t}^g` and `D_{k,t}^p` on fixed TRAIN probes (Codex 13.1)."""
    criterion = nn.CrossEntropyLoss(reduction="sum", label_smoothing=label_smoothing)
    total_w = float(sum(counts.values()))
    per_client: dict[str, dict[str, float]] = {}
    wg_sum = 0.0
    wp_sum = 0.0

    def _eval_both(shared_sd: Mapping[str, Tensor], priv_sd: Mapping[str, Tensor], loader: Any, s_k: float) -> tuple[float, float]:
        model.load_state_dict(compose_state(shared_sd, priv_sd, all_keys), strict=True)
        model.eval()
        lg_s = 0.0
        lp_s = 0.0
        n_s = 0
        for imgs, lbls in loader:
            imgs = imgs.to(device, non_blocking=device.type == "cuda")
            lbls = lbls.to(device, non_blocking=device.type == "cuda")
            zg, zp, _ = model.forward_dual(imgs, s_k=s_k)
            lg_s += float(criterion(zg, lbls).item())
            lp_s += float(criterion(zp, lbls).item())
            n_s += int(lbls.numel())
        dn = max(n_s, 1)
        return lg_s / dn, lp_s / dn

    for client, p_loader in sorted(probe_loaders.items()):
        s_k = compute_sample_bound_scale(int(counts[client]))
        lg_pre, lp_pre = _eval_both(local_shared_by_client[client], private_by_client[client], p_loader, s_k)
        lg_post, lp_post = _eval_both(aggregated_shared, private_by_client[client], p_loader, s_k)
        dg = lg_post - lg_pre
        dp = lp_post - lp_pre
        w = float(counts[client]) / max(total_w, 1.0)
        wg_sum += w * max(0.0, dg)
        wp_sum += w * max(0.0, dp)
        per_client[client] = {"d_agg_generic": dg, "d_agg_personal": dp}

    return {
        "d_agg_generic_pos_weighted": wg_sum,
        "d_agg_personal_pos_weighted": wp_sum,
        "per_client": per_client,
    }


def _score_stream(
    logits_by_dom: Mapping[str, Tensor],
    labels_by_dom: Mapping[str, Tensor],
    support_by_dom: Mapping[str, Tensor],
    num_classes: int,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    criterion = nn.CrossEntropyLoss(reduction="sum")
    per_dom_acc: dict[str, float] = {}
    per_dom_bal: dict[str, float] = {}
    per_dom_f1: dict[str, float] = {}
    per_dom_unsup: dict[str, float] = {}
    per_dom_class_recall: dict[str, dict[str, float]] = {}
    dom_counts: dict[str, int] = {}
    pooled_cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for dom in sorted(logits_by_dom):
        z = logits_by_dom[dom]
        y = labels_by_dom[dom]
        sup = support_by_dom[dom]
        n = int(y.numel())
        dom_loss = float(criterion(z, y).item())
        preds = z.argmax(dim=1)
        corr = int((preds == y).sum().item())
        unsup_rate = float((~sup)[preds].float().mean().item()) if n > 0 else 0.0

        dom_cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
        idx = (y.long() * num_classes + preds.long()).view(-1)
        dom_cm.view(-1).scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.long))

        cm_f = dom_cm.to(torch.float64)
        per_dom_class_recall[dom] = {
            f"c{c}": round(float((cm_f[c, c] / cm_f[c].sum().clamp_min(1.0)).item()), 4)
            for c in range(num_classes)
            if float(cm_f[c].sum().item()) > 0
        }

        per_dom_acc[dom] = corr / max(n, 1)
        bal_d, f1_d = _confusion_to_balanced_acc_and_f1(dom_cm)
        per_dom_bal[dom] = bal_d
        per_dom_f1[dom] = f1_d
        per_dom_unsup[dom] = unsup_rate
        dom_counts[dom] = n
        pooled_cm.add_(dom_cm)
        total_loss += dom_loss
        total_correct += corr
        total_count += n

    acc_vals = list(per_dom_acc.values())
    bal_vals = list(per_dom_bal.values())
    f1_vals = list(per_dom_f1.values())
    unsup_vals = list(per_dom_unsup.values())
    pooled_bal, pooled_f1 = _confusion_to_balanced_acc_and_f1(pooled_cm)
    return {
        "loss": total_loss / max(total_count, 1),
        "per_domain_accuracy": per_dom_acc,
        "macro_domain_accuracy": sum(acc_vals) / len(acc_vals),
        "worst_domain_accuracy": min(acc_vals),
        "pooled_accuracy": total_correct / max(total_count, 1),
        "per_domain_balanced_accuracy": per_dom_bal,
        "macro_domain_balanced_accuracy": sum(bal_vals) / len(bal_vals),
        "worst_domain_balanced_accuracy": min(bal_vals),
        "pooled_balanced_accuracy": pooled_bal,
        "per_domain_macro_f1": per_dom_f1,
        "macro_domain_f1": sum(f1_vals) / len(f1_vals),
        "pooled_macro_f1": pooled_f1,
        "macro_unsupported_pred_rate": sum(unsup_vals) / len(unsup_vals),
        "per_domain_unsupported_pred_rate": per_dom_unsup,
        "sample_count": total_count,
        "domain_sample_count": dom_counts,
    }, per_dom_class_recall


@torch.no_grad()
def evaluate_feds3a_val(
    model: FedS3AModel,
    shared: Mapping[str, Tensor],
    private_by_client: Mapping[str, Mapping[str, Tensor]],
    all_keys: list[str],
    val_loaders: Mapping[str, Any],
    domain_clients: Mapping[str, str],
    counts: Mapping[str, int],
    support_by_client: Mapping[str, Tensor],
    device: torch.device,
    num_classes: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Simultaneously evaluate Personalized stream (primary) & Generic stream + Gain/Harm telemetry (Codex 13.2-13.4)."""
    zg_dom: dict[str, Tensor] = {}
    zp_dom: dict[str, Tensor] = {}
    y_dom: dict[str, Tensor] = {}
    sup_dom: dict[str, Tensor] = {}
    ad_dom: dict[str, dict[str, float]] = {}

    for dom, loader in sorted(val_loaders.items()):
        client = domain_clients[dom]
        s_k = compute_sample_bound_scale(int(counts[client]))
        model.load_state_dict(compose_state(shared, private_by_client[client], all_keys), strict=True)
        model.eval()
        zgs: list[Tensor] = []
        zps: list[Tensor] = []
        ys: list[Tensor] = []
        rho1s: list[float] = []
        rho2s: list[float] = []
        dzs: list[float] = []
        sats: list[float] = []

        for images, labels in loader:
            zg, zp, ad_t = model.forward_dual(images.to(device, non_blocking=device.type == "cuda"), s_k=s_k)
            if not (torch.isfinite(zg).all() and torch.isfinite(zp).all()):
                raise FloatingPointError(f"non-finite FedS3A VAL logits on domain {dom}")
            zgs.append(zg.detach().cpu().float())
            zps.append(zp.detach().cpu().float())
            ys.append(labels.detach().cpu().long())
            rho1s.append(ad_t["rho_a1"])
            rho2s.append(ad_t["rho_a2"])
            dzs.append(ad_t["delta_z_abs_mean"])
            sats.append(ad_t["saturation_frac"])

        zg_c = torch.cat(zgs, dim=0)
        zp_c = torch.cat(zps, dim=0)
        y_c = torch.cat(ys, dim=0)
        zg_dom[dom] = zg_c
        zp_dom[dom] = zp_c
        y_dom[dom] = y_c
        sup_dom[dom] = support_by_client[client]

        pg = zg_c.argmax(dim=1)
        pp = zp_c.argmax(dim=1)
        gain_k = float(((pg != y_c) & (pp == y_c)).float().mean().item())
        harm_k = float(((pg == y_c) & (pp != y_c)).float().mean().item())
        disagree_k = float((pg != pp).float().mean().item())
        ad_dom[dom] = {
            "s_k": round(s_k, 4),
            "rho_a1": sum(rho1s) / max(len(rho1s), 1),
            "rho_a2": sum(rho2s) / max(len(rho2s), 1),
            "delta_z_abs_mean": sum(dzs) / max(len(dzs), 1),
            "saturation_frac": sum(sats) / max(len(sats), 1),
            "disagree_rate": disagree_k,
            "gain_rate": gain_k,
            "harm_rate": harm_k,
            "net_gain_pp": 100.0 * (gain_k - harm_k),
        }

    pers_sc, pers_recalls = _score_stream(zp_dom, y_dom, sup_dom, num_classes)
    gen_sc, _ = _score_stream(zg_dom, y_dom, sup_dom, num_classes)

    gains = [v["gain_rate"] for v in ad_dom.values()]
    harms = [v["harm_rate"] for v in ad_dom.values()]
    disagrees = [v["disagree_rate"] for v in ad_dom.values()]
    rho1_m = statistics.mean(v["rho_a1"] for v in ad_dom.values())
    rho2_m = statistics.mean(v["rho_a2"] for v in ad_dom.values())

    tele = {
        "generic_macro_acc": gen_sc["macro_domain_accuracy"],
        "generic_worst_acc": gen_sc["worst_domain_accuracy"],
        "generic_macro_bal_acc": gen_sc["macro_domain_balanced_accuracy"],
        "generic_per_domain_accuracy": gen_sc["per_domain_accuracy"],
        "personal_minus_generic_pp": 100.0 * (pers_sc["macro_domain_accuracy"] - gen_sc["macro_domain_accuracy"]),
        "macro_gain_pct": 100.0 * (sum(gains) / len(gains)),
        "macro_harm_pct": 100.0 * (sum(harms) / len(harms)),
        "macro_disagree_pct": 100.0 * (sum(disagrees) / len(disagrees)),
        "eval_rho_a1": rho1_m,
        "eval_rho_a2": rho2_m,
        "by_domain_adapter": ad_dom,
        "per_domain_class_recall": pers_recalls,
    }
    return pers_sc, tele


def summarize_feds3a_bakeoff(root: Path) -> None:
    plan_path = root / "study_plan.json"
    if not plan_path.exists():
        return
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    by_var: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    # First collect any matched OC10 anchors completed in this study
    oc10_r600 = None
    oc10_r602 = None
    for p in sorted((root / "runs").glob("*/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["identity"]["dataset"] == "officecaltech10":
            if r["variant"] == "r7_00_private_bn":
                oc10_r600 = 100.0 * float(r["macro_domain_accuracy"])
            elif r["variant"] == "r7_00m_mpcr_only":
                oc10_r602 = 100.0 * float(r["macro_domain_accuracy"])

    for p in sorted((root / "runs").glob("*/result.json")):
        res = json.loads(p.read_text(encoding="utf-8"))
        hist = json.loads((p.parent / "metrics.json").read_text(encoding="utf-8"))
        l20 = hist[-20:]
        ds = res["identity"]["dataset"]
        var = res["variant"]
        val_macro = 100.0 * float(res["macro_domain_accuracy"])

        ref00 = R6_SAME_PIPELINE_ANCHORS["r6_00_private_bn"].get(ds, {}).get("macro", oc10_r600 or 91.50)
        ref02 = R6_SAME_PIPELINE_ANCHORS["r6_02_mpcr_only"].get(ds, {}).get("macro", oc10_r602 or 91.50)
        bt = res.get("best_round_telemetry", {})
        prof = res.get("hardware_profile", {})

        d_aggs_g = [float(x["forgetting"]["d_agg_generic_pos_weighted"]) for x in hist if isinstance(x.get("forgetting"), dict)]
        d_aggs_p = [float(x["forgetting"]["d_agg_personal_pos_weighted"]) for x in hist if isinstance(x.get("forgetting"), dict)]

        rec = {
            "order": res["identity"]["order"],
            "wave": res["identity"].get("wave", ""),
            "dataset": ds,
            "seed": res["identity"]["seed"],
            "variant": var,
            "paper_name": res["paper_name"],
            "params": res["total_parameters"],
            "upload_mib": prof.get("total_upload_mib_per_round", 0.0),
            "val_macro_pct": val_macro,
            "delta_vs_r600_pp": val_macro - ref00,
            "delta_vs_r602_pp": val_macro - ref02,
            "val_worst_pct": 100.0 * float(res["worst_domain_accuracy"]),
            "val_bal_macro_pct": 100.0 * float(res["macro_domain_balanced_accuracy"]),
            "val_f1_macro_pct": 100.0 * float(res["macro_domain_f1"]),
            "generic_macro_pct": 100.0 * float(bt.get("generic_macro_acc", res["macro_domain_accuracy"])),
            "pers_minus_gen_pp": float(bt.get("personal_minus_generic_pp", 0.0)),
            "gain_pct": float(bt.get("macro_gain_pct", 0.0)),
            "harm_pct": float(bt.get("macro_harm_pct", 0.0)),
            "rho_a1": float(bt.get("eval_rho_a1", 0.0)),
            "rho_a2": float(bt.get("eval_rho_a2", 0.0)),
            "d_agg_gen": statistics.mean(d_aggs_g) if d_aggs_g else 0.0,
            "d_agg_pers": statistics.mean(d_aggs_p) if d_aggs_p else 0.0,
            "last20_macro_pct": 100.0 * statistics.mean(float(x["macro_domain_accuracy"]) for x in l20),
            "wall_minutes": float(res.get("total_wall_seconds", 0.0)) / 60.0,
        }
        records.append(rec)
        by_var[var][ds] = rec

    if records:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
        atomic_write_bytes(root / "feds3a_bakeoff_results.csv", buf.getvalue().encode("utf-8"))

    lines = [
        f"# FedS³A Round-7 End-to-End Subspace Decoupling VAL Bake-Off (`{plan.get('study_id', root.name)}`)",
        "",
        f"Completed **{len(records)} / {len(plan['runs'])}** runs. **TEST splits strictly sealed (`test_access_allowed=False`).**",
        "",
        "## 1. Cross-Benchmark Matrix vs Round-6 Anchors (`R6-00: 84.14%` & `R6-02 MPCR: 84.55%`)",
        "",
        "| Variant | PACS (%) | Camelyon17 (%) | DomainNet-10 (%) | Fed-ISIC2019 (%) | ISIC BalAcc (%) | OC10 (%) | 4-Bench Mean (%) | Δ vs R6-00 (pp) | Δ vs R6-02 (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| *Anchor: R6-00 Private-BN* | 87.95 | 93.57 | 80.43 | 74.62 | 53.56 | {f'{oc10_r600:.2f}' if oc10_r600 else '—'} | **84.14** | +0.00 | -0.41 |",
        f"| *Anchor: R6-02 Private-BN + MPCR* | 88.92 | 93.17 | 80.33 | 75.78 | 57.25 | {f'{oc10_r602:.2f}' if oc10_r602 else '—'} | **84.55** | +0.41 | +0.00 |",
    ]
    target4 = ("pacs", "camelyon17", "domainnet10", "fedisic2019")
    for var in FEDS3A_VARIANTS:
        if var in {"r7_00_private_bn", "r7_00m_mpcr_only"} or var not in by_var:
            continue
        dmap = by_var[var]
        cells = [f"{dmap[d]['val_macro_pct']:.2f}" if d in dmap else "—" for d in target4]
        isic_bal = f"{dmap['fedisic2019']['val_bal_macro_pct']:.2f}" if "fedisic2019" in dmap else "—"
        oc_str = f"{dmap['officecaltech10']['val_macro_pct']:.2f}" if "officecaltech10" in dmap else "—"
        if all(d in dmap for d in target4):
            m4 = statistics.mean(dmap[d]["val_macro_pct"] for d in target4)
            d00 = m4 - 84.1425
            d02 = m4 - 84.5500
            s00 = "+" if d00 >= 0 else ""
            s02 = "+" if d02 >= 0 else ""
            m_s, d00_s, d02_s = f"**{m4:.2f}**", f"**{s00}{d00:.2f}**", f"**{s02}{d02:.2f}**"
        else:
            dd00 = [dmap[d]["delta_vs_r600_pp"] for d in target4 if d in dmap]
            dd02 = [dmap[d]["delta_vs_r602_pp"] for d in target4 if d in dmap]
            if dd00:
                md00 = statistics.mean(dd00)
                md02 = statistics.mean(dd02)
                m_s = f"*({len(dd00)}/4 done)*"
                d00_s = f"*{'+' if md00 >= 0 else ''}{md00:.2f}*"
                d02_s = f"*{'+' if md02 >= 0 else ''}{md02:.2f}*"
            else:
                m_s, d00_s, d02_s = "*(0/4)*", "—", "—"
        lines.append(
            f"| {FEDS3A_PAPER_NAMES[var]} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {isic_bal} | {oc_str} | {m_s} | {d00_s} | {d02_s} |"
        )

    lines.extend([
        "",
        "## 2. Per-Run Dual-Stream & Gain/Harm Causal Telemetry",
        "",
        "| Dataset | Variant | Params | Upload | Pers Macro (%) | Gen Macro (%) | Gain / Harm (%) | Worst (%) | BalAcc (%) | D_agg (Gen->Pers) | rho (A1/A2) | Time (m) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in sorted(records, key=lambda x: (x["dataset"], x["order"])):
        lines.append(
            f"| `{r['dataset']}` | {r['paper_name']} | `{r['params']:,}` | `{r['upload_mib']:.2f}M` | "
            f"**{r['val_macro_pct']:.2f}** | {r['generic_macro_pct']:.2f} | "
            f"+{r['gain_pct']:.2f} / -{r['harm_pct']:.2f} | **{r['val_worst_pct']:.2f}** | "
            f"**{r['val_bal_macro_pct']:.2f}** | {r['d_agg_gen']:.3f}->{r['d_agg_pers']:.3f} | "
            f"{r['rho_a1']:.2f}/{r['rho_a2']:.2f} | {r['wall_minutes']:.1f} |"
        )

    atomic_write_bytes(root / "REPORT_FEDS3A_BAKEOFF.md", ("\n".join(lines) + "\n").encode("utf-8"))


def train_one_feds3a_run(
    model: FedS3AModel,
    variant: str,
    train_loaders: dict[str, Any],
    probe_loaders: dict[str, Any],
    val_loaders: dict[str, Any],
    counts: dict[str, int],
    cfg: dict[str, Any],
    directory: Path,
    identity: dict[str, Any],
    device: torch.device,
    domain_clients: dict[str, str],
    *,
    max_rounds_override: int | None = None,
    deadline: float,
) -> bool:
    directory.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    all_keys = list(model.state_dict())
    priv_keys = feds3a_private_state_keys(model)
    num_classes = int(cfg["num_classes"])
    planned_rounds = int(cfg["global_rounds"])
    exec_rounds = planned_rounds if max_rounds_override is None else min(planned_rounds, int(max_rounds_override))
    local_epochs = int(cfg["local_epochs"])
    label_smoothing = float(cfg["regularization"]["label_smoothing"])
    grad_clip_norm = float(cfg["regularization"]["grad_clip_norm"])
    clients = sorted(train_loaders)

    model.to(device)
    hw_profile = profile_model_complexity_and_comm(
        model, variant, priv_keys, num_classes, device, image_size=int(cfg["image_size"])
    )
    assert int(hw_profile["total_parameters"]) < 1_000_000, f"Exceeded 1.0M budget: {hw_profile['total_parameters']}"
    if model.spec["use_adapters"]:
        h4 = max(1, int(cfg["image_size"]) // 32)
        extra_func_macs = int(186_048 * h4 * h4 + 18_672 + 192 * num_classes)
    elif model.spec["use_dual_head_linear"]:
        extra_func_macs = int(192 * num_classes)
    else:
        extra_func_macs = 0
    hw_profile["dual_stream_functional_extra_macs"] = extra_func_macs
    hw_profile["true_total_dual_stream_macs"] = int(hw_profile["macs_224x224"]) + extra_func_macs
    atomic_write_json(directory / "profile.json", hw_profile)

    support_by_client: dict[str, Tensor] = {}
    class_counts_by_client: dict[str, list[int]] = {}
    for client in clients:
        ct = extract_client_class_counts(train_loaders[client], num_classes)
        class_counts_by_client[client] = [int(x) for x in ct.tolist()]
        support_by_client[client] = ct > 0

    last_path = directory / "last.pt"
    history: list[dict[str, Any]] = []
    best: tuple[float, float, float, int] | None = None
    best_shared: OrderedDict[str, Tensor] | None = None
    best_private: dict[str, OrderedDict[str, Tensor]] = {}
    best_round_tele: dict[str, Any] = {}

    if last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        if ckpt["identity"] != identity:
            raise ValueError("FedS3A resume identity mismatch")
        history = ckpt["history"]
        best = tuple(ckpt["best"]) if ckpt["best"] is not None else None
        best_shared = OrderedDict(ckpt["best_shared"]) if ckpt["best_shared"] is not None else None
        best_private = {c: OrderedDict(s) for c, s in ckpt["best_private"].items()}
        best_round_tele = dict(ckpt.get("best_round_tele", {}))
        private_by_client = {c: OrderedDict(s) for c, s in ckpt["private_by_client"].items()}
        current_shared = OrderedDict(ckpt["shared_state"])
    else:
        init_sd = cpu_state(model)
        current_shared, init_priv = split_state(init_sd, priv_keys)
        private_by_client = {c: OrderedDict((k, v.clone()) for k, v in init_priv.items()) for c in clients}

    start = len(history)
    weights = [counts[c] for c in clients]
    total_w = sum(weights)
    shared_param_names = sorted(n for n, _ in model.named_parameters() if n not in priv_keys)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for round_id in range(start, exec_rounds):
        if time.time() >= deadline:
            return False
        began = time.monotonic()
        local_states: list[OrderedDict[str, Tensor]] = []
        local_by_client: dict[str, OrderedDict[str, Tensor]] = {}
        local_private: dict[str, OrderedDict[str, Tensor]] = {}
        c_stats: list[dict[str, float]] = []

        do_probe = round_id == 0 or (round_id + 1) % 10 == 0 or (round_id + 1) == exec_rounds
        lr = round_learning_rate(float(cfg["optimizer"]["lr"]), round_id, planned_rounds, cfg["scheduler"])

        for client in clients:
            model.load_state_dict(compose_state(current_shared, private_by_client[client], all_keys), strict=True)
            seed_everything(derived_seed(int(cfg["training_seed"]), "client_round", round_id, client))
            st = train_local_feds3a(
                model,
                train_loaders[client],
                device=device,
                epochs=local_epochs,
                lr=lr,
                optimizer_config=cfg["optimizer"],
                label_smoothing=label_smoothing,
                grad_clip_norm=grad_clip_norm,
                global_seed=int(cfg["training_seed"]),
                round_id=round_id,
                client_id=client,
                n_client_samples=int(counts[client]),
                sample_grad_conflict=do_probe,
            )
            c_stats.append(st)
            s_out, p_out = split_state(cpu_state(model), priv_keys)
            local_states.append(s_out)
            local_by_client[client] = s_out
            local_private[client] = p_out

        prev_shared = current_shared
        current_shared = aggregate_shared_states(local_states, weights)
        private_by_client = local_private

        forgetting_tele: dict[str, Any] | None = None
        if do_probe:
            forgetting_tele = measure_dual_aggregation_forgetting(
                model,
                all_keys,
                local_by_client,
                current_shared,
                private_by_client,
                probe_loaders,
                counts,
                label_smoothing=label_smoothing,
                device=device,
            )

        val_metrics, round_tele = evaluate_feds3a_val(
            model,
            current_shared,
            private_by_client,
            all_keys,
            val_loaders,
            domain_clients,
            counts,
            support_by_client,
            device,
            num_classes,
        )

        before = {n: prev_shared[n] for n in shared_param_names if n in prev_shared}
        after = {n: current_shared[n] for n in shared_param_names if n in current_shared}

        grad_probe_summary: dict[str, float] | None = None
        if do_probe and any("grad_cos_s4_b1" in s for s in c_stats):
            grad_probe_summary = {
                k: sum(float(s.get(k, 0.0)) * w for s, w in zip(c_stats, weights, strict=True)) / total_w
                for k in ("grad_cos_s3_last", "grad_cos_s4_b1", "grad_cos_s4_b2", "grad_ratio_025")
            }

        compact_tele = {
            k: v for k, v in round_tele.items()
            if k not in {"by_domain_adapter", "per_domain_class_recall", "generic_per_domain_accuracy"}
        }

        record: dict[str, Any] = {
            "round": round_id,
            "learning_rate": lr,
            **val_metrics,
            "global_update_norm": state_delta_norm(before, after) if before else 0.0,
            "client_delta_mean_pairwise_cosine": mean_pairwise_delta_cosine(
                after,
                [{n: s[n] for n in shared_param_names if n in s} for s in local_states],
            ),
            "train_loss": sum(s["loss"] * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "generic_train_loss": sum(s["generic_train_loss"] * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "personal_train_loss": sum(s["personal_train_loss"] * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "rho_a1_train": sum(s["rho_a1_mean"] * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "rho_a2_train": sum(s["rho_a2_mean"] * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "forgetting": forgetting_tele,
            "grad_conflict": grad_probe_summary,
            "telemetry": compact_tele,
        }
        if is_better_validation(record, best):
            best = validation_tuple(record)
            best_shared = OrderedDict(current_shared)
            best_private = {c: OrderedDict(s) for c, s in private_by_client.items()}
            best_round_tele = round_tele
        assert best is not None and best_shared is not None
        record["round_wall_seconds"] = time.monotonic() - began
        history.append(record)

        save_torch(last_path, {
            "identity": identity,
            "round": round_id,
            "shared_state": current_shared,
            "private_by_client": private_by_client,
            "history": history,
            "best": list(best),
            "best_shared": best_shared,
            "best_private": best_private,
            "best_round_tele": best_round_tele,
            "variant": variant,
        })
        atomic_write_json(directory / "metrics.json", history)
        print(json.dumps({
            "run": directory.name,
            "round": round_id + 1,
            "of": exec_rounds,
            "pers_macro": round(100.0 * val_metrics["macro_domain_accuracy"], 2),
            "gen_macro": round(100.0 * round_tele["generic_macro_acc"], 2),
            "worst": round(100.0 * val_metrics["worst_domain_accuracy"], 2),
            "bal": round(100.0 * val_metrics["macro_domain_balanced_accuracy"], 2),
            "sec": round(record["round_wall_seconds"], 2),
        }), flush=True)

    assert best is not None and best_shared is not None
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    best_round = -int(best[3])
    best_rec = history[best_round]

    save_torch(directory / "best.pt", {
        "identity": identity,
        "variant": variant,
        "best_round": best_round,
        "shared_state": best_shared,
        "private_by_client": best_private,
        "validation": best_rec,
        "best_round_telemetry": best_round_tele,
        "config_hash": hash_json(cfg),
    })

    result = {
        "status": "completed",
        "test_access_allowed": False,
        "identity": identity,
        "variant": variant,
        "paper_name": FEDS3A_PAPER_NAMES[variant],
        "feds3a_frozen_config": FEDS3A_FROZEN_CONFIG,
        "best_round": best_round,
        "executed_rounds": exec_rounds,
        "planned_rounds": planned_rounds,
        "macro_domain_accuracy": best_rec["macro_domain_accuracy"],
        "worst_domain_accuracy": best_rec["worst_domain_accuracy"],
        "pooled_accuracy": best_rec["pooled_accuracy"],
        "per_domain_accuracy": best_rec["per_domain_accuracy"],
        "macro_domain_balanced_accuracy": best_rec["macro_domain_balanced_accuracy"],
        "worst_domain_balanced_accuracy": best_rec["worst_domain_balanced_accuracy"],
        "pooled_balanced_accuracy": best_rec["pooled_balanced_accuracy"],
        "per_domain_balanced_accuracy": best_rec["per_domain_balanced_accuracy"],
        "macro_domain_f1": best_rec["macro_domain_f1"],
        "pooled_macro_f1": best_rec["pooled_macro_f1"],
        "per_domain_macro_f1": best_rec["per_domain_macro_f1"],
        "macro_unsupported_pred_rate": best_rec.get("macro_unsupported_pred_rate", 0.0),
        "validation_loss": best_rec["loss"],
        "best_round_telemetry": best_round_tele,
        "total_parameters": int(hw_profile["total_parameters"]),
        "hardware_profile": hw_profile,
        "peak_cuda_memory_bytes": peak_mem,
        "total_wall_seconds": sum(float(x.get("round_wall_seconds", 0.0)) for x in history),
        "client_sample_counts": counts,
        "client_class_counts": class_counts_by_client,
        "config_hash": hash_json(cfg),
    }
    atomic_write_json(directory / "result.json", result)
    return True


def build_feds3a_specs(
    wave_filter: str,
    datasets_arg: str,
    seeds_arg: str,
    variants_arg: str,
) -> list[dict[str, Any]]:
    if wave_filter == "all_default" and not (datasets_arg or seeds_arg or variants_arg):
        return [
            {
                "order": idx,
                **s,
                "paper_name": FEDS3A_PAPER_NAMES[s["variant"]],
                "run_name": f"{idx:02d}_{s['dataset']}_seed{s['seed']}_{s['variant']}",
            }
            for idx, s in enumerate(FEDS3A_DEFAULT_SPECS, start=1)
        ]

    ds_list = [x.strip() for x in datasets_arg.split(",") if x.strip()] if datasets_arg else list(ALL_DATASETS)
    sd_list = [int(x.strip()) for x in seeds_arg.split(",") if x.strip()] if seeds_arg else [42]
    vr_list = [x.strip() for x in variants_arg.split(",") if x.strip()] if variants_arg else ["r7_04_feds3a_core"]
    specs: list[dict[str, Any]] = []
    idx = 1
    for ds in ds_list:
        for sd in sd_list:
            for vr in vr_list:
                if vr not in FEDS3A_VARIANTS:
                    raise ValueError(f"Unknown FedS3A variant: {vr}")
                specs.append({
                    "order": idx,
                    "wave": "custom",
                    "dataset": ds,
                    "seed": sd,
                    "variant": vr,
                    "paper_name": FEDS3A_PAPER_NAMES[vr],
                    "run_name": f"{idx:02d}_{ds}_seed{sd}_{vr}",
                })
                idx += 1
    return specs


def main() -> int:
    ap = argparse.ArgumentParser(description="FedS3A Dual-RTX-5080 VAL Bake-Off Runner (Zero TEST Access)")
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--wave", default="all_default", choices=("all_default", "custom"))
    ap.add_argument("--datasets", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--variants", default="")
    ap.add_argument("--max-rounds", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--worker-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shared-queue", action="store_true")
    ap.add_argument("--max-hours", type=float, default=168.0)
    args = ap.parse_args()

    root: Path = args.output_root.resolve()
    (root / "runs").mkdir(parents=True, exist_ok=True)

    specs = build_feds3a_specs(args.wave, args.datasets, args.seeds, args.variants)
    plan_path = root / "study_plan.json"
    if not plan_path.exists():
        atomic_write_json(plan_path, {
            "study_id": root.name,
            "wave_mode": args.wave,
            "test_access_allowed": False,
            "feds3a_frozen_config": FEDS3A_FROZEN_CONFIG,
            "total_planned_runs": len(specs),
            "runs": specs,
        })
    else:
        specs = json.loads(plan_path.read_text(encoding="utf-8"))["runs"]

    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    deadline = time.time() + args.max_hours * 3600.0
    max_rounds_override = int(args.max_rounds) if int(args.max_rounds) > 0 else None
    status_file = root / f"status_worker{args.worker_index}.json"

    for spec in specs:
        if not args.shared_queue and ((int(spec["order"]) - 1) % args.num_shards != args.worker_index):
            continue
        run_dir = root / "runs" / spec["run_name"]
        if (run_dir / "result.json").exists():
            continue
        if args.shared_queue and not _try_claim_run(run_dir, args.worker_index):
            continue

        cfg, proj_root, _ = load_unified_dataset_config(spec["dataset"], int(spec["seed"]), args.num_workers)
        dom_clients = unified_domain_client_map(cfg, proj_root)

        atomic_write_json(status_file, {
            "state": "running",
            "pid": os.getpid(),
            "worker_index": args.worker_index,
            "device": str(device),
            "current_run": spec["run_name"],
            "wave": spec.get("wave", ""),
            "updated_epoch": time.time(),
        })
        try:
            seed_everything(int(spec["seed"]), deterministic=True)
            train_loaders, val_loaders, counts = build_train_val_loaders(
                cfg, proj_root, num_workers_override=args.num_workers
            )
            probe_loaders = build_train_probe_loaders(cfg, proj_root)
            seed_everything(int(spec["seed"]), deterministic=True)
            model = build_feds3a_model(int(cfg["num_classes"]), spec["variant"])
            ok = train_one_feds3a_run(
                model,
                spec["variant"],
                train_loaders,
                probe_loaders,
                val_loaders,
                counts,
                cfg,
                run_dir,
                spec,
                device,
                dom_clients,
                max_rounds_override=max_rounds_override,
                deadline=deadline,
            )
            del model, train_loaders, probe_loaders, val_loaders
            if device.type == "cuda":
                torch.cuda.empty_cache()
            summarize_feds3a_bakeoff(root)
            if not ok:
                atomic_write_json(status_file, {"state": "paused_deadline", "last_run": spec["run_name"]})
                return 0
        except Exception as exc:
            err_txt = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            atomic_write_bytes(run_dir / "error.txt", err_txt.encode("utf-8"))
            atomic_write_json(status_file, {"state": "failed", "failed_run": spec["run_name"], "error": str(exc)})
            raise

    summarize_feds3a_bakeoff(root)
    atomic_write_json(status_file, {"state": "completed_all", "worker_index": args.worker_index, "device": str(device)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
