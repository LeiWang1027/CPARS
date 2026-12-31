"""Locked Protocol, Proposition-1 Algebraic Equivalence Audit, & Algorithm-1 Silo-Aware Selector for KBS Scheme 2A.

Implements the joint Antigravity x Codex 6.3-Astra Ultra (`KBS_ROUTE_REVIEW.md`, 2026-12-20) specification:
  - Title: "Where Should Personalization Occur in Lightweight Cross-Silo Federated Learning?
            A Diagnostic Framework for Model Selection"
  - 11 Frozen Arms (`A`..`K`), all strictly `< 1.0M` trainable parameters (verified up to `C = 65`),
    100% unmodified sample-weighted `FedAvg` on shared states, `100 rounds x 5 local epochs`, `batch_size = 128`,
    trained from scratch with paired fresh seeds `45, 46, 47`.
  - Scheme-2A Scope (`213` total training runs):
      * 8 `1.0x`-speed single-stream arms (`A`..`H`) across ALL 7 benchmarks x 3 seeds (`168` runs):
          - 5 development benchmarks (`officecaltech10`, `pacs`, `domainnet10`, `camelyon17`, `fedisic2019`): `TRAIN / VAL` ONLY (`TEST` permanently sealed).
          - 2 clean blind confirmation benchmarks (`nicopp`, `terraincognita`): `TRAIN / round-VAL` during training,
            disjoint `val_select` for offline `Algorithm 1` model selection, and one-time guarded `TEST` confirmation.
      * 3 spatial-adapter mechanism diagnostic arms (`I`, `J`, `K`) across the 5 development benchmarks x 3 seeds (`45` runs)
        for `RQ1` localization & `RQ3` negative-cosine vs single-checkpoint head-removal intervention analysis.
"""
from __future__ import annotations

import copy
import math
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dcrcng.optimization import create_local_optimizer
from dcrcng.reproducibility import derived_seed

from fedarc import eval_bn_for_singleton_batch
from fedccs import (
    FEDCCS_FROZEN_CONFIG,
    FedCCSModel,
    build_fedccs_model,
    centered_classifier_frobenius_distance,
    compute_class_shrinkage_schedule,
    fedccs_private_state_keys,
    train_local_fedccs,
)
from feds3a import (
    FedS3AModel,
    build_feds3a_model,
    compute_sample_bound_scale,
    feds3a_private_state_keys,
    train_local_feds3a,
)
from feds3a_dv import (
    FedS3ADVModel,
    build_feds3a_dv_model,
    feds3a_dv_private_state_keys,
    train_local_feds3a_dv,
)
from kbs_suite_models import HYPERPARAM_REGISTRY, build_kbs_model, kbs_private_state_keys
from models_exp import build_expansion_model, private_state_keys


DEV_5_DATASETS: tuple[str, ...] = (
    "officecaltech10",
    "pacs",
    "domainnet10",
    "camelyon17",
    "fedisic2019",
)
BLIND_2_DATASETS: tuple[str, ...] = (
    "nicopp",
    "terraincognita",
)
ALL_7_DATASETS: tuple[str, ...] = DEV_5_DATASETS + BLIND_2_DATASETS

SCHEME2A_SEEDS: tuple[int, ...] = (45, 46, 47)

SCHEME2A_1X_ARMS: tuple[str, ...] = (
    "A_shared_bn",
    "B_private_bn",
    "C_private_bn_mpcr",
    "D_fedper",
    "E_fedper_mpcr",
    "F_ccs_uniform",
    "G_ccs_classwise",
    "H_fedbn_fedprox",
)
SCHEME2A_SPATIAL_DIAG_ARMS: tuple[str, ...] = (
    "I_feds3a_core",
    "J_feds3a_dv",
    "K_feds3a_dv_h",
)
SCHEME2A_ALL_ARMS: tuple[str, ...] = SCHEME2A_1X_ARMS + SCHEME2A_SPATIAL_DIAG_ARMS

# Deployable 1.0x zero-extra-BN-upload candidate pool B..H for Algorithm 1 (D_fedper is default anchor)
ALGORITHM1_CANDIDATE_ARMS: tuple[str, ...] = (
    "B_private_bn",
    "C_private_bn_mpcr",
    "D_fedper",
    "E_fedper_mpcr",
    "F_ccs_uniform",
    "G_ccs_classwise",
    "H_fedbn_fedprox",
)
ALGORITHM1_DEFAULT_ANCHOR: str = "D_fedper"

SCHEME2A_ARM_NAMES: dict[str, str] = {
    "A_shared_bn": "A: FedAvg (Shared-BN Global Anchor)",
    "B_private_bn": "B: Private-BN (FedBN Shared Classifier)",
    "C_private_bn_mpcr": "C: Private-BN + MPCR (Shared Classifier + Contrast Perturbation)",
    "D_fedper": "D: FedPer-Style (Private-BN + Private Linear Classifier)",
    "E_fedper_mpcr": "E: FedPer + MPCR (Private Linear Classifier + Contrast Perturbation)",
    "F_ccs_uniform": "F: FedCCS-Uniform (FedPer + MPCR + Trace-Matched Uniform Shrinkage)",
    "G_ccs_classwise": "G: FedCCS-Classwise (FedPer + MPCR + Class-Count Shrinkage)",
    "H_fedbn_fedprox": "H: FedBN + FedProx (Private-BN + Shared-Param Proximal mu=0.01)",
    "I_feds3a_core": "I: FedS³A-Core (Single-View Stage-4 Spatial Adapters + MPCR)",
    "J_feds3a_dv": "J: FedS³A-DV (Dual-View Clean Spatial Adapters + Perturbed Generic)",
    "K_feds3a_dv_h": "K: FedS³A-DV-H (Dual-View Spatial Adapters + Private Residual Head)",
}


# ==============================================================================
# PROPOSITION 1: ALGEBRAIC EQUIVALENCE AUDIT OF CENTERED CLASSIFIER SHRINKAGE
# ==============================================================================
@torch.no_grad()
def audit_ccs_algebraic_equivalence(
    class_counts_by_client: Mapping[str, list[int]],
    num_steps_by_client: Mapping[str, int],
    *,
    rho_max: float = float(FEDCCS_FROZEN_CONFIG["rho_max"]),
    n_ref: float = float(FEDCCS_FROZEN_CONFIG["n_ref"]),
    tol: float = 1e-11,
) -> dict[str, Any]:
    """Verify Proposition 1 (`KBS_ROUTE_REVIEW.md` Sec 2.1):

    For `P = I_C - (1/C) 1 1^T`, `A_k = diag(alpha_{k,1}, ..., alpha_{k,C})`, `bar_alpha_k = (1/C) sum_c alpha_{k,c}`:
        `||P A_k P - bar_alpha_k P||_F^2 = (1 - 2 / C) * sum_{c=1}^C (alpha_{k,c} - bar_alpha_k)^2`.

    In particular:
      1. Whenever `C == 2` (binary tasks such as `Camelyon17`), `1 - 2/C == 0`, so `P A_k P == bar_alpha_k P`
         identically for ALL possible class count vectors `n_{k,c}`!
      2. Whenever `n_{k,1} == ... == n_{k,C}` for all clients `k`, `alpha_{k,c} == bar_alpha_k`, so `P A_k P == bar_alpha_k P`.
    """
    per_client: dict[str, dict[str, Any]] = {}
    max_abs_frob = 0.0
    max_rel_frob = 0.0
    min_rel_frob = float("inf")
    max_theorem_check_err = 0.0
    c_num_global: int | None = None

    for cid in sorted(class_counts_by_client):
        counts = [int(x) for x in class_counts_by_client[cid]]
        c_num = len(counts)
        if c_num_global is None:
            c_num_global = c_num
        elif c_num != c_num_global:
            raise ValueError(f"Inconsistent num_classes across clients: {c_num} vs {c_num_global}")

        steps = int(num_steps_by_client[cid])
        # Compute in FP64 for exact theorem verification
        counts_t = torch.tensor(counts, dtype=torch.float64)
        rho_kc = float(rho_max) * (float(n_ref) / (float(n_ref) + float(c_num) * counts_t))
        alpha_vec = 1.0 - torch.pow((1.0 - rho_kc).clamp_min(1e-15), 1.0 / float(steps))
        alpha_bar = float(alpha_vec.mean().item())

        # 1. Closed-form Proposition 1 value
        closed_sq = max(0.0, (1.0 - 2.0 / float(c_num)) * float(((alpha_vec - alpha_bar) ** 2).sum().item()))
        closed_frob = math.sqrt(closed_sq)

        # 2. Explicit dense C x C matrix construction check
        eye = torch.eye(c_num, dtype=torch.float64)
        ones = torch.ones((c_num, c_num), dtype=torch.float64)
        p_mat = eye - ones / float(c_num)
        pap = p_mat @ torch.diag(alpha_vec) @ p_mat
        bar_p = alpha_bar * p_mat
        dense_frob = float(torch.linalg.matrix_norm(pap - bar_p, ord="fro").item())

        theorem_err = abs(closed_frob - dense_frob)
        max_theorem_check_err = max(max_theorem_check_err, theorem_err)

        denom = max(alpha_bar * math.sqrt(max(c_num - 1, 1)), 1e-15)
        rel_frob = dense_frob / denom
        max_abs_frob = max(max_abs_frob, dense_frob)
        max_rel_frob = max(max_rel_frob, rel_frob)
        min_rel_frob = min(min_rel_frob, rel_frob)

        per_client[cid] = {
            "class_counts": counts,
            "num_steps_per_round": steps,
            "alpha_bar": alpha_bar,
            "alpha_min": float(alpha_vec.amin().item()),
            "alpha_max": float(alpha_vec.amax().item()),
            "frob_closed_form": closed_frob,
            "frob_dense_matrix": dense_frob,
            "theorem_abs_error": theorem_err,
            "relative_operator_diff": rel_frob,
        }

    assert c_num_global is not None
    is_equiv = bool(max_abs_frob <= float(tol))
    return {
        "num_classes": c_num_global,
        "is_binary_c2_identity": bool(c_num_global == 2),
        "f_and_g_algebraically_equivalent": is_equiv,
        "deduplicate_arm_if_equivalent": "G_ccs_classwise" if is_equiv else None,
        "max_operator_frob_diff": max_abs_frob,
        "min_relative_operator_diff": 0.0 if min_rel_frob == float("inf") else min_rel_frob,
        "max_relative_operator_diff": max_rel_frob,
        "max_proposition1_proof_error": max_theorem_check_err,
        "per_client": per_client,
    }


# ==============================================================================
# ALGORITHM 1: EQUIVALENCE AUDIT & SILO-AWARE MINIMAX-REGRET MODEL SELECTION
# ==============================================================================
def run_algorithm1_silo_aware_selection(
    per_silo_val_scores: Mapping[str, Mapping[str, float]],
    *,
    equivalence_audit: Mapping[str, Any],
    upload_bytes_by_arm: Mapping[str, int],
    candidate_arms: tuple[str, ...] = ALGORITHM1_CANDIDATE_ARMS,
    anchor_arm: str = ALGORITHM1_DEFAULT_ANCHOR,
    macro_tol: float = 1e-12,
) -> dict[str, Any]:
    """Execute pre-locked `Algorithm 1` (`KBS_ROUTE_REVIEW.md` Sec 2.2) strictly on selection-VAL scores:

      1. Equivalence Deduplication: exclude `G_ccs_classwise` if Proposition 1 flags `F == G` across all silos.
      2. Compute per-arm macro mean `bar_a_m = (1/K) sum_k a_{m,k}`, worst-silo accuracy `w_m = min_k a_{m,k}`,
         and per-silo best candidate envelope `b_k = max_{j in M_dedup} a_{j,k}`.
      3. For feasible candidates `{m in M_dedup : bar_a_m >= bar_a_D - macro_tol}`, select `m*` minimizing
         maximum institutional regret `R(m) = max_k (b_k - a_{m,k})`.
      4. Deterministic tie-break: `(R(m) asc, -bar_a_m asc, upload_bytes asc, arm_id asc)`.
      5. Also output locked comparator rules (`Fixed-D`, `Val-Macro-Best`, `Val-WorstSilo-Best`).
    """
    excluded_equiv: list[str] = []
    dedup_pool: list[str] = []
    drop_arm = equivalence_audit.get("deduplicate_arm_if_equivalent")
    for arm in candidate_arms:
        if arm not in per_silo_val_scores:
            raise KeyError(f"Missing selection-VAL scores for candidate arm {arm}")
        if drop_arm is not None and arm == str(drop_arm):
            excluded_equiv.append(arm)
            continue
        dedup_pool.append(arm)

    if anchor_arm not in dedup_pool:
        raise ValueError(f"Anchor arm {anchor_arm} must remain in deduplicated candidate pool {dedup_pool}")

    silos = sorted(per_silo_val_scores[anchor_arm].keys())
    if not silos:
        raise ValueError("Empty silo set in selection-VAL scores")
    for arm in dedup_pool:
        if sorted(per_silo_val_scores[arm].keys()) != silos:
            raise ValueError(f"Silo key mismatch on arm {arm}")

    # Envelope b_k over deduplicated candidate pool
    silo_envelope: dict[str, float] = {
        k: max(float(per_silo_val_scores[m][k]) for m in dedup_pool)
        for k in silos
    }

    arm_stats: dict[str, dict[str, Any]] = {}
    for m in dedup_pool:
        scores_m = {k: float(per_silo_val_scores[m][k]) for k in silos}
        macro_m = sum(scores_m.values()) / float(len(silos))
        worst_k = min(silos, key=lambda k: (scores_m[k], k))
        regrets_m = {k: float(silo_envelope[k] - scores_m[k]) for k in silos}
        bottleneck_k = max(silos, key=lambda k: (regrets_m[k], k))
        arm_stats[m] = {
            "macro_acc": macro_m,
            "worst_silo_acc": scores_m[worst_k],
            "worst_silo_id": worst_k,
            "max_regret": regrets_m[bottleneck_k],
            "bottleneck_regret_silo": bottleneck_k,
            "per_silo_acc": scores_m,
            "per_silo_regret": regrets_m,
            "upload_bytes_per_round": int(upload_bytes_by_arm[m]),
        }

    anchor_macro = float(arm_stats[anchor_arm]["macro_acc"])
    feasible_arms = [
        m for m in dedup_pool
        if float(arm_stats[m]["macro_acc"]) + float(macro_tol) >= anchor_macro
    ]
    for m in dedup_pool:
        arm_stats[m]["feasible_vs_anchor"] = bool(m in feasible_arms)

    # Algorithm 1 (Ours): Minimax-Regret among macro-non-inferior feasible candidates
    alg1_choice = min(
        feasible_arms,
        key=lambda m: (
            round(float(arm_stats[m]["max_regret"]), 12),
            -round(float(arm_stats[m]["macro_acc"]), 12),
            int(upload_bytes_by_arm[m]),
            m,
        ),
    )

    # Comparator 1: Fixed-D (`D_fedper`)
    fixed_d_choice = anchor_arm

    # Comparator 2: Val-Macro-Best
    val_macro_choice = min(
        dedup_pool,
        key=lambda m: (
            -round(float(arm_stats[m]["macro_acc"]), 12),
            round(float(arm_stats[m]["max_regret"]), 12),
            int(upload_bytes_by_arm[m]),
            m,
        ),
    )

    # Comparator 3: Val-WorstSilo-Best
    val_worst_choice = min(
        dedup_pool,
        key=lambda m: (
            -round(float(arm_stats[m]["worst_silo_acc"]), 12),
            -round(float(arm_stats[m]["macro_acc"]), 12),
            int(upload_bytes_by_arm[m]),
            m,
        ),
    )

    return {
        "candidate_arms_initial": list(candidate_arms),
        "excluded_algebraically_equivalent_arms": excluded_equiv,
        "deduplicated_pool": dedup_pool,
        "feasible_pool": feasible_arms,
        "anchor_arm": anchor_arm,
        "anchor_val_macro_acc": anchor_macro,
        "silo_best_envelope": silo_envelope,
        "candidate_summaries": arm_stats,
        "selected_by_rule": {
            "algorithm1_minimax_regret_ours": alg1_choice,
            "fixed_anchor_fedper": fixed_d_choice,
            "val_macro_best": val_macro_choice,
            "val_worst_silo_best": val_worst_choice,
        },
        "matches_fixed_fedper": bool(alg1_choice == fixed_d_choice),
        "matches_val_macro_best": bool(alg1_choice == val_macro_choice),
        "matches_val_worst_silo_best": bool(alg1_choice == val_worst_choice),
        "total_selection_candidates_trained": len(candidate_arms),
    }


def evaluate_locked_selection_on_test(
    locked_selection: Mapping[str, Any],
    per_silo_test_scores: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Compute one-time post-unsealing TEST regret & accuracy table for all pre-locked selection rules."""
    dedup_pool = list(locked_selection["deduplicated_pool"])
    silos = sorted(per_silo_test_scores[dedup_pool[0]].keys())
    test_envelope = {
        k: max(float(per_silo_test_scores[m][k]) for m in dedup_pool)
        for k in silos
    }
    arm_test_metrics: dict[str, dict[str, Any]] = {}
    for m in dedup_pool:
        sc = {k: float(per_silo_test_scores[m][k]) for k in silos}
        reg = {k: float(test_envelope[k] - sc[k]) for k in silos}
        arm_test_metrics[m] = {
            "test_macro_acc": sum(sc.values()) / float(len(silos)),
            "test_worst_silo_acc": min(sc.values()),
            "test_max_regret": max(reg.values()),
            "per_silo_test_acc": sc,
            "per_silo_test_regret": reg,
        }

    rule_outcomes: dict[str, dict[str, Any]] = {}
    for rule_name, chosen_arm in locked_selection["selected_by_rule"].items():
        rule_outcomes[rule_name] = {
            "chosen_arm": chosen_arm,
            **arm_test_metrics[str(chosen_arm)],
        }
    return {
        "test_silo_best_envelope": test_envelope,
        "deduplicated_arm_test_metrics": arm_test_metrics,
        "rule_test_outcomes": rule_outcomes,
    }


# ==============================================================================
# UNIFIED 11-ARM (`A`..`K`) BUILDER, PRIVATE-STATE KEYS, & LOCAL TRAINER
# ==============================================================================
def build_scheme2a_model(arm: str, num_classes: int) -> nn.Module:
    if arm not in SCHEME2A_ALL_ARMS:
        raise ValueError(f"Unknown Scheme-2A arm: {arm}")
    c = int(num_classes)
    if arm == "A_shared_bn":
        return build_expansion_model(c, "ours_shared_bn")
    if arm == "B_private_bn":
        return build_feds3a_model(c, "r7_00_private_bn")
    if arm == "C_private_bn_mpcr":
        return build_feds3a_model(c, "r7_00m_mpcr_only")
    if arm == "D_fedper":
        return build_feds3a_model(c, "r7_01_fedper")
    if arm == "E_fedper_mpcr":
        return build_fedccs_model(c, "r10_c0_fedper_mpcr")
    if arm == "F_ccs_uniform":
        return build_fedccs_model(c, "r10_c1_uniform_shrink")
    if arm == "G_ccs_classwise":
        return build_fedccs_model(c, "r10_c2_classwise_shrink")
    if arm == "H_fedbn_fedprox":
        return build_kbs_model(c, "combo_fedbn_fedprox")
    if arm == "I_feds3a_core":
        return build_feds3a_model(c, "r7_04_feds3a_core")
    if arm == "J_feds3a_dv":
        return build_feds3a_dv_model(c, "r9_01_feds3a_dv")
    if arm == "K_feds3a_dv_h":
        return build_feds3a_dv_model(c, "r9_02_feds3a_dv_h")
    raise AssertionError(arm)


def scheme2a_private_state_keys(arm: str, model: nn.Module) -> set[str]:
    if arm == "A_shared_bn":
        return private_state_keys(model, "ours_shared_bn")  # empty set()
    if arm in {"B_private_bn", "C_private_bn_mpcr", "D_fedper", "I_feds3a_core"}:
        assert isinstance(model, FedS3AModel)
        return feds3a_private_state_keys(model)
    if arm in {"E_fedper_mpcr", "F_ccs_uniform", "G_ccs_classwise"}:
        assert isinstance(model, FedCCSModel)
        return fedccs_private_state_keys(model)
    if arm == "H_fedbn_fedprox":
        return kbs_private_state_keys(model, "combo_fedbn_fedprox")
    if arm in {"J_feds3a_dv", "K_feds3a_dv_h"}:
        assert isinstance(model, FedS3ADVModel)
        return feds3a_dv_private_state_keys(model)
    raise ValueError(f"Unknown Scheme-2A arm: {arm}")


def profile_scheme2a_arm(arm: str, num_classes: int) -> dict[str, Any]:
    """Audit trainable params (`< 1,000,000`), shared upload bytes, BN buffer bytes, and private state bytes."""
    model = build_scheme2a_model(arm, num_classes)
    priv_keys = scheme2a_private_state_keys(arm, model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    sd = model.state_dict()
    shared_bytes = 0
    shared_bn_bytes = 0
    private_bytes = 0
    bn_module_names = {
        name for name, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
    }
    for k, t in sd.items():
        nbytes = int(t.numel() * t.element_size())
        if k in priv_keys:
            private_bytes += nbytes
        else:
            shared_bytes += nbytes
            prefix = k.rsplit(".", 1)[0] if "." in k else ""
            if prefix in bn_module_names:
                shared_bn_bytes += nbytes

    return {
        "arm": arm,
        "num_classes": int(num_classes),
        "trainable_params": int(trainable_params),
        "strict_under_1m_budget": bool(trainable_params < 1_000_000),
        "shared_upload_bytes_per_round": int(shared_bytes),
        "shared_bn_upload_bytes_per_round": int(shared_bn_bytes),
        "private_state_bytes": int(private_bytes),
        "num_shared_tensors": sum(1 for k in sd if k not in priv_keys),
        "num_private_tensors": sum(1 for k in sd if k in priv_keys),
    }


def _train_local_standard_or_prox(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
    epochs: int,
    lr: float,
    optimizer_config: Mapping[str, object],
    label_smoothing: float,
    grad_clip_norm: float,
    global_seed: int,
    round_id: int,
    client_id: str,
    prox_mu: float = 0.0,
    priv_keys: set[str] | None = None,
) -> dict[str, float]:
    """Singleton-BN-safe local training for `A_shared_bn` (`prox_mu=0`) and `H_fedbn_fedprox` (`prox_mu=0.01`)."""
    resolved = dict(optimizer_config)
    opt_name = str(resolved.pop("name"))
    resolved["lr"] = float(lr)
    optimizer = create_local_optimizer(opt_name, model.parameters(), resolved)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    shared_refs: list[tuple[nn.Parameter, Tensor]] = []
    if float(prox_mu) > 0.0:
        pk = priv_keys or set()
        shared_refs = [
            (p, p.detach().clone())
            for name, p in model.named_parameters()
            if p.requires_grad and name not in pk
        ]

    model.train()
    loss_sum = 0.0
    prox_sum = 0.0
    visits = 0
    steps = 0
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
                logits = model(images)
                ce = criterion(logits, labels)
                if shared_refs:
                    prox = sum((p - p0).pow(2).sum() for p, p0 in shared_refs)
                    loss = ce + 0.5 * float(prox_mu) * prox
                    prox_val = float(prox.detach().item())
                else:
                    loss = ce
                    prox_val = 0.0
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite local loss (prox_mu={prox_mu})")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
                if not torch.isfinite(norm):
                    raise FloatingPointError(f"non-finite grad norm (prox_mu={prox_mu})")
                optimizer.step()
            loss_sum += float(loss.detach().item()) * bsz
            prox_sum += prox_val * bsz
            visits += bsz
            steps += 1
    del optimizer
    denom = max(visits, 1)
    return {
        "loss": loss_sum / denom,
        "prox_term": prox_sum / denom,
        "steps": float(steps),
        "sample_visits": float(visits),
    }


def train_local_scheme2a(
    arm: str,
    model: nn.Module,
    loader: Any,
    *,
    class_counts: list[int],
    n_client_samples: int,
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
) -> dict[str, Any]:
    if arm == "A_shared_bn":
        return _train_local_standard_or_prox(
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
            prox_mu=0.0,
            priv_keys=priv_keys,
        )
    if arm == "H_fedbn_fedprox":
        mu = float(HYPERPARAM_REGISTRY["combo_fedbn_fedprox"]["mu"])
        return _train_local_standard_or_prox(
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
            prox_mu=mu,
            priv_keys=priv_keys,
        )
    if arm in {"B_private_bn", "C_private_bn_mpcr", "D_fedper", "I_feds3a_core"}:
        assert isinstance(model, FedS3AModel)
        return train_local_feds3a(
            model,
            loader,
            n_client_samples=n_client_samples,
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
    if arm in {"E_fedper_mpcr", "F_ccs_uniform", "G_ccs_classwise"}:
        assert isinstance(model, FedCCSModel)
        return train_local_fedccs(
            model,
            loader,
            client_class_counts=class_counts,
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
    if arm in {"J_feds3a_dv", "K_feds3a_dv_h"}:
        assert isinstance(model, FedS3ADVModel)
        return train_local_feds3a_dv(
            model,
            loader,
            n_client_samples=n_client_samples,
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
    raise ValueError(f"Unknown Scheme-2A arm: {arm}")


# ==============================================================================
# RQ3 SINGLE-CHECKPOINT HEAD-OFF INTERVENTION & RQ4 HEAD DIVERGENCE DIAGNOSTICS
# ==============================================================================
@torch.no_grad()
def evaluate_rq3_head_off_intervention(
    model: FedS3ADVModel,
    composed_states_by_client: Mapping[str, Mapping[str, Tensor]],
    val_loaders: Mapping[str, Any],
    domain_clients: Mapping[str, str],
    client_sizes: Mapping[str, int],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """RQ3 (`KBS_ROUTE_REVIEW.md` Sec 2.3): On the SAME selected `K_feds3a_dv_h` checkpoint, compare:
      - Full `K` (`spatial adapters + private residual head ON`) vs
      - `K (Head-OFF)` (`disable_private_head=True` at inference on the identical checkpoint)
      Recording accuracy delta, true-class logit margin delta, and centered residual cosine `cos(r_spatial, r_head)`.
    """
    if model.private_delta_head is None:
        raise ValueError("RQ3 head-off intervention applies only to K_feds3a_dv_h")

    per_domain: dict[str, dict[str, float]] = {}
    on_accs: list[float] = []
    off_accs: list[float] = []
    margin_deltas: list[float] = []
    cos_list: list[float] = []

    for dom in sorted(val_loaders):
        cid = domain_clients[dom]
        s_k = compute_sample_bound_scale(int(client_sizes[cid]))
        full_state = composed_states_by_client[cid]

        model.load_state_dict(full_state, strict=True)
        model.eval()
        zp_on_list: list[Tensor] = []
        zp_off_list: list[Tensor] = []
        y_list: list[Tensor] = []
        cos_batches: list[float] = []
        rsp_batches: list[float] = []
        rhd_batches: list[float] = []
        for images, labels in val_loaders[dom]:
            if labels.numel() == 0:
                continue
            imgs = images.to(device, non_blocking=device.type == "cuda")
            _, _, zp_on, tele = model.forward_dual_view(imgs, s_k=s_k, disable_private_head=False)
            _, _, zp_off, _ = model.forward_dual_view(imgs, s_k=s_k, disable_private_head=True)
            zp_on_list.append(zp_on.detach().cpu())
            zp_off_list.append(zp_off.detach().cpu())
            y_list.append(labels.detach().cpu().long())
            cos_batches.append(float(tele["r_spatial_head_cos"]))
            rsp_batches.append(float(tele["r_spatial_rms"]))
            rhd_batches.append(float(tele["r_head_rms"]))

        z_on = torch.cat(zp_on_list, dim=0)
        z_off = torch.cat(zp_off_list, dim=0)
        y = torch.cat(y_list, dim=0)

        acc_on = float((z_on.argmax(dim=1) == y).float().mean().item())
        acc_off = float((z_off.argmax(dim=1) == y).float().mean().item())

        # True-class classification margin: z_y - max_{c != y} z_c
        idx = torch.arange(y.numel())
        z_on_true = z_on[idx, y]
        z_on_masked = z_on.clone()
        z_on_masked[idx, y] = -1e9
        margin_on = z_on_true - z_on_masked.amax(dim=1)

        z_off_true = z_off[idx, y]
        z_off_masked = z_off.clone()
        z_off_masked[idx, y] = -1e9
        margin_off = z_off_true - z_off_masked.amax(dim=1)

        m_delta = float((margin_on - margin_off).mean().item())
        cos_dom = sum(cos_batches) / max(len(cos_batches), 1)

        on_accs.append(acc_on)
        off_accs.append(acc_off)
        margin_deltas.append(m_delta)
        cos_list.append(cos_dom)

        per_domain[dom] = {
            "acc_head_on": acc_on,
            "acc_head_off": acc_off,
            "keep_minus_remove_head_pp": 100.0 * (acc_on - acc_off),
            "true_class_margin_on": float(margin_on.mean().item()),
            "true_class_margin_off": float(margin_off.mean().item()),
            "margin_keep_minus_remove": m_delta,
            "r_spatial_head_cos": cos_dom,
            "r_spatial_rms": sum(rsp_batches) / max(len(rsp_batches), 1),
            "r_head_rms": sum(rhd_batches) / max(len(rhd_batches), 1),
        }

    macro_on = sum(on_accs) / len(on_accs)
    macro_off = sum(off_accs) / len(off_accs)
    return {
        "macro_acc_head_on": macro_on,
        "macro_acc_head_off": macro_off,
        "macro_keep_minus_remove_head_pp": 100.0 * (macro_on - macro_off),
        "macro_margin_keep_minus_remove": sum(margin_deltas) / len(margin_deltas),
        "macro_r_spatial_head_cos": sum(cos_list) / len(cos_list),
        "per_domain": per_domain,
    }


@torch.no_grad()
def compute_rq4_head_divergence_metrics(
    model: FedCCSModel,
    composed_states_by_client: Mapping[str, Mapping[str, Tensor]],
    val_loaders: Mapping[str, Any],
    domain_clients: Mapping[str, str],
    *,
    num_classes: int,
    label_smoothing: float,
    device: torch.device,
) -> dict[str, Any]:
    """RQ4 (`KBS_ROUTE_REVIEW.md` Sec 1.3 & 2.3): Report BOTH raw `||P(U_k - G)||_F` AND dimension-normalized
    `||P(U_k - G)||_F / sqrt(C - 1)`, plus local VAL loss gap `CE_LS(z_ref) - CE_LS(z_priv)`.
    """
    if model.get_shared_ref_classifier() is None:
        return {}
    norm_factor = math.sqrt(max(int(num_classes) - 1, 1))
    per_dom: dict[str, dict[str, float]] = {}
    raw_dists: list[float] = []
    norm_dists: list[float] = []
    loss_gaps: list[float] = []

    for dom in sorted(val_loaders):
        cid = domain_clients[dom]
        model.load_state_dict(composed_states_by_client[cid], strict=True)
        model.eval()
        priv_cls = model.get_private_classifier()
        ref_cls = model.get_shared_ref_classifier()
        assert ref_cls is not None
        raw_d = centered_classifier_frobenius_distance(priv_cls.weight, ref_cls.weight)
        norm_d = raw_d / norm_factor

        lp_sum = 0.0
        lg_sum = 0.0
        n_tot = 0
        for images, labels in val_loaders[dom]:
            bsz = int(labels.numel())
            if bsz == 0:
                continue
            imgs = images.to(device, non_blocking=device.type == "cuda")
            lbls = labels.to(device, non_blocking=device.type == "cuda")
            zp, zg = model.forward_eval_dual(imgs)
            lp_sum += float(F.cross_entropy(zp, lbls, label_smoothing=float(label_smoothing)).item()) * bsz
            lg_sum += float(F.cross_entropy(zg, lbls, label_smoothing=float(label_smoothing)).item()) * bsz
            n_tot += bsz

        lp = lp_sum / max(n_tot, 1)
        lg = lg_sum / max(n_tot, 1)
        gap = lg - lp
        raw_dists.append(raw_d)
        norm_dists.append(norm_d)
        loss_gaps.append(gap)
        per_dom[dom] = {
            "raw_centered_frob": raw_d,
            "normalized_centered_frob": norm_d,
            "val_loss_priv": lp,
            "val_loss_ref": lg,
            "val_loss_ref_minus_priv": gap,
        }

    return {
        "mean_raw_centered_frob": sum(raw_dists) / len(raw_dists),
        "mean_normalized_centered_frob": sum(norm_dists) / len(norm_dists),
        "mean_val_loss_ref_minus_priv": sum(loss_gaps) / len(loss_gaps),
        "per_domain": per_dom,
    }
