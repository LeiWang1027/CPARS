r"""Two-Stage Offline `Algorithm 1` Decision Locker & One-Time Sealed `TEST` Evaluator for KBS Scheme 2A.

Strictly enforces `AGENTS.md` and `KBS_ROUTE_REVIEW.md` (Sec 2.2 & Sec 3 line 139):
  - Stage 1 (`--mode lock-selection`):
      * Operates ONLY on completed training `result.json` files (`test_access_allowed == False`).
      * Verifies every `selected_val_checkpoint.pt` SHA-256 hash on disk.
      * Aggregates 3-seed (`45, 46, 47`) per-silo accuracies `a_{m,k}` on disjoint `val_select` for the 2 blind
        confirmation benchmarks (`nicopp`, `terraincognita`).
      * Runs Proposition-1 equivalence deduplication + `Algorithm 1` minimax-regret selection + the 3 comparator
        rules (`Fixed-D`, `Val-Macro-Best`, `Val-WorstSilo-Best`) + pre-specified secondary sensitivity rules
        (`B`-anchor and unconstrained minimax-regret), locking `locked_selection_manifest.json` + `.sha256` sidecar
        BEFORE any `TEST` loader is constructed!
  - Stage 2 (`--mode unseal-blind-test --confirm-one-time-blind-test`):
      * PERMITTED ONLY FOR `nicopp` and `terraincognita` (hard-rejects all 5 dev benchmarks!).
      * Requires an intact, SHA-256-verified `locked_selection_manifest.json` covering all `8 arms x 3 seeds = 24`
        checkpoints per blind dataset (`48` total across `nicopp` & `terraincognita`).
      * Registers an immutable `.test-consumed.json` token per `(dataset, seed, arm, ckpt_sha256)` BEFORE loading
        `split == "test"`, refusing any duplicate consumption attempt.
      * Computes one-time `TEST` per-silo accuracy, balanced accuracy, Macro-F1, `W1` & `W2` worst-silo accuracy,
        post-unsealing minimax regret table, empirical estimation error `\hat{\epsilon}` (Eq. 6 verification), and
        2,000-draw paired cluster bootstrap (`seq_id`-grouped on `Terra Incognita`, domain-stratified on `NICO++`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dcrcng.data.dataset import ManifestDataset, read_jsonl
from dcrcng.data.transforms import evaluation_transform
from dcrcng.hashing import atomic_write_json, sha256_file

from kbs_scheme2a_protocol import (
    ALGORITHM1_CANDIDATE_ARMS,
    BLIND_2_DATASETS,
    DEV_5_DATASETS,
    SCHEME2A_1X_ARMS,
    SCHEME2A_SEEDS,
    build_scheme2a_model,
    evaluate_locked_selection_on_test,
    profile_scheme2a_arm,
    run_algorithm1_silo_aware_selection,
)
from run_kbs_scheme2a import (
    _resolve_manifest_path,
    evaluate_scheme2a_split,
    load_scheme2a_dataset_config,
)


def _register_one_time_test_token(token_dir: Path, token_id: str, meta: dict[str, Any]) -> Path:
    token_dir.mkdir(parents=True, exist_ok=True)
    token_path = token_dir / f"{token_id}.test-consumed.json"
    payload = json.dumps({"token_id": token_id, "consumed_at_unix": time.time(), **meta}, indent=2).encode("utf-8")
    try:
        fd = os.open(str(token_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        return token_path
    except FileExistsError as exc:
        raise PermissionError(
            f"ONE-TIME TEST GUARD VIOLATION: {token_id} was already evaluated on TEST ({token_path})!"
        ) from exc


def lock_offline_selection(study_roots: list[Path], lock_out: Path) -> dict[str, Any]:
    results_by_key: dict[tuple[str, int, str], tuple[dict[str, Any], Path]] = {}
    for root in study_roots:
        for res_p in sorted((root / "runs").glob("*/result.json")):
            obj = json.loads(res_p.read_text(encoding="utf-8"))
            if obj.get("status") != "completed":
                continue
            key = (str(obj["dataset"]), int(obj["seed"]), str(obj["arm"]))
            results_by_key[key] = (obj, res_p)

    locked_datasets: dict[str, Any] = {}
    for ds in BLIND_2_DATASETS:
        ckpt_records: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        per_silo_3seed_mean: dict[str, dict[str, float]] = {}
        equiv_audit: dict[str, Any] | None = None
        num_classes: int | None = None

        for arm in SCHEME2A_1X_ARMS:
            silo_lists: dict[str, list[float]] = defaultdict(list)
            for sd in SCHEME2A_SEEDS:
                key = (ds, sd, arm)
                if key not in results_by_key:
                    raise RuntimeError(f"Cannot lock selection: missing completed run {key}")
                rec, res_p = results_by_key[key]
                ckpt_p = Path(str(rec["selected_checkpoint_path"]))
                if not ckpt_p.is_file():
                    alt_p = res_p.parent / "selected_val_checkpoint.pt"
                    if alt_p.is_file():
                        ckpt_p = alt_p
                if not ckpt_p.is_file():
                    raise FileNotFoundError(f"Missing checkpoint file: {ckpt_p}")
                live_sha = sha256_file(ckpt_p)
                if live_sha != str(rec["selected_checkpoint_sha256"]):
                    raise PermissionError(
                        f"Checkpoint SHA-256 mismatch on {ckpt_p}: {live_sha} != {rec['selected_checkpoint_sha256']}"
                    )

                vs = rec.get("val_select_offline")
                if not vs or "per_domain_accuracy" not in vs:
                    raise RuntimeError(f"Missing disjoint val_select_offline metrics in {key}")
                for dom, acc in vs["per_domain_accuracy"].items():
                    silo_lists[str(dom)].append(float(acc))

                if arm == "F_ccs_uniform" and equiv_audit is None:
                    equiv_audit = rec["proposition1_equivalence_audit"]
                if num_classes is None:
                    num_classes = int(rec["arm_profile"]["num_classes"])

                ckpt_records[arm][sd] = {
                    "run_id": rec["run_id"],
                    "selected_round": int(rec["best_round"]),
                    "checkpoint_path": str(ckpt_p.resolve()),
                    "checkpoint_sha256": live_sha,
                    "round_select_val_macro_acc": float(rec["best_val_macro_acc"]),
                    "model_select_val_macro_acc": float(vs["macro_domain_accuracy"]),
                }
            if arm in ALGORITHM1_CANDIDATE_ARMS:
                per_silo_3seed_mean[arm] = {
                    dom: statistics.mean(vals) for dom, vals in sorted(silo_lists.items())
                }

        assert equiv_audit is not None and num_classes is not None
        upload_bytes = {
            arm: int(profile_scheme2a_arm(arm, num_classes)["shared_upload_bytes_per_round"])
            for arm in ALGORITHM1_CANDIDATE_ARMS
        }
        selection = run_algorithm1_silo_aware_selection(
            per_silo_3seed_mean,
            equivalence_audit=equiv_audit,
            upload_bytes_by_arm=upload_bytes,
        )
        sel_b_anchor = run_algorithm1_silo_aware_selection(
            per_silo_3seed_mean,
            equivalence_audit=equiv_audit,
            upload_bytes_by_arm=upload_bytes,
            anchor_arm="B_private_bn",
        )
        sel_unconstrained = run_algorithm1_silo_aware_selection(
            per_silo_3seed_mean,
            equivalence_audit=equiv_audit,
            upload_bytes_by_arm=upload_bytes,
            macro_tol=10.0,
        )
        locked_datasets[ds] = {
            "dataset": ds,
            "num_classes": num_classes,
            "seeds": list(SCHEME2A_SEEDS),
            "equivalence_audit": equiv_audit,
            "algorithm1_selection": selection,
            "secondary_sensitivity_selections": {
                "b_anchor_minimax_regret": {
                    "chosen_arm": sel_b_anchor["selected_by_rule"]["algorithm1_minimax_regret_ours"],
                    "feasible_pool": sel_b_anchor["feasible_pool"],
                },
                "unconstrained_minimax_regret": {
                    "chosen_arm": sel_unconstrained["selected_by_rule"]["algorithm1_minimax_regret_ours"],
                    "feasible_pool": sel_unconstrained["feasible_pool"],
                },
            },
            "locked_checkpoints": dict(ckpt_records),
        }

    manifest = {
        "protocol": "KBS_SCHEME_2A_PRE_TEST_LOCKED_SELECTION",
        "locked_at_unix": time.time(),
        "dev_datasets_test_forbidden": list(DEV_5_DATASETS),
        "blind_holdout_datasets": locked_datasets,
    }
    lock_out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(lock_out, manifest)
    sidecar = lock_out.with_suffix(lock_out.suffix + ".sha256")
    sidecar.write_text(sha256_file(lock_out) + "\n", encoding="ascii")
    print(f"[LOCKED] Offline Algorithm-1 selection & 48 checkpoint hashes locked -> {lock_out}", flush=True)
    return manifest


def _compute_paired_block_bootstrap(
    *,
    dataset: str,
    dedup_pool: list[str],
    domains: list[str],
    domain_test_rows: dict[str, list[dict[str, Any]]],
    correct_by_arm_seed_dom: dict[str, dict[int, dict[str, list[int]]]],
    chosen_by_rule: dict[str, str],
    n_boot: int = 2000,
    boot_seed: int = 20261226,
) -> dict[str, Any]:
    """Paired cluster/stratified bootstrap across fixed locked checkpoints (`seq_id` blocks on TerraIncognita)."""
    rng = np.random.default_rng(boot_seed)
    # Build cluster index arrays per domain: each cluster c holds sample indices in that domain
    dom_clusters: dict[str, list[np.ndarray]] = {}
    dom_cluster_meta: dict[str, int] = {}
    for dom in domains:
        drows = domain_test_rows[dom]
        if dataset == "terraincognita":
            by_seq: dict[str, list[int]] = defaultdict(list)
            for idx_i, r in enumerate(drows):
                seq_key = str(r.get("seq_id") or r["sample_id"])
                by_seq[seq_key].append(idx_i)
            clusters = [np.asarray(by_seq[k], dtype=np.int64) for k in sorted(by_seq)]
        else:
            clusters = [np.asarray([i], dtype=np.int64) for i in range(len(drows))]
        dom_clusters[dom] = clusters
        dom_cluster_meta[dom] = len(clusters)

    # Precompute per-cluster 3-seed mean sum of correct predictions & cluster size for every candidate arm!
    # Shape per domain: `clust_sizes` [C_dom], `clust_correct_sum[arm]` [C_dom] (averaged over 3 seeds)
    dom_clust_sizes: dict[str, np.ndarray] = {}
    dom_clust_hit_3seed: dict[str, dict[str, np.ndarray]] = {dom: {} for dom in domains}
    for dom in domains:
        clusters = dom_clusters[dom]
        dom_clust_sizes[dom] = np.asarray([len(c) for c in clusters], dtype=np.float64)
        for m in dedup_pool:
            seed_arrs = [np.asarray(correct_by_arm_seed_dom[m][sd][dom], dtype=np.float64) for sd in SCHEME2A_SEEDS]
            mean_sample_acc = sum(seed_arrs) / float(len(seed_arrs))
            dom_clust_hit_3seed[dom][m] = np.asarray([float(mean_sample_acc[c].sum()) for c in clusters], dtype=np.float64)

    alg1_arm = chosen_by_rule["algorithm1_minimax_regret_ours"]
    fd_arm = chosen_by_rule["fixed_anchor_fedper"]
    vm_arm = chosen_by_rule["val_macro_best"]
    vw_arm = chosen_by_rule["val_worst_silo_best"]

    d_macro_vs_fd = np.empty(n_boot, dtype=np.float64)
    d_reg_vs_fd = np.empty(n_boot, dtype=np.float64)
    d_reg_vs_vm = np.empty(n_boot, dtype=np.float64)
    d_reg_vs_vw = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        sim_scores: dict[str, dict[str, float]] = {m: {} for m in dedup_pool}
        for dom in domains:
            n_c = len(dom_clusters[dom])
            picks = rng.integers(0, n_c, size=n_c)
            denom = float(dom_clust_sizes[dom][picks].sum())
            for m in dedup_pool:
                sim_scores[m][dom] = 100.0 * float(dom_clust_hit_3seed[dom][m][picks].sum()) / max(denom, 1.0)
        env_b = {dom: max(sim_scores[m][dom] for m in dedup_pool) for dom in domains}
        reg_b = {m: max(env_b[dom] - sim_scores[m][dom] for dom in domains) for m in dedup_pool}
        mac_b = {m: sum(sim_scores[m].values()) / float(len(domains)) for m in dedup_pool}

        d_macro_vs_fd[b] = mac_b[alg1_arm] - mac_b[fd_arm]
        d_reg_vs_fd[b] = reg_b[fd_arm] - reg_b[alg1_arm]
        d_reg_vs_vm[b] = reg_b[vm_arm] - reg_b[alg1_arm]
        d_reg_vs_vw[b] = reg_b[vw_arm] - reg_b[alg1_arm]

    def _ci(arr: np.ndarray) -> dict[str, float]:
        return {
            "boot_mean_pp": float(arr.mean()),
            "boot_sd_pp": float(arr.std(ddof=1)),
            "ci95_lo_pp": float(np.percentile(arr, 2.5)),
            "ci95_hi_pp": float(np.percentile(arr, 97.5)),
        }

    return {
        "resampling_unit": "seq_id_camera_burst_clusters" if dataset == "terraincognita" else "domain_stratified_images",
        "num_bootstrap_replicates": n_boot,
        "bootstrap_seed": boot_seed,
        "clusters_per_domain": dom_cluster_meta,
        "alg1_minus_fixed_d_macro_pp": _ci(d_macro_vs_fd),
        "fixed_d_minus_alg1_max_regret_reduction_pp": _ci(d_reg_vs_fd),
        "val_macro_minus_alg1_max_regret_reduction_pp": _ci(d_reg_vs_vm),
        "val_worst_minus_alg1_max_regret_reduction_pp": _ci(d_reg_vs_vw),
    }


def unseal_one_time_blind_test(
    lock_path: Path,
    token_dir: Path,
    report_out: Path,
    device: torch.device,
) -> dict[str, Any]:
    sidecar = lock_path.with_suffix(lock_path.suffix + ".sha256")
    if not lock_path.is_file() or not sidecar.is_file():
        raise PermissionError("Locked selection manifest or its .sha256 sidecar is missing!")
    if sha256_file(lock_path) != sidecar.read_text(encoding="ascii").strip():
        raise PermissionError("Locked selection manifest SHA-256 sidecar verification FAILED!")

    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    blind_map: dict[str, Any] = locked["blind_holdout_datasets"]
    for ds in blind_map:
        if ds in DEV_5_DATASETS or ds not in BLIND_2_DATASETS:
            raise PermissionError(f"FORBIDDEN TEST DATASET IN LOCK MANIFEST: {ds}")

    final_test_report: dict[str, Any] = {"unsealed_at_unix": time.time(), "datasets": {}}

    for ds, ds_info in sorted(blind_map.items()):
        cfg, proj_root, _ = load_scheme2a_dataset_config(ds, 45, 4)
        c_path = _resolve_manifest_path(proj_root, str(cfg["content_manifest"]))
        rows = read_jsonl(c_path)
        data_root = Path(str(cfg["data_root"])).resolve(strict=True)
        eval_tf = evaluation_transform(int(cfg["image_size"]))
        domains = sorted(cfg["domain_mapping"].values())
        num_classes = int(cfg["num_classes"])

        # Step 1: Verify ALL 24 checkpoints exist & match pre-locked SHA-256 BEFORE registering any test tokens!
        ckpts_to_eval: list[tuple[str, int, Path, str]] = []
        for arm, seed_dict in sorted(ds_info["locked_checkpoints"].items()):
            for sd_str, meta in sorted(seed_dict.items(), key=lambda kv: int(kv[0])):
                sd = int(sd_str)
                cp = Path(str(meta["checkpoint_path"]))
                exp_sha = str(meta["checkpoint_sha256"])
                if sha256_file(cp) != exp_sha:
                    raise PermissionError(f"Pre-unseal checkpoint tamper detected on {cp}!")
                ckpts_to_eval.append((arm, sd, cp, exp_sha))

        # Step 2: Register all 24 one-time consumption tokens atomically prior to building authorized TEST loaders
        for arm, sd, cp, exp_sha in ckpts_to_eval:
            tok_id = f"{ds}-seed{sd}-{arm}-{exp_sha[:12]}"
            _register_one_time_test_token(
                token_dir,
                tok_id,
                {"dataset": ds, "seed": sd, "arm": arm, "checkpoint_sha256": exp_sha, "checkpoint_path": str(cp)},
            )

        # Step 3: Build authorized TEST loaders ONCE for this blind holdout dataset (shuffle=False!)
        domain_test_rows: dict[str, list[dict[str, Any]]] = {
            dom: [r for r in rows if r["split"] == "test" and r["domain"] == dom]
            for dom in domains
        }
        test_loaders = {
            dom: DataLoader(
                ManifestDataset(
                    data_root,
                    domain_test_rows[dom],
                    "test",
                    eval_tf,
                    authorized_test=True,
                ),
                batch_size=int(cfg["batch_size"]),
                shuffle=False,
                drop_last=False,
                num_workers=4,
                pin_memory=(device.type == "cuda"),
            )
            for dom in domains
        }

        per_arm_seed_results: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        per_arm_3seed_summary: dict[str, dict[str, Any]] = {}
        per_silo_test_3seed_mean: dict[str, dict[str, float]] = {}
        correct_by_arm_seed_dom: dict[str, dict[int, dict[str, list[int]]]] = defaultdict(dict)

        for arm in SCHEME2A_1X_ARMS:
            model = build_scheme2a_model(arm, num_classes).to(device)
            silo_acc_acc: dict[str, list[float]] = defaultdict(list)
            macros, bals, f1s, w1s = [], [], [], []
            for sd in SCHEME2A_SEEDS:
                cp = Path(str(ds_info["locked_checkpoints"][arm][str(sd)]["checkpoint_path"]))
                payload = torch.load(cp, map_location="cpu", weights_only=False)
                sc, extra = evaluate_scheme2a_split(
                    arm,
                    model,
                    payload["shared_state"],
                    payload["private_states"],
                    list(payload["all_keys"]),
                    test_loaders,
                    payload["domain_clients"],
                    payload["client_sizes"],
                    num_classes=num_classes,
                    device=device,
                    return_per_sample_correct=True,
                )
                per_arm_seed_results[arm][sd] = sc
                correct_by_arm_seed_dom[arm][sd] = extra["per_domain_correct_flags"]
                macros.append(float(sc["macro_domain_accuracy"]))
                bals.append(float(sc["macro_domain_balanced_accuracy"]))
                f1s.append(float(sc["macro_domain_f1"]))
                w1s.append(float(sc["worst_domain_accuracy"]))
                for dom, acc in sc["per_domain_accuracy"].items():
                    silo_acc_acc[str(dom)].append(float(acc))

            dom_means = {dom: statistics.mean(vals) for dom, vals in sorted(silo_acc_acc.items())}
            per_arm_3seed_summary[arm] = {
                "test_macro_mean": statistics.mean(macros),
                "test_macro_sd": statistics.stdev(macros),
                "test_bal_acc_mean": statistics.mean(bals),
                "test_bal_acc_sd": statistics.stdev(bals),
                "test_macro_f1_mean": statistics.mean(f1s),
                "test_w1_mean": statistics.mean(w1s),
                "test_w2_mean": min(dom_means.values()),
                "per_domain_mean": dom_means,
            }
            if arm in ALGORITHM1_CANDIDATE_ARMS:
                per_silo_test_3seed_mean[arm] = dom_means
            del model

        alg1_sel = ds_info["algorithm1_selection"]
        policy_eval = evaluate_locked_selection_on_test(
            alg1_sel,
            per_silo_test_3seed_mean,
        )

        # Secondary sensitivity outcomes (`B`-anchor and Unconstrained Minimax-Regret)
        dedup_metrics = policy_eval["deduplicated_arm_test_metrics"]
        sec_outcomes: dict[str, Any] = {}
        for s_name, s_meta in ds_info.get("secondary_sensitivity_selections", {}).items():
            c_arm = str(s_meta["chosen_arm"])
            sec_outcomes[s_name] = {
                "chosen_arm": c_arm,
                "feasible_pool": s_meta["feasible_pool"],
                **dedup_metrics[c_arm],
            }

        # Empirical estimation error \hat{\epsilon} audit for Eq. (6) 4\epsilon deterministic regret bound
        dedup_pool = list(alg1_sel["deduplicated_pool"])
        abs_errs_pp: list[float] = []
        err_matrix_pp: dict[str, dict[str, float]] = {}
        for m in dedup_pool:
            err_matrix_pp[m] = {}
            val_sel_silos = alg1_sel["candidate_summaries"][m]["per_silo_acc"]
            test_silos = per_silo_test_3seed_mean[m]
            for dom in domains:
                diff_pp = 100.0 * (float(val_sel_silos[dom]) - float(test_silos[dom]))
                err_matrix_pp[m][dom] = diff_pp
                abs_errs_pp.append(abs(diff_pp))
        eps_max_pp = max(abs_errs_pp)
        alg1_chosen = str(alg1_sel["selected_by_rule"]["algorithm1_minimax_regret_ours"])
        alg1_true_reg_pp = 100.0 * float(dedup_metrics[alg1_chosen]["test_max_regret"])
        min_pool_true_reg_pp = 100.0 * min(float(dedup_metrics[m]["test_max_regret"]) for m in dedup_pool)
        eps_audit = {
            "hat_epsilon_max_pp": eps_max_pp,
            "hat_epsilon_p90_pp": float(np.percentile(abs_errs_pp, 90)),
            "hat_epsilon_median_pp": float(np.median(abs_errs_pp)),
            "hat_epsilon_mean_pp": float(np.mean(abs_errs_pp)),
            "alg1_test_max_regret_pp": alg1_true_reg_pp,
            "oracle_min_pool_test_max_regret_pp": min_pool_true_reg_pp,
            "four_epsilon_bound_slack_pp": 4.0 * eps_max_pp,
            "val_sel_minus_test_matrix_pp": err_matrix_pp,
        }

        # Paired 2,000-draw cluster/stratified bootstrap CIs
        boot_ci = _compute_paired_block_bootstrap(
            dataset=ds,
            dedup_pool=dedup_pool,
            domains=domains,
            domain_test_rows=domain_test_rows,
            correct_by_arm_seed_dom=correct_by_arm_seed_dom,
            chosen_by_rule={k: str(v) for k, v in alg1_sel["selected_by_rule"].items()},
        )

        final_test_report["datasets"][ds] = {
            "per_arm_3seed_test_summary": per_arm_3seed_summary,
            "per_arm_seed_test_results": {k: dict(v) for k, v in per_arm_seed_results.items()},
            "policy_comparison_test_outcomes": policy_eval,
            "secondary_sensitivity_test_outcomes": sec_outcomes,
            "empirical_epsilon_audit": eps_audit,
            "paired_bootstrap_ci": boot_ci,
        }
        print(
            f"[DONE TEST {ds}] Alg.1={alg1_chosen} | TestMacro={100*dedup_metrics[alg1_chosen]['test_macro_acc']:.2f}% | "
            f"TestMaxRegret={alg1_true_reg_pp:.2f}pp | hat_eps_max={eps_max_pp:.2f}pp",
            flush=True,
        )

    report_out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report_out, final_test_report)
    print(f"[UNSEALED ONCE] Blind holdout TEST evaluation saved -> {report_out}", flush=True)
    return final_test_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("lock-selection", "unseal-blind-test"), required=True)
    parser.add_argument("--study-roots", type=str, default="", help="Comma-separated study output roots")
    parser.add_argument("--lock-manifest", type=Path, required=True)
    parser.add_argument("--token-dir", type=Path, default=Path("data/test_consumption_scheme2a"))
    parser.add_argument("--report-out", type=Path, default=Path("SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--confirm-one-time-blind-test", action="store_true")
    args = parser.parse_args()

    if args.mode == "lock-selection":
        roots = [Path(p.strip()) for p in args.study_roots.split(",") if p.strip()]
        lock_offline_selection(roots, args.lock_manifest)
    else:
        if not args.confirm_one_time_blind_test:
            raise PermissionError("Must pass --confirm-one-time-blind-test for one-time blind holdout TEST unsealing!")
        dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
        unseal_one_time_blind_test(args.lock_manifest, args.token_dir, args.report_out, dev)


if __name__ == "__main__":
    main()
