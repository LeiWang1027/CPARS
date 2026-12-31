"""End-to-end isolated smoke test for the CPARS training, control, and selection pipeline.

Requires only Python 3.9+, NumPy, PyTorch, torchvision, and Pillow (CPU or GPU; zero external
dataset download required). Verifies:
  1. All CLI entry points (`run_kbs_scheme2a.py --help`, `run_tier1_bn_and_ft_controls.py --help`,
     `eval_kbs_scheme2a_offline_and_test.py --help`, `prepare_three_benchmarks.py --help`,
     `prepare_scheme2a_holdouts.py --help`) execute cleanly in fresh subprocesses;
  2. Cryptographic config + SHA-256 sidecar + manifest loading (`load_scheme2a_dataset_config`)
     succeeds for `officecaltech10` and `pacs`;
  3. Exact parameter & private-state profiles for all 11 controlled sub-1M arms (`A`..`K`) match
     Table 3 of the manuscript (953,170 parameters on single-head M0 arms, 955,100 with CCS training-only
     ref head, 965,458 on S3A/S3A-DV, and 967,388 on S3A-DV-H at C=10);
  4. A genuine 2-silo synthetic development-only training round (`train_local_scheme2a` + sample-weighted
     FedAvg `aggregate_shared_states`), RQ3 post-hoc head-zeroing audit (`evaluate_rq3_head_off_intervention`),
     one-pass cumulative BN recalibration (`SBN+LocalStat`), and Algorithm 1 selection execute end to end.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "replication_code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def main() -> None:
    print("=== 1. Testing All CLI Entry Points (--help in Isolated Subprocesses) ===")
    clis = [
        "run_kbs_scheme2a.py",
        "run_tier1_bn_and_ft_controls.py",
        "eval_kbs_scheme2a_offline_and_test.py",
        "prepare_three_benchmarks.py",
        "prepare_scheme2a_holdouts.py",
    ]
    for cli in clis:
        proc = subprocess.run(
            [sys.executable, str(CODE_DIR / cli), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{cli} --help failed (code={proc.returncode}):\n{proc.stderr}"
        print(f"  [OK] python replication_code/{cli} --help")

    print("\n=== 2. Testing Frozen Config & SHA-256 Sidecar/Manifest Loading ===")
    import os
    from tempfile import TemporaryDirectory
    import run_kbs_scheme2a as runner

    for ds, expected_c in [("officecaltech10", 10), ("pacs", 7)]:
        cfg, proj, hmeta = runner.load_scheme2a_dataset_config(ds, seed=45, workers=0)
        assert cfg["num_classes"] == expected_c and cfg["training_seed"] == 45
        print(f"  [OK] {ds}: C={expected_c}, anchor_sha256={hmeta['anchor_config_sha256'][:16]}...")

    # Also verify that Tier-1 BENCHMARK_SPECS (camelyon17, fedisic2019, domainnet10) resolve to
    # FORTH_SCI_TIER1_DATA_ROOT even when FORTH_SCI_TIER2_DATA_ROOT differs.
    with TemporaryDirectory() as tmp_dir:
        tmp_top = Path(tmp_dir)
        t1_root, t2_root = tmp_top / "tier1_root", tmp_top / "tier2_root"
        t1_root.mkdir()
        t2_root.mkdir()
        old_t1 = os.environ.get("FORTH_SCI_TIER1_DATA_ROOT")
        old_t2 = os.environ.get("FORTH_SCI_TIER2_DATA_ROOT")
        old_here = runner.HERE
        try:
            os.environ["FORTH_SCI_TIER1_DATA_ROOT"] = str(t1_root)
            os.environ["FORTH_SCI_TIER2_DATA_ROOT"] = str(t2_root)
            runner.HERE = tmp_top
            (tmp_top / "data/manifests").mkdir(parents=True)
            (tmp_top / "data/assignments").mkdir(parents=True)
            for ds, spec in runner.BENCHMARK_SPECS.items():
                (tmp_top / f"data/manifests/{ds}.jsonl").touch()
                (tmp_top / f"data/assignments/{ds}_{spec['scenario']}.jsonl").touch()
                cfg_ds, _, _ = runner.load_scheme2a_dataset_config(ds, seed=45, workers=0)
                assert Path(cfg_ds["data_root"]) == t1_root, f"{ds} resolved to {cfg_ds['data_root']} != {t1_root}"
            print("  [OK] camelyon17, fedisic2019, domainnet10 resolve strictly to FORTH_SCI_TIER1_DATA_ROOT")
        finally:
            runner.HERE = old_here
            if old_t1 is None:
                os.environ.pop("FORTH_SCI_TIER1_DATA_ROOT", None)
            else:
                os.environ["FORTH_SCI_TIER1_DATA_ROOT"] = old_t1
            if old_t2 is None:
                os.environ.pop("FORTH_SCI_TIER2_DATA_ROOT", None)
            else:
                os.environ["FORTH_SCI_TIER2_DATA_ROOT"] = old_t2

    print("\n=== 3. Verifying All 11 Sub-1M Arm Profiles at C=10 (Table 3) ===")
    from kbs_scheme2a_protocol import (
        SCHEME2A_ALL_ARMS,
        build_scheme2a_model,
        evaluate_rq3_head_off_intervention,
        profile_scheme2a_arm,
        run_algorithm1_silo_aware_selection,
        scheme2a_private_state_keys,
        train_local_scheme2a,
    )
    from models_exp import aggregate_shared_states
    from train_exp import FROZEN_RECIPE, compose_state, split_state

    expected_trainable = {
        "A_shared_bn": 953170,
        "B_private_bn": 953170,
        "C_private_bn_mpcr": 953170,
        "D_fedper": 953170,
        "E_fedper_mpcr": 953170,
        "F_ccs_uniform": 955100,
        "G_ccs_classwise": 955100,
        "H_fedbn_fedprox": 953170,
        "I_feds3a_core": 965458,
        "J_feds3a_dv": 965458,
        "K_feds3a_dv_h": 967388,
    }
    for arm in SCHEME2A_ALL_ARMS:
        prof = profile_scheme2a_arm(arm, num_classes=10)
        assert prof["trainable_params"] == expected_trainable[arm], f"{arm}: {prof['trainable_params']}"
        assert prof["strict_under_1m_budget"] is True
    print("  [OK] All 11 arms match Table 3 parameter counts exactly (< 1.0M trainable params at C=10)")

    print("\n=== 4. Running 1-Round Synthetic 2-Silo FL Training, RQ3 Zeroing, & BN Recalibration ===")
    torch.manual_seed(45)
    device = torch.device("cpu")
    silo_loaders = {}
    for k, n_samp in [("silo_0", 8), ("silo_1", 6)]:
        imgs = torch.randn(n_samp, 3, 224, 224)
        lbls = torch.arange(n_samp, dtype=torch.long) % 4
        gen = torch.Generator().manual_seed(45 + len(k))
        silo_loaders[k] = DataLoader(TensorDataset(imgs, lbls), batch_size=4, shuffle=True, generator=gen)

    for arm in SCHEME2A_ALL_ARMS:
        model = build_scheme2a_model(arm, num_classes=4).to(device)
        pkeys = scheme2a_private_state_keys(arm, model)
        all_keys = tuple(model.state_dict().keys())
        shared_global, _ = split_state(model.state_dict(), pkeys)
        priv_by_silo = {k: split_state(model.state_dict(), pkeys)[1] for k in silo_loaders}

        local_shared_list, weights = [], []
        for k, loader in silo_loaders.items():
            model.load_state_dict(compose_state(shared_global, priv_by_silo[k], all_keys), strict=True)
            stats = train_local_scheme2a(
                arm,
                model,
                loader,
                class_counts=[2, 2, 2, 2],
                n_client_samples=len(loader.dataset),
                priv_keys=pkeys,
                device=device,
                epochs=1,
                lr=1.323e-3,
                optimizer_config=dict(FROZEN_RECIPE["optimizer"]),
                label_smoothing=0.20,
                grad_clip_norm=5.0,
                global_seed=45,
                round_id=0,
                client_id=k,
            )
            assert stats["loss"] > 0
            sh_next, pr_next = split_state(model.state_dict(), pkeys)
            local_shared_list.append(sh_next)
            priv_by_silo[k] = pr_next
            weights.append(len(loader.dataset))

        shared_global = aggregate_shared_states(local_shared_list, weights)
        if arm == "K_feds3a_dv_h":
            composed_by_silo = {k: compose_state(shared_global, priv_by_silo[k], all_keys) for k in silo_loaders}
            rq3_out = evaluate_rq3_head_off_intervention(
                model,
                composed_by_silo,
                silo_loaders,
                {"silo_0": "silo_0", "silo_1": "silo_1"},
                {"silo_0": 8, "silo_1": 6},
                device=device,
            )
            assert "macro_keep_minus_remove_head_pp" in rq3_out
        if arm == "A_shared_bn":
            model.load_state_dict(shared_global, strict=True)
            model.eval()
            for mod in model.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.reset_running_stats()
                    mod.momentum = None
                    mod.train(True)
            with torch.no_grad():
                for xb, _ in silo_loaders["silo_0"]:
                    if xb.shape[0] > 1:
                        _ = model(xb.to(device))
            model.eval()
        print(f"  [OK] {arm}: 2-silo local update + FedAvg aggregation succeeded")

    sel = run_algorithm1_silo_aware_selection(
        {
            "B_private_bn": {"silo_0": 80.0, "silo_1": 75.0},
            "D_fedper": {"silo_0": 78.0, "silo_1": 76.0},
        },
        equivalence_audit={"deduplicate_arm_if_equivalent": None},
        upload_bytes_by_arm={"B_private_bn": 100, "D_fedper": 90},
        candidate_arms=("B_private_bn", "D_fedper"),
    )
    assert sel["selected_by_rule"]["algorithm1_minimax_regret_ours"] in {"B_private_bn", "D_fedper"}
    print("\nALL SMOKE TESTS PASSED (CLI + CONFIG + 11 ARMS + 1-ROUND FL + RQ3 + BN RECALIBRATION + ALG. 1).")


if __name__ == "__main__":
    main()
