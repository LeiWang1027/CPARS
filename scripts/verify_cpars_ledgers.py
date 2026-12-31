"""Standalone zero-GPU integrity and statistical verifier for the CPARS replication package.

Requires only Python 3.9+ and NumPy. Verifies:
  1. Exact SHA-256 digests of all four frozen experimental ledgers;
  2. Linkage across all 213 primary runs (165 Tier-1 + 48 Tier-2), 15 Tier-1 BN/FT controls,
     48 locked Tier-2 checkpoints, and the Camelyon17 patient-overlap sensitivity ledger;
  3. Key DerSimonian-Laird (DL) and unmodified Hartung-Knapp (HK) meta-analytic intervals,
     RQ3 remove-and-retrain reversals, and Tier-2 held-out policy evaluations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import numpy as np

EXPECTED_SHA256 = {
    "ledger_latest_runs.json": "aefae5c0eb0e635a30015e8e66b03cf7de543d257b99922d378a0b8b1fa5ee9d",
    "locked_selection_manifest.json": "e552d297d3d8c0f0e158aefbf778b285ef36777a7441b5aa222e146ef8126596",
    "SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json": "f76dbe6b0ba7a4367a40f35d7df77e13b73f43d794074a798c085a49cef8002a",
    "tier1_bn_and_ft_controls_report.json": "cf4ac95a93bcee86703b80c933ded9914787a48f7466ee48e7bc69a0f8dbb3f8",
}


def dl_hk_pool(a: np.ndarray) -> tuple[float, float, float, float, float, float]:
    y = a.mean(axis=1)
    v = a.var(axis=1, ddof=1) / a.shape[1]
    df = len(y) - 1
    w = 1.0 / v
    q = float(w @ ((y - np.average(y, weights=w)) ** 2))
    tau2 = max(0.0, (q - df) / float(w.sum() - (w @ w) / w.sum()))
    wr = 1.0 / (v + tau2)
    mu = float(np.average(y, weights=wr))
    dw = 1.96 / np.sqrt(float(wr.sum()))
    t_crit = {4: 2.776445105, 3: 3.182446305}[df]
    dh = t_crit * np.sqrt(float((wr @ ((y - mu) ** 2)) / df / wr.sum()))
    i2 = 100.0 * max(0.0, 1.0 - df / q) if q > 0 else 0.0
    return mu, mu - dw, mu + dw, mu - dh, mu + dh, i2


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    art = Path(sys.argv[1]) if len(sys.argv) > 1 else (repo_root / "artifacts_scheme2a_213runs")

    print("=== 1. Verifying Frozen Ledger SHA-256 Checksums ===")
    loaded = {}
    for fname, expected in EXPECTED_SHA256.items():
        raw = (art / fname).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == expected, f"SHA-256 mismatch on {fname}: {digest} != {expected}"
        print(f"  [OK] {fname}: {digest}")
        loaded[fname] = json.loads(raw.decode("utf-8-sig"))

    cam_overlap = json.loads((art / "cam17_patient_overlap_and_clean_val_sensitivity.json").read_text(encoding="utf-8"))
    assert cam_overlap["test_access_allowed"] is False
    assert cam_overlap["cross_split_patient_intersections_total"]["train_inter_val"] == 4
    assert cam_overlap["cross_split_patient_intersections_total"]["remaining_patient_disjoint_val_patches"] == 1695
    print("  [OK] cam17_patient_overlap_and_clean_val_sensitivity.json: 4 train∩val patients, 1,695 disjoint val patches")

    ledger = loaded["ledger_latest_runs.json"]
    controls = loaded["tier1_bn_and_ft_controls_report.json"]
    manifest = loaded["locked_selection_manifest.json"]
    blind = loaded["SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json"]

    assert len(ledger) == 213
    assert len(controls["per_run_records"]) == 15
    index = {(r["dataset"], r["seed"], r["arm"][0]): r for r in ledger}
    tier1 = ["officecaltech10", "pacs", "camelyon17", "fedisic2019", "domainnet10"]
    seeds = [45, 46, 47]

    print("\n=== 2. Verifying Meta-Analytic Contrasts (DL & Unmodified HK 95% CIs) ===")
    pbn_sbn = np.array([[100.0 * (index[d, s, "B"]["last20_val"] - index[d, s, "A"]["last20_val"]) for s in seeds] for d in tier1])
    mu, dl_lo, dl_hi, hk_lo, hk_hi, i2 = dl_hk_pool(pbn_sbn)
    print(f"  PBN - SBN (Last-20): {mu:+.2f} pp | DL [{dl_lo:+.2f}, {dl_hi:+.2f}] | HK [{hk_lo:+.2f}, {hk_hi:+.2f}] | I2={i2:.1f}%")
    assert round(mu, 2) == 8.43 and round(hk_lo, 2) == 5.91 and round(hk_hi, 2) == 10.95

    print("\n=== 3. Verifying RQ3 Remove-and-Retrain Reversals (15 Paired Runs) ===")
    rq3 = [index[d, s, "K"]["rq3"] for d in tier1 for s in seeds]
    gaps = np.array([r["macro_keep_minus_remove_head_pp"] for r in rq3])
    net_l20 = np.array([index[d, s, "K"]["last20_val"] - index[d, s, "J"]["last20_val"] for d in tier1 for s in seeds])
    drops, ties, gains = int(np.sum(gaps > 1e-6)), int(np.sum(np.abs(gaps) <= 1e-6)), int(np.sum(gaps < -1e-6))
    no_head_wins, strict_flips = int(np.sum(net_l20 < 0)), int(np.sum((net_l20 < 0) & (gaps > 1e-6)))
    print(f"  Post-hoc head zeroing: {drops} drops, {ties} ties, {gains} gains | Retraining without head wins (L20): {no_head_wins}/15 ({strict_flips}/15 strict reversals)")
    assert (drops, ties, gains, no_head_wins, strict_flips) == (13, 2, 0, 8, 7)

    print("\n=== 4. Verifying Pre-Locked Held-Out Tier-2 Confirmation ===")
    for ds, expected_arm, anchor_arm, expected_delta in [
        ("nicopp", "B_private_bn", "D_fedper", 1.08),
        ("terraincognita", "E_fedper_mpcr", "D_fedper", 0.08),
    ]:
        sel = manifest["blind_holdout_datasets"][ds]["algorithm1_selection"]["selected_by_rule"]["algorithm1_minimax_regret_ours"]
        summ = blind["datasets"][ds]["per_arm_3seed_test_summary"]
        got_delta = round(100.0 * (float(summ[sel]["test_macro_mean"]) - float(summ[anchor_arm]["test_macro_mean"])), 2)
        assert sel == expected_arm and got_delta == expected_delta
        print(f"  [OK] {ds}: locked={sel}, Alg.1 - Fixed-FedPer Macro = {got_delta:+.2f} pp")

    print("\nALL CPARS REPLICATION ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
