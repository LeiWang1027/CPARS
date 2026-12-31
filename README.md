# CPARS: Controlled Personalization Auditing and Pre-Specified Regret-Aware Model Selection for Lightweight Cross-Silo Federated Learning

Official replication package, cryptographic pre-test lock manifests, 213-run primary JSON ledgers, 15-run Tier-1 diagnostic control ledgers, and training/evaluation scripts for:

> **Controlled Personalization Auditing and Pre-Specified Regret-Aware Model Selection for Lightweight Cross-Silo Federated Learning**

---

## 1. Repository Structure

```text
CPARS/
├── README.md
├── LICENSE
├── requirements.txt
├── artifacts_scheme2a_213runs/
│   ├── ledger_latest_runs.json                              # 213 primary runs (165 Tier-1 + 48 Tier-2; seeds 45, 46, 47)
│   ├── ledger_latest_summary.md                             # Tabular summary of all 213 primary runs
│   ├── locked_selection_manifest.json                       # Pre-test val_rnd round locks & Algorithm 1 val_sel choices
│   ├── locked_selection_manifest.json.sha256                # SHA-256 lock digest recorded prior to single TEST evaluation
│   ├── SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json              # Participating-site held-out TEST report (NICO++ & Terra Incognita)
│   ├── tier1_bn_and_ft_controls_report.json                 # 15 Tier-1 dev-only controls (SBN+LocalStat, PBN+FT-Head, PBN+FT-Full)
│   └── cam17_patient_overlap_and_clean_val_sensitivity.json # Cam17 50-slide/43-patient overlap table & 1,695-patch clean VAL check
├── replication_code/
│   ├── REPLICATION_README.md                                # Detailed module and environment-variable guide
│   ├── kbs_scheme2a_protocol.py                             # Two-tier split governance, Algorithm 1, SHA-256 manifest lock
│   ├── run_kbs_scheme2a.py                                  # End-to-end Tier-1 / Tier-2 federated runner
│   ├── run_tier1_bn_and_ft_controls.py                      # One-pass cumulative BN recalibration & matched post-PBN fine-tuning
│   ├── models_exp.py                                        # Fixed 4-stage sub-1M control backbone (953,170 params at C=10)
│   ├── train_exp.py                                         # Stateless per-round sample-weighted FedAvg training loop
│   ├── fedarc.py                                            # Mean-Preserving Contrast Perturbation (MPCR) probe
│   ├── fedccs.py                                            # Centered Classifier Shrinkage (CCS-U / CCS-C) & Lemma 1 check
│   ├── feds3a.py                                            # Stage-4 Shared-Specific Spatial Adaptation (S3A) probe
│   ├── feds3a_dv.py                                         # Dual-view remove-and-retrain probes (S3A-DV / S3A-DV-H, RQ3)
│   ├── run_feds3a_bakeoff.py                                # Controlled 11-arm factorial runner
│   ├── prepare_three_benchmarks.py                          # Deterministic Tier-1 manifest generator (Cam17, ISIC19, DN10)
│   ├── prepare_scheme2a_holdouts.py                         # Deterministic Tier-2 70/5/5/20 manifest generator (NICO++, Terra)
│   └── split_audits/                                        # Cryptographic split-fingerprint summaries (*.jsonl.audit.json)
└── scripts/
    ├── verify_cpars_ledgers.py                              # Zero-GPU checksum & statistical ledger verification (Python 3 + NumPy)
    └── generate_kbs_scheme2a_figures.py                     # Deterministic vector figure generator (Figs. 2-4)
```

---

## 2. Quick Verification (Zero GPU / Zero Dataset Download Required)

Using only **Python 3.9+** and **NumPy**, you can verify the SHA-256 integrity of all frozen ledgers, cross-check all 213 primary runs + 15 diagnostic control records + 48 locked Tier-2 checkpoints, and reproduce the meta-analytic DerSimonian-Laird (`DL`) and Hartung-Knapp (`HK`) intervals:

```bash
python scripts/verify_cpars_ledgers.py
```

Expected SHA-256 digests:

| Artifact File | SHA-256 Digest |
| :--- | :--- |
| `ledger_latest_runs.json` | `aefae5c0eb0e635a30015e8e66b03cf7de543d257b99922d378a0b8b1fa5ee9d` |
| `locked_selection_manifest.json` | `e552d297d3d8c0f0e158aefbf778b285ef36777a7441b5aa222e146ef8126596` |
| `SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json` | `f76dbe6b0ba7a4367a40f35d7df77e13b73f43d794074a798c085a49cef8002a` |
| `tier1_bn_and_ft_controls_report.json` | `cf4ac95a93bcee86703b80c933ded9914787a48f7466ee48e7bc69a0f8dbb3f8` |

---

## 3. Reproducing Vector Figures

```bash
python scripts/generate_kbs_scheme2a_figures.py \
  --ledger-json artifacts_scheme2a_213runs/ledger_latest_runs.json \
  --manifest-json artifacts_scheme2a_213runs/locked_selection_manifest.json \
  --blind-test-report artifacts_scheme2a_213runs/SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json \
  --out-dir ./figures_out
```

---

## 4. Portable Dataset Root Configuration for Full Training Reproduction

All training and evaluation scripts resolve dataset paths via environment variables (no hardcoded local paths):

```bash
pip install -r requirements.txt

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export FORTH_SCI_TIER1_DATA_ROOT=/path/to/tier1_datasets
export FORTH_SCI_TIER2_DATA_ROOT=/path/to/tier2_datasets
export FORTH_SCI_NICOPP_DATA_ROOT=/path/to/NICOpp
```

- **Tier-1 development benchmarks (`TEST` loading disabled in code via `test_access_allowed=False`)**: `Office-Caltech10`, `PACS`, `Camelyon17-WILDS` (`6/2/2` whole-slide-disjoint split), `Fed-ISIC2019` (FLamby 6-center split), and `DomainNet-10` (FedBN 10-class VisDA subset).
- **Tier-2 held-out external confirmation benchmarks (`70/5/5/20` per participating site: `train` / `val_rnd` / `val_sel` / `test`)**: `NICO++` (`6` domains, `60` classes, `17,775` official test images) and `Terra Incognita` (`4` camera locations, `10` classes, `seq_id` burst-grouped `4,960` test entries).

See [`replication_code/REPLICATION_README.md`](replication_code/REPLICATION_README.md) for detailed runner options.

---

## 5. License

Released under the [MIT License](LICENSE).
