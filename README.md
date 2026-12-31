# CPARS: What Should Be Personalized in Lightweight Cross-Silo Federated Learning? A Controlled Study Across Seven Benchmarks

Official self-contained replication package, cryptographic pre-test lock manifests, 213-run primary JSON ledgers, 15-run Tier-1 diagnostic control ledgers, and training/evaluation scripts for:

> **What Should Be Personalized in Lightweight Cross-Silo Federated Learning? A Controlled Study Across Seven Benchmarks**  
> *(Protocol acronym: **CPARS** — Controlled Personalization Auditing and Regret-Aware Selection)*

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
│   ├── cam17_patient_overlap_and_clean_val_sensitivity.json # Cam17 50-slide/43-patient overlap table & 1,695-patch (5-patient) check
│   └── rq3_15pairs_three_windows.csv                        # Seed-by-seed 15-pair RQ3 table (Supplementary Table S4)
├── DCR-CNG/
│   ├── configs/fair_controls/                               # Frozen seed-42 anchor configs + .sha256 sidecars (OC10 & PACS)
│   └── data/{manifests,assignments}/                        # Deterministic split & client-assignment JSONLs (OC10 & PACS)
├── figures_scheme2a/
│   └── Fig1_Diagnostic_Governance_Framework.tex             # Native TikZ vector source for Figure 1
├── replication_code/
│   ├── REPLICATION_README.md                                # Four-stage execution workflow & provenance notes
│   ├── dcrcng/                                              # Self-contained 4-stage sub-1M control backbone & FL utilities
│   ├── kbs_scheme2a_protocol.py                             # Two-tier split governance, 11-arm builder, Algorithm 1
│   ├── run_kbs_scheme2a.py                                  # Stage 1: Tier-1 (11 arms) & Tier-2 (8 arms) federated training
│   ├── run_tier1_bn_and_ft_controls.py                      # Stage 1b: Tier-1 one-pass cumulative BN recalibration & post-PBN FT
│   ├── eval_kbs_scheme2a_offline_and_test.py                # Stage 2 & 3: SHA-256 manifest locker & one-time TEST + 2,000-draw bootstrap
│   ├── models_exp.py, train_exp.py, kbs_suite_models.py, run_kbs_suite.py
│   ├── fedarc.py, fedmca.py, fedccs.py, feds3a.py, feds3a_dv.py, fedted2_v2.py, run_feds3a_bakeoff.py
│   ├── prepare_three_benchmarks.py                          # Deterministic Tier-1 manifest generator (Cam17, ISIC19, DN10)
│   ├── prepare_scheme2a_holdouts.py                         # Deterministic Tier-2 70/5/5/20 manifest generator (NICO++, Terra)
│   ├── data/holdout_meta/                                   # Official NICO_DG lists & Terra Incognita seq_id burst index
│   └── split_audits/                                        # Cryptographic split-fingerprint summaries (*.jsonl.audit.json)
└── scripts/
    ├── verify_cpars_ledgers.py                              # Zero-GPU checksum & statistical ledger verification (Python 3 + NumPy)
    ├── smoke_test_training_pipeline.py                      # Isolated CLI + config + 11-arm + 1-round synthetic FL smoke test
    └── generate_kbs_scheme2a_figures.py                     # Dynamic JSON-driven vector figure generator (Figs. 1-4)
```

---

## 2. Quick Verification (Zero Dataset Download Required)

### A. Frozen Ledger Checksums & Meta-Analytic Verification (Python 3.9+ & NumPy Only)

```bash
python scripts/verify_cpars_ledgers.py
```

| Artifact File | SHA-256 Digest |
| :--- | :--- |
| `ledger_latest_runs.json` | `aefae5c0eb0e635a30015e8e66b03cf7de543d257b99922d378a0b8b1fa5ee9d` |
| `locked_selection_manifest.json` | `e552d297d3d8c0f0e158aefbf778b285ef36777a7441b5aa222e146ef8126596` |
| `SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json` | `f76dbe6b0ba7a4367a40f35d7df77e13b73f43d794074a798c085a49cef8002a` |
| `tier1_bn_and_ft_controls_report.json` | `cf4ac95a93bcee86703b80c933ded9914787a48f7466ee48e7bc69a0f8dbb3f8` |

### B. Isolated Training, Control, and CLI Pipeline Smoke Test (PyTorch CPU/GPU, ~15 s)

Verifies all CLI entry points (`--help`), cryptographic config/sidecar loading, exact Table 3 parameter counts across all 11 arms, a 2-silo synthetic FedAvg round, RQ3 post-hoc head zeroing, one-pass cumulative BN recalibration (`SBN+LocalStat`), and Algorithm 1 selection:

```bash
pip install -r requirements.txt
python scripts/smoke_test_training_pipeline.py
```

---

## 3. Reproducing Vector Figures From Archived Ledgers

All plotted data series in Figures 2–4 (including Figure 4c accuracy, SD, regret, and bootstrap CI badges) are computed from the archived JSON records, and Figure 1 compiles directly from `figures_scheme2a/Fig1_Diagnostic_Governance_Framework.tex` when `pdflatex` is on `PATH`:

```bash
python scripts/generate_kbs_scheme2a_figures.py \
  --ledger-json artifacts_scheme2a_213runs/ledger_latest_runs.json \
  --manifest-json artifacts_scheme2a_213runs/locked_selection_manifest.json \
  --blind-test-report artifacts_scheme2a_213runs/SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json \
  --out-dir ./figures_out
```

---

## 4. Four-Stage Full Training & Evaluation Workflow and Verification Scope

All runners resolve dataset locations through portable environment variables:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export FORTH_SCI_TIER1_DATA_ROOT=/path/to/tier1_datasets
export FORTH_SCI_TIER2_DATA_ROOT=/path/to/tier2_datasets
export FORTH_SCI_NICOPP_DATA_ROOT=/path/to/NICOpp
```

1. **Stage 1 — Federated Training & Tier-1 Diagnostic Controls (`test_access_allowed=False`)**:
   - Single-run development example (e.g., training `PBN` on `Office-Caltech10` seed `45` once `OfficeCaltech10/` is placed under `FORTH_SCI_TIER1_DATA_ROOT`):
     ```bash
     python replication_code/run_kbs_scheme2a.py \
       --output-root ./outputs/scheme2a_dev \
       --datasets officecaltech10 --seeds 45 --arms B_private_bn --device cuda:0
     ```
   - Full suite options (`--help`): `run_kbs_scheme2a.py` trains the 11 Tier-1 development arms (`OC10, PACS, Cam17, ISIC19, DN10`, `TEST` loading disabled) and 8 Tier-2 `1.0x` arms (`NICO++, Terra Incognita`, evaluating `val_rnd` per round and recording disjoint `val_sel` once at the selected round).
   - `python replication_code/run_tier1_bn_and_ft_controls.py --help` runs Tier-1 development-only one-pass cumulative BN recalibration (`SBN+LocalStat`) and matched post-`PBN` fine-tuning (`PBN+FT-Head`, `PBN+FT-Full`).
2. **Stage 2 — Pre-Test SHA-256 Selection Lock**:
   - `python replication_code/eval_kbs_scheme2a_offline_and_test.py --mode lock-selection ...` reads the recorded `val_sel` scores, verifies checkpoint SHA-256 hashes on disk, runs Algorithm 1 alongside `MacroBest` and `WorstBest`, and writes `locked_selection_manifest.json` + `.sha256` before any `TEST` loader is constructed.
3. **Stage 3 — Single Held-Out Tier-2 Test & 2,000-Draw Paired Bootstrap**:
   - `python replication_code/eval_kbs_scheme2a_offline_and_test.py --mode unseal-blind-test --confirm-one-time-blind-test ...` registers an exclusive `.test-consumed.json` token per locked Tier-2 checkpoint, evaluates `NICO++` and `Terra Incognita` held-out test splits once, and executes `_compute_paired_block_bootstrap` (`2,000` domain-stratified or `seq_id` burst-cluster draws, `boot_seed=20261226`).
4. **Scope of Archived Files & Provenance Note**:
   - Raw `.pt` model checkpoints and per-image test prediction vectors are omitted from this Git archive; accordingly, the archived run- and site-level JSON summaries support recalculation of the principal point estimates and comparison with the reported bootstrap intervals, whereas independently re-drawing the original bootstrap resamples requires paired prediction records or checkpoints produced in Stages 1–3.
   - **Legacy Split-Audit Metadata Note**: `replication_code/split_audits/{camelyon17,fedisic2019,domainnet10}.jsonl.audit.json` preserve immutable split-creation metadata from initial dataset preparation (prior to the unpublished seeds `{42, 43, 44}` pilot screen), when those splits still carried `"blind_confirmatory_benchmark": true` and `"test_split_previously_accessed": false`. Following pilot access to Tier-1 test splits (disclosed in Section 2.3 and Supplementary Table S1), CPARS (`seeds {45, 46, 47}`) demoted all five Tier-1 benchmarks to `DEV_5_DATASETS` (`test_access_allowed=False` enforced in `kbs_scheme2a_protocol.py` and `run_kbs_scheme2a.py`) and introduced untouched `NICO++` and `Terra Incognita` as the sole Tier-2 held-out confirmation benchmarks.

---

## 5. License

Released under the [MIT License](LICENSE).
