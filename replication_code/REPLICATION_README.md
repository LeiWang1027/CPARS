# CPARS Replication Package: Execution Stages, Portable Paths, and Provenance

This directory (`replication_code/`), together with `../DCR-CNG/` (frozen `OC10` and `PACS` control configs and split manifests) and `../artifacts_scheme2a_213runs/` (frozen experimental ledgers), forms a self-contained code and data-audit release.

## 1. Standalone Package Completeness

No external private repositories are required:
- `dcrcng/` bundles the standardized four-stage sub-1M control backbone (`fedavg_base_stage3`, `953,170` parameters at `C=10`), deterministic RNG seeding, SHA-256 sidecar/manifest verification, and sample-weighted FedAvg helpers.
- `../DCR-CNG/configs/fair_controls/` and `../DCR-CNG/data/{manifests,assignments}/` provide the frozen `officecaltech10` and `pacs` anchor configurations (`.sha256`-verified) and deterministic split manifests.
- `data/holdout_meta/` includes the official `NICO_DG` train/test lists and `terra_domainbed_index.json` (`24,788` entries grouped into `8,242` `seq_id` bursts), allowing `python replication_code/prepare_scheme2a_holdouts.py` to regenerate the exact Tier-2 split manifests offline.
- Rebuilding raw `Fed-ISIC2019` splits from HuggingFace Parquet tables via `prepare_three_benchmarks.py` optionally uses `pyarrow>=14.0.0`.

Run `python scripts/smoke_test_training_pipeline.py` from the repository root to test all CLI entry points, config loaders, 11-arm parameter profiles, 1-round 2-silo synthetic FL training, RQ3 head zeroing, and `SBN+LocalStat` recalibration in ~15 seconds on CPU.

## 2. Four Distinct Pipeline Stages

1. **Federated Training & Tier-1 Controls (`run_kbs_scheme2a.py`, `run_tier1_bn_and_ft_controls.py`)**:
   - Trains models using `TRAIN` and round-selection `VAL` (`val_rnd` on Tier 2, recording disjoint `val_sel` once at the selected round), with `test_access_allowed=False` hard-enforced throughout training and Tier-1 controls.
2. **Pre-Test Selection Locking (`eval_kbs_scheme2a_offline_and_test.py --mode lock-selection`)**:
   - Reads the recorded Tier-2 `val_sel` summaries, verifies checkpoint SHA-256 hashes on disk, runs Algorithm 1 alongside `MacroBest` and `WorstBest`, and writes `locked_selection_manifest.json` + `.sha256` before any test loader is created.
3. **One-Time Guarded Tier-2 Test & Paired Resampling (`eval_kbs_scheme2a_offline_and_test.py --mode unseal-blind-test`)**:
   - Enforces one-time `.test-consumed.json` tokens on `nicopp` and `terraincognita` (hard-rejecting all five Tier-1 development datasets) and computes 2,000-draw domain-stratified / `seq_id` burst-cluster paired bootstrap intervals (`_compute_paired_block_bootstrap`).
4. **Archived Summary Verification & Plotting (`scripts/verify_cpars_ledgers.py`, `scripts/generate_kbs_scheme2a_figures.py`)**:
   - Operates strictly on the frozen JSON ledgers in `../artifacts_scheme2a_213runs/` (no raw images or `.pt` weights required) and computes all plotted data series in Figures 2–4 from the archived records.

## 3. Provenance of Legacy `split_audits/*.jsonl.audit.json` Fields

The files `split_audits/{camelyon17,fedisic2019,domainnet10}.jsonl.audit.json` retain their original byte-exact audit records from initial split construction (prior to the unpublished seeds `{42, 43, 44}` pilot exploration), when those manifests were tagged `"blind_confirmatory_benchmark": true` and `"test_split_previously_accessed": false`. Because pilot runs subsequently accessed Tier-1 test splits (Section 2.3 and Supplementary Table S1 of the manuscript), CPARS (`seeds {45, 46, 47}`) demoted all five Tier-1 sets (`OC10, PACS, Cam17, ISIC19, DN10`) to development-only (`DEV_5_DATASETS`, `test_access_allowed=False`) and introduced untouched `NICO++` and `Terra Incognita` as the sole held-out external confirmation consortia.
