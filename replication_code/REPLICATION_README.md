# CPARS Replication Package and Portable Path Mapping

This directory and the companion `../artifacts_scheme2a_213runs/` archive provide the complete protocol, deterministic split builders, training/control runners, split-fingerprint audits, and read-only JSON ledgers for *Controlled Personalization Auditing and Pre-Specified Regret-Aware Model Selection for Lightweight Cross-Silo Federated Learning*.

## 1. Directory Contents

### A. Frozen Experimental Ledgers (`../artifacts_scheme2a_213runs/`)
- `ledger_latest_runs.json` (`SHA-256: aefae5c0eb0e635a30015e8e66b03cf7de543d257b99922d378a0b8b1fa5ee9d`): Full 213-run primary experimental ledger (`165` Tier-1 development runs across `11` arms + `48` Tier-2 runs across `8` single-stream `1.0x` arms, seeds `{45, 46, 47}`).
- `locked_selection_manifest.json` (`SHA-256: e552d297d3d8c0f0e158aefbf778b285ef36777a7441b5aa222e146ef8126596`) and `.sha256` sidecar: Timestamped pre-test round locks (`val_rnd`) and Algorithm 1 consortium selections (`val_sel`) recorded prior to held-out `TEST` execution.
- `SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json` (`SHA-256: f76dbe6b0ba7a4367a40f35d7df77e13b73f43d794074a798c085a49cef8002a`): Single held-out `TEST` evaluation report on participating sites of `NICO++` (`17,775` images) and `Terra Incognita` (`4,960` entries / `1,662` bursts) with 2,000-draw conditional bootstrap confidence intervals.
- `tier1_bn_and_ft_controls_report.json` (`SHA-256: cf4ac95a93bcee86703b80c933ded9914787a48f7466ee48e7bc69a0f8dbb3f8`): 15-run Tier-1 development-only (`TRAIN -> VAL`, `test_access_allowed=False`) diagnostic control records (`SBN+LocalStat` one-pass cumulative BN recalibration, `PBN+FT-Head`, and `PBN+FT-Full`).
- `cam17_patient_overlap_and_clean_val_sensitivity.json`: Per-hospital patient intersection table (`50` slides across `43` patients; `train ∩ val = 4` patients) and conditional strictly patient-disjoint `VAL` sensitivity (`1,695` patches across `hospitals 1-4`, `test_access_allowed=False`).

### B. Training, Protocol, and Split-Generation Scripts (`replication_code/`)
- `kbs_scheme2a_protocol.py` and `run_kbs_scheme2a.py`: Two-tier split governance (`test_access_allowed=False` hard guard on Tier 1), Algorithm 1 selection rule, SHA-256 manifest locking, and single held-out `TEST` runner.
- `models_exp.py`, `fedarc.py` (`MPCR`), `fedccs.py` (`CCS-U` / `CCS-C` and Lemma 1 discrepancy audit), `feds3a.py` (`S3A`), `feds3a_dv.py` (`S3A-DV` / `S3A-DV-H` and RQ3 head-zeroing diagnostic), `train_exp.py`, and `run_feds3a_bakeoff.py`: Sub-1M control backbone, controlled probes, and stateless per-round sample-weighted FedAvg loop.
- `run_tier1_bn_and_ft_controls.py`: Tier-1 development-only one-pass cumulative BN recalibration (`SBN+LocalStat`) and matched 1-round (`1` and `5` local epochs) post-`PBN` fine-tuning (`PBN+FT-Head`, `PBN+FT-Full`) runner.
- `prepare_three_benchmarks.py`, `prepare_scheme2a_holdouts.py`, and `split_audits/*.audit.json`: Deterministic manifest generators and cryptographic split-fingerprint summaries for `Cam17`, `ISIC19`, `DN10`, `NICO++`, and `Terra Incognita`.

## 2. Portable Environment Variables and Determinism

All runners resolve dataset roots via portable environment variables so no hardcoded local paths need editing:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export FORTH_SCI_TIER1_DATA_ROOT=/path/to/tier1_datasets
export FORTH_SCI_TIER2_DATA_ROOT=/path/to/tier2_datasets
export FORTH_SCI_NICOPP_DATA_ROOT=/path/to/NICOpp
```

### Quick Ledger & Checksum Verification (Python 3 + NumPy Only, Zero Image/GPU Needed)

```bash
python -c "
import hashlib, pathlib
expected = {
    'ledger_latest_runs.json': 'aefae5c0eb0e635a30015e8e66b03cf7de543d257b99922d378a0b8b1fa5ee9d',
    'locked_selection_manifest.json': 'e552d297d3d8c0f0e158aefbf778b285ef36777a7441b5aa222e146ef8126596',
    'SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json': 'f76dbe6b0ba7a4367a40f35d7df77e13b73f43d794074a798c085a49cef8002a',
    'tier1_bn_and_ft_controls_report.json': 'cf4ac95a93bcee86703b80c933ded9914787a48f7466ee48e7bc69a0f8dbb3f8',
}
root = pathlib.Path('../artifacts_scheme2a_213runs')
for fname, sha in expected.items():
    got = hashlib.sha256((root / fname).read_bytes()).hexdigest()
    assert got == sha, f'{fname}: {got} != {sha}'
    print('OK:', fname, got)
"
```
