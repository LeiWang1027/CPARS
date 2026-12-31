"""Unified 7-Benchmark x 11-Arm (`A`..`K`) Multi-Seed (`45, 46, 47`) Runner for KBS Scheme 2A (`Zero TEST Access`).

Implements the locked Antigravity x Codex 6.3-Astra Ultra (`KBS_ROUTE_REVIEW.md`, 2026-12-20) Scheme-2A specification:
  - 5 Development Benchmarks (`officecaltech10`, `pacs`, `domainnet10`, `camelyon17`, `fedisic2019`):
      * Runs all 11 arms `A`..`K` x 3 fresh seeds `45, 46, 47` (`165` runs).
      * Uses `TRAIN` and `VAL` ONLY (`test_access_allowed = False`; old `TEST` never touched).
  - 2 Clean Blind Confirmation Benchmarks (`nicopp` [6 domains, 60 classes, 88,866 imgs] &
    `terraincognita` [4 domains, 10 classes, 24,788 entries]):
      * Runs all 8 `1.0x` single-stream arms `A`..`H` x 3 fresh seeds `45, 46, 47` (`48` runs; `213` total).
      * During 100-round training, sees `split="train"` and round-selection `split="val"` ONLY.
      * Upon selecting the single best round checkpoint via `validation_tuple` on `split="val"`, evaluates the
        locked checkpoint ONCE on disjoint `split="val_select"` (`5%` offline selection split) so `Algorithm 1`
        can lock all consortium decisions and checkpoint SHA-256 hashes BEFORE any one-time `TEST` evaluation!
  - Strict Per-Sample Deterministic Loader:
      * Draws `(perm, per_sample_aug_seeds)` deterministically from `loader.sampler.generator` in the main process
        every local epoch, eliminating OS worker-thread RNG scheduling races (`F_ccs_uniform == G_ccs_classwise`
        trajectory-identical on binary `C=2` tasks such as `camelyon17`!).
      * Uses RAM-cached raw JPEG bytes for datasets `<= 4.5 GB` and zero-RAM-cache SSD path streaming for `nicopp` (`17 GB`).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
import platform
import random
import signal
import socket
import statistics
import sys
import tempfile
import time
import traceback
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dcrcng.config import load_config
from dcrcng.data.dataset import ManifestDataset, read_jsonl, secure_resolve
from dcrcng.data.transforms import evaluation_transform, training_transform
from dcrcng.federated.aggregation import mean_pairwise_delta_cosine, state_delta_norm
from dcrcng.federated.trainer import is_better_validation, validation_tuple
from dcrcng.hashing import atomic_write_bytes, atomic_write_json, sha256_file
from dcrcng.optimization import round_learning_rate
from dcrcng.reproducibility import derived_seed, seed_everything

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fedarc import extract_client_class_counts  # type: ignore[no-redef]
    from fedccs import FedCCSModel  # type: ignore[no-redef]
    from feds3a import FedS3AModel, compute_sample_bound_scale  # type: ignore[no-redef]
    from feds3a_dv import FedS3ADVModel  # type: ignore[no-redef]
    from kbs_scheme2a_protocol import (  # type: ignore[no-redef]
        ALGORITHM1_CANDIDATE_ARMS,
        ALL_7_DATASETS,
        BLIND_2_DATASETS,
        DEV_5_DATASETS,
        SCHEME2A_1X_ARMS,
        SCHEME2A_ALL_ARMS,
        SCHEME2A_ARM_NAMES,
        SCHEME2A_SEEDS,
        audit_ccs_algebraic_equivalence,
        build_scheme2a_model,
        compute_rq4_head_divergence_metrics,
        evaluate_rq3_head_off_intervention,
        profile_scheme2a_arm,
        run_algorithm1_silo_aware_selection,
        scheme2a_private_state_keys,
        train_local_scheme2a,
    )
    from models_exp import aggregate_shared_states  # type: ignore[no-redef]
    from run_feds3a_bakeoff import _score_stream  # type: ignore[no-redef]
    from train_exp import (  # type: ignore[no-redef]
        BENCHMARK_SPECS,
        FROZEN_RECIPE,
        compose_state,
        cpu_state,
        save_torch,
        split_state,
    )
else:
    from .fedarc import extract_client_class_counts
    from .fedccs import FedCCSModel
    from .feds3a import FedS3AModel, compute_sample_bound_scale
    from .feds3a_dv import FedS3ADVModel
    from .kbs_scheme2a_protocol import (
        ALGORITHM1_CANDIDATE_ARMS,
        ALL_7_DATASETS,
        BLIND_2_DATASETS,
        DEV_5_DATASETS,
        SCHEME2A_1X_ARMS,
        SCHEME2A_ALL_ARMS,
        SCHEME2A_ARM_NAMES,
        SCHEME2A_SEEDS,
        audit_ccs_algebraic_equivalence,
        build_scheme2a_model,
        compute_rq4_head_divergence_metrics,
        evaluate_rq3_head_off_intervention,
        profile_scheme2a_arm,
        run_algorithm1_silo_aware_selection,
        scheme2a_private_state_keys,
        train_local_scheme2a,
    )
    from .models_exp import aggregate_shared_states
    from .run_feds3a_bakeoff import _score_stream
    from .train_exp import (
        BENCHMARK_SPECS,
        FROZEN_RECIPE,
        compose_state,
        cpu_state,
        save_torch,
        split_state,
    )


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT / "DCR-CNG"

HOLDOUT_BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "nicopp": {
        "num_classes": 60,
        "scenario": "domain6",
        "domains": ("autumn", "dim", "grass", "outdoor", "rock", "water"),
        "expected_content_sha256": "65ecb218dc8cbda8d1dee5663afc57714fc733fb2ecadba5d172e5ad6cf1f4bb",
        "expected_assignment_sha256": "15443828efb9cee7e3b0419a7588265cb85100aa3611ab335568dd3227764494",
        "cache_raw_in_ram": False,  # 17 GB dataset -> stream from SSD with 0 GB persistent RAM cache!
    },
    "terraincognita": {
        "num_classes": 10,
        "scenario": "domain4",
        "domains": ("location_100", "location_38", "location_43", "location_46"),
        "expected_content_sha256": "a9c3cd0fd4e96236b56d0c61dff22b20e8ceb19db0ef9901a0f5bfa28639d9e6",
        "expected_assignment_sha256": "d514ff0f483755b39ca290bcfc5673dab8026e8c53ad89fd49c2c7ff75706af6",
        "cache_raw_in_ram": True,   # ~1.5 GB dataset -> fast RAM cache safe on 30-128 GB machines
    },
}


def _resolve_manifest_path(project_root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else project_root / p


def load_scheme2a_dataset_config(
    dataset: str,
    seed: int,
    workers: int,
) -> tuple[dict[str, Any], Path, dict[str, str]]:
    """Load cryptographically verified config for any of the 7 Scheme-2A datasets and fresh seeds (e.g. 45, 46, 47)."""
    t1_env = os.environ.get("FORTH_SCI_TIER1_DATA_ROOT", "").strip()
    t2_env = os.environ.get("FORTH_SCI_TIER2_DATA_ROOT", "").strip()

    if dataset in {"officecaltech10", "pacs"}:
        # Load & cryptographically verify against frozen seed42 Fair-Controls JSON + SHA-256 sidecar + data hashes,
        # then set paired fresh training_seed (45/46/47) without modifying DCR-CNG source tree!
        anchor_cfg_path = PROJECT / f"configs/fair_controls/{dataset}_fedavg_base_stage3_seed42.json"
        cfg = load_config(anchor_cfg_path, verify_sidecar=True, verify_data_hashes=True)
        cfg["training_seed"] = int(seed)
        cfg["num_classes"] = int(cfg["model"]["num_classes"])
        cfg["num_workers"] = int(workers)
        if t1_env:
            cfg["data_root"] = t1_env
            cfg["dataset_dir"] = str(Path(t1_env) / ("PACS" if dataset == "pacs" else "OfficeCaltech10"))
        hash_meta = {
            "anchor_config_sha256": sha256_file(anchor_cfg_path),
            "content_manifest_sha256": str(cfg["content_manifest_hash"]),
            "assignment_manifest_sha256": str(cfg["assignment_manifest_hash"]),
            "optimizer_name": str(cfg["optimizer"]["name"]),
        }
        return cfg, PROJECT, hash_meta

    all_tier2_specs = {**BENCHMARK_SPECS, **HOLDOUT_BENCHMARK_SPECS}
    if dataset in all_tier2_specs:
        spec = all_tier2_specs[dataset]
        c_manifest = HERE / f"data/manifests/{dataset}.jsonl"
        a_manifest = HERE / f"data/assignments/{dataset}_{spec['scenario']}.jsonl"
        c_sha = sha256_file(c_manifest)
        a_sha = sha256_file(a_manifest)
        if "expected_content_sha256" in spec and c_sha != spec["expected_content_sha256"]:
            raise PermissionError(f"{dataset} content_manifest SHA-256 mismatch: {c_sha} != {spec['expected_content_sha256']}")
        if "expected_assignment_sha256" in spec and a_sha != spec["expected_assignment_sha256"]:
            raise PermissionError(f"{dataset} assignment_manifest SHA-256 mismatch: {a_sha} != {spec['expected_assignment_sha256']}")
        if dataset in BENCHMARK_SPECS:
            data_root = t1_env or str(ROOT / "data/tier1_datasets")
        elif dataset == "nicopp":
            nico_env = os.environ.get("FORTH_SCI_NICOPP_DATA_ROOT", "").strip()
            data_root = nico_env if nico_env else str(ROOT / "data/nicopp")
        else:
            data_root = t2_env if t2_env else str(ROOT / "data/tier2_datasets")
        cfg = {
            "dataset": dataset,
            "scenario": spec["scenario"],
            "data_root": str(data_root),
            "content_manifest": str(c_manifest),
            "assignment_manifest": str(a_manifest),
            "content_manifest_sha256": c_sha,
            "assignment_manifest_sha256": a_sha,
            "domain_mapping": {d: d for d in spec["domains"]},
            "num_classes": int(spec["num_classes"]),
            "num_clients": len(spec["domains"]),
            "num_workers": int(workers),
            "training_seed": int(seed),
            **FROZEN_RECIPE,
        }
        hash_meta = {
            "content_manifest_sha256": c_sha,
            "assignment_manifest_sha256": a_sha,
            "optimizer_name": str(cfg["optimizer"]["name"]),
        }
        return cfg, ROOT, hash_meta

    raise ValueError(f"Unsupported Scheme-2A dataset: {dataset}")


def scheme2a_domain_client_map(config: Mapping[str, Any], project_root: Path) -> dict[str, str]:
    c_path = _resolve_manifest_path(project_root, str(config["content_manifest"]))
    a_path = _resolve_manifest_path(project_root, str(config["assignment_manifest"]))
    rows = {str(r["sample_id"]): r for r in read_jsonl(c_path) if r["split"] == "train"}
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for a in read_jsonl(a_path):
        s = rows.get(str(a["sample_id"]))
        if s is not None:
            counts[str(a["client_id"])][str(s["domain"])] += 1
    out: dict[str, str] = {}
    for client, dmap in counts.items():
        dom, cnt = max(dmap.items(), key=lambda x: x[1])
        if cnt != sum(dmap.values()) or dom in out:
            raise ValueError(f"domain/client mapping not 1-to-1: {counts}")
        out[dom] = client
    if set(out) != set(config["domain_mapping"].values()):
        raise ValueError(f"domain mapping mismatch: {out}")
    return out


# ==============================================================================
# PER-SAMPLE DETERMINISTIC MULTIPROCESSING LOADER (ZERO OS-THREAD RNG RACE!)
# ==============================================================================
class _SamplerGeneratorHolder:
    def __init__(self, generator: torch.Generator) -> None:
        self.generator = generator


class _ClientMetaDataset:
    def __init__(self, records: list[dict[str, object]]) -> None:
        self.records = records
        self.rows = records

    def __len__(self) -> int:
        return len(self.records)


_DET_WORKER_RAW: list[bytes] | None = None
_DET_WORKER_SHM: shared_memory.SharedMemory | None = None
_DET_WORKER_OFFSETS: np.ndarray | None = None
_DET_WORKER_PATHS: list[str] | None = None
_DET_WORKER_LABELS: list[int] = []
_DET_WORKER_TF: Any = None
_DET_WORKER_PIL_OPS: list[Any] | None = None
_DET_WORKER_U8_FAST: bool = False
_DET_WORKER_IMAGE_SIZE: int = 224


def _build_exact_imagenet_lut(device: torch.device) -> Tensor:
    """Precompute exact 3x256 float32 LUT matching torchvision ToTensor() + Normalize() to 0.0 ulp."""
    ramp_u8 = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)  # [1, 256, 3]
    full_tf = training_transform(224)
    val: Any = Image.fromarray(ramp_u8, mode="RGB")
    for op in full_tf.transforms[3:5]:
        val = op(val)
    assert isinstance(val, Tensor)
    return val.squeeze(1).contiguous().to(device)


def _det_worker_init(
    raw_bytes_list: list[bytes] | None,
    abs_paths_list: list[str] | None,
    labels_list: list[int],
    image_size: int,
    aug_cfg: dict[str, Any],
    shm_name: str | None = None,
    shm_offsets: np.ndarray | None = None,
) -> None:
    global _DET_WORKER_RAW, _DET_WORKER_SHM, _DET_WORKER_OFFSETS, _DET_WORKER_PATHS
    global _DET_WORKER_LABELS, _DET_WORKER_TF, _DET_WORKER_PIL_OPS, _DET_WORKER_U8_FAST, _DET_WORKER_IMAGE_SIZE
    torch.set_num_threads(1)
    _DET_WORKER_RAW = raw_bytes_list
    _DET_WORKER_SHM = shared_memory.SharedMemory(name=shm_name) if shm_name is not None else None
    _DET_WORKER_OFFSETS = shm_offsets
    _DET_WORKER_PATHS = abs_paths_list
    _DET_WORKER_LABELS = labels_list
    _DET_WORKER_IMAGE_SIZE = int(image_size)
    _DET_WORKER_TF = training_transform(int(image_size), **aug_cfg)
    if float(aug_cfg.get("random_erasing_p", 0.0)) == 0.0 and len(_DET_WORKER_TF.transforms) == 5:
        _DET_WORKER_PIL_OPS = list(_DET_WORKER_TF.transforms[:3])
        _DET_WORKER_U8_FAST = True
    else:
        _DET_WORKER_PIL_OPS = None
        _DET_WORKER_U8_FAST = False


def _det_decode_chunk(items: list[tuple[int, int]]) -> tuple[bytes | np.ndarray, np.ndarray, int]:
    """Decode & augment `(global_idx, explicit_sample_seed)` pairs with 100% schedule-invariant RNG & 4x smaller uint8 IPC!"""
    ys = np.empty((len(items),), dtype=np.int64)
    tf = _DET_WORKER_TF
    pil_ops = _DET_WORKER_PIL_OPS
    u8_fast = _DET_WORKER_U8_FAST
    img_sz = _DET_WORKER_IMAGE_SIZE
    raws = _DET_WORKER_RAW
    shm = _DET_WORKER_SHM
    offs = _DET_WORKER_OFFSETS
    paths = _DET_WORKER_PATHS
    lbls = _DET_WORKER_LABELS
    u8_blobs: list[bytes] = []
    xs: list[np.ndarray] = []
    for k, (gi, item_seed) in enumerate(items):
        if shm is not None and offs is not None:
            s_off = int(offs[gi])
            e_off = int(offs[gi + 1])
            with Image.open(io.BytesIO(bytes(shm.buf[s_off:e_off]))) as img:
                rgb = img.convert("RGB")
        elif raws is not None:
            with Image.open(io.BytesIO(raws[gi])) as img:
                rgb = img.convert("RGB")
        else:
            assert paths is not None
            with Image.open(paths[gi]) as img:
                img.load()
                rgb = img.convert("RGB")
        # Isolate sample augmentation RNG inside fork_rng so pool=None never perturbs main-process DropPath RNG!
        s_int = int(item_seed)
        py_state = random.getstate()
        np_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                random.seed(s_int)
                np.random.seed(s_int & 0xFFFFFFFF)
                torch.manual_seed(s_int)
                if u8_fast and pil_ops is not None:
                    pil_cur: Any = rgb
                    for op in pil_ops:
                        pil_cur = op(pil_cur)
                    u8_blobs.append(pil_cur.tobytes())
                else:
                    t: Tensor = tf(rgb)
                    xs.append(t.numpy())
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
        ys[k] = lbls[gi]
    if u8_fast:
        return b"".join(u8_blobs), ys, img_sz
    return np.stack(xs, axis=0), ys, 0


class _DeterministicPoolTrainLoader:
    def __init__(
        self,
        records: list[dict[str, object]],
        client_global_indices: list[int],
        *,
        batch_size: int,
        generator: torch.Generator,
        pool: Any,
        subchunk_size: int = 16,
        prefetch_batches: int = 4,
        pin_memory: bool = True,
        target_device: torch.device | None = None,
    ) -> None:
        self.dataset = _ClientMetaDataset(records)
        self._global_indices = client_global_indices
        self.batch_size = int(batch_size)
        self.sampler = _SamplerGeneratorHolder(generator)
        self._pool = pool
        self._sub = max(4, int(subchunk_size))
        self._prefetch = max(1, int(prefetch_batches))
        self._pin = bool(pin_memory and torch.cuda.is_available())
        self._target_device = target_device
        lut_dev = target_device if (target_device is not None and target_device.type == "cuda") else torch.device("cpu")
        self._lut = _build_exact_imagenet_lut(lut_dev)

    def _materialize_batch(
        self,
        parts: list[tuple[bytes | np.ndarray, np.ndarray, int]],
    ) -> tuple[Tensor, Tensor]:
        y_np = parts[0][1] if len(parts) == 1 else np.concatenate([p[1] for p in parts], axis=0)
        img_sz = int(parts[0][2])
        use_cuda_lut = self._target_device is not None and self._target_device.type == "cuda"
        if img_sz > 0:
            raw_blob = parts[0][0] if len(parts) == 1 else b"".join(p[0] for p in parts)  # type: ignore[arg-type]
            assert isinstance(raw_blob, bytes)
            bsz = int(y_np.shape[0])
            u8_cpu = torch.frombuffer(bytearray(raw_blob), dtype=torch.uint8).view(bsz, img_sz, img_sz, 3)
            lut = self._lut
            if use_cuda_lut:
                assert self._target_device is not None
                u8_dev = u8_cpu.pin_memory().to(self._target_device, non_blocking=True)
                idx = u8_dev.to(torch.long)
                xt = torch.stack(
                    (lut[0].take(idx[..., 0]), lut[1].take(idx[..., 1]), lut[2].take(idx[..., 2])),
                    dim=1,
                )
                yt = torch.from_numpy(y_np).pin_memory().to(self._target_device, non_blocking=True)
                return xt, yt
            idx_cpu = u8_cpu.to(torch.long)
            xt_cpu = torch.stack(
                (lut[0].take(idx_cpu[..., 0]), lut[1].take(idx_cpu[..., 1]), lut[2].take(idx_cpu[..., 2])),
                dim=1,
            )
            yt_cpu = torch.from_numpy(y_np)
            if self._pin:
                xt_cpu = xt_cpu.pin_memory()
                yt_cpu = yt_cpu.pin_memory()
            return xt_cpu, yt_cpu

        x_np = parts[0][0] if len(parts) == 1 else np.concatenate([p[0] for p in parts], axis=0)  # type: ignore[arg-type]
        assert isinstance(x_np, np.ndarray)
        xt_f = torch.from_numpy(x_np)
        yt_f = torch.from_numpy(y_np)
        if use_cuda_lut:
            assert self._target_device is not None
            return (
                xt_f.pin_memory().to(self._target_device, non_blocking=True),
                yt_f.pin_memory().to(self._target_device, non_blocking=True),
            )
        if self._pin:
            xt_f = xt_f.pin_memory()
            yt_f = yt_f.pin_memory()
        return xt_f, yt_f

    def __len__(self) -> int:
        n = len(self._global_indices)
        return (n + self.batch_size - 1) // self.batch_size

    def _submit_batch(self, batch_pairs: list[tuple[int, int]]) -> list[Any]:
        if self._pool is None:
            return [_det_decode_chunk(batch_pairs)]
        return [
            self._pool.apply_async(_det_decode_chunk, (batch_pairs[s : s + self._sub],))
            for s in range(0, len(batch_pairs), self._sub)
        ]

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        n = len(self._global_indices)
        if n == 0:
            return
        # Both batch permutation AND per-sample augmentation seeds come strictly from `self.sampler.generator`!
        perm = torch.randperm(n, generator=self.sampler.generator).tolist()
        item_seeds = torch.randint(
            0, 2**31 - 1, (n,), generator=self.sampler.generator, dtype=torch.int64
        ).tolist()
        ordered_pairs = [(self._global_indices[perm[i]], int(item_seeds[i])) for i in range(n)]
        batches = [ordered_pairs[i : i + self.batch_size] for i in range(0, n, self.batch_size)]

        if self._pool is None:
            for b in batches:
                yield self._materialize_batch([_det_decode_chunk(b)])
            return

        pos = 0
        inflight: list[list[Any]] = []
        while pos < min(len(batches), self._prefetch):
            inflight.append(self._submit_batch(batches[pos]))
            pos += 1

        while inflight:
            cur_tasks = inflight.pop(0)
            if pos < len(batches):
                inflight.append(self._submit_batch(batches[pos]))
                pos += 1
            parts = [t.get() for t in cur_tasks]
            yield self._materialize_batch(parts)


def _build_eval_split_loaders(
    rows: list[dict[str, object]],
    *,
    split_name: str,
    domains: list[str],
    data_root: Path,
    image_size: int,
    batch_size: int,
    cache_in_ram: bool,
    io_threads: int = 8,
) -> dict[str, DataLoader]:
    """Build deterministic evaluation loaders for `split="val"` or disjoint offline `split="val_select"` (`NEVER` test!)."""
    if split_name not in {"val", "val_select"}:
        raise PermissionError(f"Training runner strictly forbids loading split={split_name!r}")
    eval_tf = evaluation_transform(int(image_size))
    pin = torch.cuda.is_available()

    if not cache_in_ram:
        out: dict[str, DataLoader] = {}
        for dom in sorted(domains):
            # Remap `val_select` row tag in-memory to `"val"` so ManifestDataset guard accepts it without touching dcrcng!
            dom_rows = [
                (r if split_name == "val" else {**r, "split": "val"})
                for r in rows
                if r["split"] == split_name and r["domain"] == dom
            ]
            ds = ManifestDataset(data_root, dom_rows, "val", eval_tf)
            out[dom] = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=4, pin_memory=pin)
        return out

    def _decode_eval_row(row: dict[str, object]) -> tuple[Tensor, int]:
        p = secure_resolve(data_root, str(row["relative_path"]))
        with Image.open(p) as im:
            im.load()
            rgb = im.convert("RGB")
        return eval_tf(rgb), int(row["label"])  # type: ignore[arg-type]

    out_cached: dict[str, DataLoader] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(io_threads))) as ex:
        for dom in sorted(domains):
            dom_rows = [r for r in rows if r["split"] == split_name and r["domain"] == dom]
            decoded = list(ex.map(_decode_eval_row, dom_rows))
            if decoded:
                xs = torch.stack([d[0] for d in decoded], dim=0)
                ys = torch.tensor([d[1] for d in decoded], dtype=torch.long)
            else:
                xs = torch.empty((0, 3, image_size, image_size), dtype=torch.float32)
                ys = torch.empty((0,), dtype=torch.long)
            out_cached[dom] = DataLoader(
                TensorDataset(xs, ys),
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=0,
                pin_memory=pin,
            )
    return out_cached


class _PoolAndShmHandle:
    """Bundles multiprocessing `Pool` + zero-copy `SharedMemory` so both close & unlink cleanly on eviction/exit."""

    def __init__(self, pool: Any, shm: shared_memory.SharedMemory | None, *, owns_shm_unlink: bool = True) -> None:
        self.pool = pool
        self.shm = shm
        self.owns_shm_unlink = owns_shm_unlink

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()

    def join(self) -> None:
        if self.pool is not None:
            self.pool.join()
        if self.shm is not None:
            try:
                self.shm.close()
            except Exception:
                pass
            if self.owns_shm_unlink:
                try:
                    self.shm.unlink()
                except Exception:
                    pass


def build_deterministic_scheme2a_loaders(
    cfg: dict[str, Any],
    proj_root: Path,
    *,
    num_pool_workers: int,
    cache_raw_in_ram: bool,
    target_device: torch.device | None = None,
) -> tuple[dict[str, Any], dict[str, DataLoader], dict[str, DataLoader] | None, dict[str, int], Any]:
    """Build per-sample deterministic `train_loaders`, `val_loaders`, optional `val_select_loaders`, and worker pool."""
    t0 = time.time()
    c_path = _resolve_manifest_path(proj_root, str(cfg["content_manifest"]))
    a_path = _resolve_manifest_path(proj_root, str(cfg["assignment_manifest"]))
    rows = read_jsonl(c_path)
    assignments = read_jsonl(a_path)
    data_root = Path(str(cfg["data_root"])).resolve(strict=True)
    image_size = int(cfg["image_size"])
    batch_size = int(cfg["batch_size"])
    domains = sorted(cfg["domain_mapping"].values())

    by_sample = {str(r["sample_id"]): r for r in rows if r["split"] == "train"}
    by_client: dict[str, list[dict[str, object]]] = defaultdict(list)
    for a in assignments:
        sid = str(a["sample_id"])
        if sid not in by_sample:
            raise ValueError(f"Assignment references non-train sample: {sid}")
        by_client[str(a["client_id"])].append(by_sample[sid])

    all_train_paths: list[str] = []
    all_train_labels: list[int] = []
    client_global_indices: dict[str, list[int]] = {}
    for cid, c_rows in sorted(by_client.items()):
        gidxs: list[int] = []
        for r in c_rows:
            gidxs.append(len(all_train_paths))
            all_train_paths.append(str(secure_resolve(data_root, str(r["relative_path"]))))
            all_train_labels.append(int(r["label"]))  # type: ignore[arg-type]
        client_global_indices[cid] = gidxs

    raw_bytes_list: list[bytes] | None = None
    shm_block: shared_memory.SharedMemory | None = None
    shm_offsets: np.ndarray | None = None
    ram_mb = 0.0
    n_train = len(all_train_paths)
    if cache_raw_in_ram and n_train > 0:
        # Sort disk reads by physical path order (4 threads on Windows HDD, 16 on Linux SSD) to prevent seek thrashing
        io_workers = 4 if os.name == "nt" else 16
        order = sorted(range(n_train), key=lambda i: all_train_paths[i])
        loaded_chunks: list[bytes] = [b""] * n_train
        with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
            for orig_i, data_b in zip(
                order,
                io_pool.map(lambda i: Path(all_train_paths[i]).read_bytes(), order),
            ):
                loaded_chunks[orig_i] = data_b
        total_raw_bytes = sum(len(b) for b in loaded_chunks)
        ram_mb = total_raw_bytes / (1024.0 * 1024.0)
        if int(num_pool_workers) > 0 and total_raw_bytes > 0:
            shm_offsets = np.zeros((len(loaded_chunks) + 1,), dtype=np.int64)
            shm_block = shared_memory.SharedMemory(create=True, size=total_raw_bytes)
            cursor = 0
            for idx_b, chunk in enumerate(loaded_chunks):
                clen = len(chunk)
                shm_block.buf[cursor : cursor + clen] = chunk
                cursor += clen
                shm_offsets[idx_b + 1] = cursor
            del loaded_chunks
        else:
            raw_bytes_list = loaded_chunks

    raw_pool: Any = None
    if int(num_pool_workers) > 0:
        ctx = mp.get_context("spawn")
        raw_pool = ctx.Pool(
            processes=int(num_pool_workers),
            initializer=_det_worker_init,
            initargs=(
                None if shm_block is not None else raw_bytes_list,
                None if cache_raw_in_ram else all_train_paths,
                all_train_labels,
                image_size,
                dict(cfg["augmentation"]),
                shm_block.name if shm_block is not None else None,
                shm_offsets,
            ),
        )
    else:
        _det_worker_init(
            raw_bytes_list,
            None if cache_raw_in_ram else all_train_paths,
            all_train_labels,
            image_size,
            dict(cfg["augmentation"]),
        )
    pool_handle = _PoolAndShmHandle(raw_pool, shm_block) if (raw_pool is not None or shm_block is not None) else None

    train_loaders: dict[str, Any] = {}
    for cid, c_rows in sorted(by_client.items()):
        gen = torch.Generator().manual_seed(derived_seed(cfg["training_seed"], "loader", cid))
        train_loaders[cid] = _DeterministicPoolTrainLoader(
            c_rows,
            client_global_indices[cid],
            batch_size=batch_size,
            generator=gen,
            pool=raw_pool,
            pin_memory=True,
            target_device=target_device,
        )

    val_loaders = _build_eval_split_loaders(
        rows,
        split_name="val",
        domains=domains,
        data_root=data_root,
        image_size=image_size,
        batch_size=batch_size,
        cache_in_ram=cache_raw_in_ram,
    )
    has_val_select = any(r["split"] == "val_select" for r in rows)
    val_select_loaders = (
        _build_eval_split_loaders(
            rows,
            split_name="val_select",
            domains=domains,
            data_root=data_root,
            image_size=image_size,
            batch_size=batch_size,
            cache_in_ram=cache_raw_in_ram,
        )
        if has_val_select
        else None
    )

    client_sizes = {cid: len(c_rows) for cid, c_rows in sorted(by_client.items())}
    print(
        f"[DET-LOADER] dataset={cfg['dataset']} train={len(all_train_paths)} "
        f"ram_cache={cache_raw_in_ram} ({ram_mb:.1f} MiB) pool_workers={num_pool_workers} "
        f"has_val_select={has_val_select} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return train_loaders, val_loaders, val_select_loaders, client_sizes, pool_handle


# ==============================================================================
# UNIFIED EVALUATION ACROSS ALL 11 ARMS (`VAL` & OFFLINE `VAL_SELECT`, ZERO TEST!)
# ==============================================================================
@torch.no_grad()
def evaluate_scheme2a_split(
    arm: str,
    model: nn.Module,
    shared_state: Mapping[str, Tensor],
    private_states: Mapping[str, Mapping[str, Tensor]],
    all_keys: list[str],
    eval_loaders: Mapping[str, Any],
    domain_clients: Mapping[str, str],
    client_sizes: Mapping[str, int],
    *,
    num_classes: int,
    device: torch.device,
    return_per_sample_correct: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate `VAL-A0` (or offline `val_select`) across domains for any of the 11 arms `A`..`K`."""
    z_pred_dom: dict[str, Tensor] = {}
    z_aux_dom: dict[str, Tensor] = {}
    y_dom: dict[str, Tensor] = {}
    sup_dom: dict[str, Tensor] = {}
    has_aux = arm in {"F_ccs_uniform", "G_ccs_classwise", "I_feds3a_core", "J_feds3a_dv", "K_feds3a_dv_h"}

    for dom in sorted(eval_loaders):
        cid = domain_clients[dom]
        model.load_state_dict(compose_state(shared_state, private_states[cid], all_keys), strict=True)
        model.eval()
        s_k = compute_sample_bound_scale(int(client_sizes[cid]))

        zp_list: list[Tensor] = []
        za_list: list[Tensor] = []
        yl_list: list[Tensor] = []
        for images, labels in eval_loaders[dom]:
            if labels.numel() == 0:
                continue
            imgs = images.to(device, non_blocking=device.type == "cuda")
            if arm in {"E_fedper_mpcr", "F_ccs_uniform", "G_ccs_classwise"}:
                assert isinstance(model, FedCCSModel)
                zp, zg = model.forward_eval_dual(imgs)
                zp_list.append(zp.detach().cpu())
                if arm in {"F_ccs_uniform", "G_ccs_classwise"}:
                    za_list.append(zg.detach().cpu())
            elif arm in {"B_private_bn", "C_private_bn_mpcr", "D_fedper", "I_feds3a_core"}:
                assert isinstance(model, FedS3AModel)
                zg, zp, _ = model.forward_dual(imgs, s_k=s_k)
                zp_list.append(zp.detach().cpu())
                if arm == "I_feds3a_core":
                    za_list.append(zg.detach().cpu())
            elif arm in {"J_feds3a_dv", "K_feds3a_dv_h"}:
                assert isinstance(model, FedS3ADVModel)
                zg, zp, _ = model.forward_dual(imgs, s_k=s_k)
                zp_list.append(zp.detach().cpu())
                za_list.append(zg.detach().cpu())
            else:
                # A_shared_bn or H_fedbn_fedprox
                zp = model(imgs)
                zp_list.append(zp.detach().cpu())
            yl_list.append(labels.detach().cpu().long())

        z_pred_dom[dom] = torch.cat(zp_list, dim=0)
        y_c = torch.cat(yl_list, dim=0)
        y_dom[dom] = y_c
        sup_dom[dom] = torch.bincount(y_c, minlength=num_classes) > 0
        if has_aux and za_list:
            z_aux_dom[dom] = torch.cat(za_list, dim=0)

    pred_sc, pred_recalls = _score_stream(z_pred_dom, y_dom, sup_dom, num_classes)
    extra: dict[str, Any] = {"per_domain_class_recall": pred_recalls}
    if return_per_sample_correct:
        extra["per_domain_correct_flags"] = {
            d: (z_pred_dom[d].argmax(dim=1) == y_dom[d]).to(torch.uint8).tolist()
            for d in sorted(z_pred_dom)
        }
    if has_aux and z_aux_dom:
        aux_sc, _ = _score_stream(z_aux_dom, y_dom, sup_dom, num_classes)
        extra["aux_stream_macro_acc"] = aux_sc["macro_domain_accuracy"]
        extra["aux_stream_worst_acc"] = aux_sc["worst_domain_accuracy"]
        extra["aux_stream_macro_bal_acc"] = aux_sc["macro_domain_balanced_accuracy"]
        extra["aux_stream_per_domain_accuracy"] = aux_sc["per_domain_accuracy"]
    return pred_sc, extra


# ==============================================================================
# WAIT GUARDS (FOR PERSONAL GPU-1 IDLE HANDOFF & TERRA DATASET READY)
# ==============================================================================
def wait_until_pid_exits(pid: int, poll_sec: int = 20) -> None:
    if pid <= 0:
        return
    printed = False
    while True:
        alive = False
        if os.name == "posix":
            alive = Path(f"/proc/{pid}").exists()
        else:
            try:
                os.kill(pid, 0)
                alive = True
            except OSError:
                alive = False
        if not alive:
            if printed:
                print(f"[WAIT-PID] PID {pid} exited! Proceeding with GPU queue...", flush=True)
            return
        if not printed:
            print(f"[WAIT-PID] Waiting peacefully for external GPU job PID={pid} to finish...", flush=True)
            printed = True
        time.sleep(max(5, int(poll_sec)))


def wait_until_dataset_staged(cfg: Mapping[str, Any], proj_root: Path, poll_sec: int = 20) -> None:
    if str(cfg["dataset"]) != "terraincognita":
        return
    c_path = _resolve_manifest_path(proj_root, str(cfg["content_manifest"]))
    data_root = Path(str(cfg["data_root"]))
    rows = read_jsonl(c_path)
    printed = False
    while True:
        missing = 0
        if not data_root.exists():
            missing = len(rows)
        else:
            for r in rows:
                p = data_root / str(r["relative_path"])
                if not p.is_file() or p.stat().st_size == 0:
                    missing += 1
                    break
        if missing == 0:
            if printed:
                print("[WAIT-DATA] TerraIncognita all 24,788 files verified on disk!", flush=True)
            return
        if not printed:
            print(f"[WAIT-DATA] Waiting for TerraIncognita staging in {data_root}...", flush=True)
            printed = True
        time.sleep(max(5, int(poll_sec)))


_SHUTDOWN_SIGNAL_RECEIVED = False


def _handle_graceful_shutdown_signal(signum: int, _frame: Any) -> None:
    global _SHUTDOWN_SIGNAL_RECEIVED
    _SHUTDOWN_SIGNAL_RECEIVED = True
    print(f"[SIGNAL] Received signal {signum}; will flush mid-run checkpoint and exit cleanly...", flush=True)


class GracefulPauseExit(BaseException):
    """Raised after flushing `midrun_resume.pt` when a scheduled power-off / SIGTERM pause is requested."""


# ==============================================================================
# SINGLE RUN EXECUTION (`100 ROUNDS x 5 LOCAL EPOCHS`, STRICT `TEST` SEAL)
# ==============================================================================
def run_single_scheme2a(
    spec: Mapping[str, Any],
    output_root: Path,
    device: torch.device,
    workers: int,
    loader_pool_workers: int,
    shared_loader_cache: dict[str, tuple[Any, Any, Any, dict[str, int], Any]] | None = None,
    max_rounds_for_smoke_test: int | None = None,
) -> dict[str, Any]:
    dataset = str(spec["dataset"])
    seed = int(spec["seed"])
    arm = str(spec["arm"])
    run_id = str(spec["run_id"])
    run_dir = output_root / "runs" / run_id
    result_path = run_dir / "result.json"

    if result_path.exists():
        try:
            prev = json.loads(result_path.read_text(encoding="utf-8"))
            if prev.get("status") == "completed" and int(prev.get("completed_rounds", 0)) == 100:
                print(f"[SKIP] {run_id} already completed (best_val={prev['best_val_macro_acc']:.4f})", flush=True)
                return prev
        except Exception:
            pass

    run_dir.mkdir(parents=True, exist_ok=True)
    cfg, proj_root, hash_meta = load_scheme2a_dataset_config(dataset, seed, workers)
    wait_until_dataset_staged(cfg, proj_root)
    domain_clients = scheme2a_domain_client_map(cfg, proj_root)

    cache_raw = True
    if dataset in HOLDOUT_BENCHMARK_SPECS:
        cache_raw = bool(HOLDOUT_BENCHMARK_SPECS[dataset]["cache_raw_in_ram"])
    if os.environ.get("FORTH_SCI_FAST_RAM_LOADER", "1").strip() in {"0", "false", "False"}:
        cache_raw = False

    seed_everything(seed, deterministic=True)
    owns_pool = False
    pool_handle: Any = None
    cache_key = dataset
    if shared_loader_cache is not None and cache_key in shared_loader_cache:
        train_loaders, val_loaders, val_select_loaders, client_sizes, pool_handle = shared_loader_cache[cache_key]
    else:
        train_loaders, val_loaders, val_select_loaders, client_sizes, pool_handle = build_deterministic_scheme2a_loaders(
            cfg,
            proj_root,
            num_pool_workers=loader_pool_workers,
            cache_raw_in_ram=cache_raw,
            target_device=device,
        )
        if shared_loader_cache is not None:
            shared_loader_cache[cache_key] = (train_loaders, val_loaders, val_select_loaders, client_sizes, pool_handle)
        else:
            owns_pool = True

    try:
        num_classes = int(cfg["num_classes"])
        class_counts_by_client = {
            cid: extract_client_class_counts(ldr, num_classes)
            for cid, ldr in sorted(train_loaders.items())
        }
        num_steps_by_client = {
            cid: max(1, len(ldr)) * int(cfg["local_epochs"])
            for cid, ldr in sorted(train_loaders.items())
        }
        equiv_audit = audit_ccs_algebraic_equivalence(class_counts_by_client, num_steps_by_client)
        arm_profile = profile_scheme2a_arm(arm, num_classes)
        if not arm_profile["strict_under_1m_budget"]:
            raise ValueError(f"Arm {arm} exceeds <1.0M budget: {arm_profile['trainable_params']}")

        # Exact identical initial model weights & per-client loader RNG across arms sharing `(dataset, seed)`
        seed_everything(seed, deterministic=True)
        init_model = build_scheme2a_model(arm, num_classes)
        priv_keys = scheme2a_private_state_keys(arm, init_model)
        all_keys = list(init_model.state_dict().keys())
        shared_state, init_priv = split_state(cpu_state(init_model), priv_keys)
        clients = sorted(train_loaders)
        for cid in clients:
            train_loaders[cid].sampler.generator.manual_seed(derived_seed(seed, "loader", cid))
        private_states: dict[str, OrderedDict[str, Tensor]] = {
            cid: OrderedDict((k, v.clone()) for k, v in init_priv.items())
            for cid in clients
        }
        del init_model

        work_model = build_scheme2a_model(arm, num_classes).to(device)
        eval_model = build_scheme2a_model(arm, num_classes).to(device)

        planned_rounds = int(cfg["global_rounds"])
        global_rounds = int(max_rounds_for_smoke_test) if max_rounds_for_smoke_test is not None else planned_rounds
        local_epochs = int(cfg["local_epochs"])
        base_lr = float(cfg["optimizer"]["lr"])
        label_smoothing = float(cfg["regularization"]["label_smoothing"])
        grad_clip_norm = float(cfg["regularization"]["grad_clip_norm"])
        shared_param_names = sorted(n for n, _ in work_model.named_parameters() if n not in priv_keys)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

        best_val_tuple: tuple[float, float, float, int] | None = None
        best_val_summary: dict[str, Any] | None = None
        best_val_extra: dict[str, Any] = {}
        best_round = 0
        best_shared_snapshot: OrderedDict[str, Tensor] | None = None
        best_private_snapshot: dict[str, OrderedDict[str, Tensor]] | None = None
        round100_val_summary: dict[str, Any] | None = None

        rounds_log: list[dict[str, Any]] = []
        start_round_idx = 0
        prior_wall_seconds = 0.0
        resume_ckpt_path = run_dir / "midrun_resume.pt"
        pause_flag_path = output_root / "PAUSE_FOR_SHUTDOWN"

        if resume_ckpt_path.exists():
            try:
                rckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
                if (
                    rckpt.get("run_id") == run_id
                    and int(rckpt.get("next_round_idx", 0)) > 0
                    and int(rckpt.get("next_round_idx", 0)) < global_rounds
                ):
                    start_round_idx = int(rckpt["next_round_idx"])
                    shared_state = rckpt["shared_state"]
                    private_states = rckpt["private_states"]
                    for cid in clients:
                        train_loaders[cid].sampler.generator.set_state(rckpt["loader_rng_states"][cid])
                    best_val_tuple = rckpt["best_val_tuple"]
                    best_val_summary = rckpt["best_val_summary"]
                    best_val_extra = rckpt["best_val_extra"]
                    best_round = int(rckpt["best_round"])
                    best_shared_snapshot = rckpt["best_shared_snapshot"]
                    best_private_snapshot = rckpt["best_private_snapshot"]
                    rounds_log = list(rckpt["rounds_log"])
                    prior_wall_seconds = float(rckpt.get("prior_wall_seconds", 0.0))
                    print(
                        f"[RESUME] {run_id} resuming seamlessly from round {start_round_idx + 1}/{global_rounds} "
                        f"(best={100*best_val_summary['macro_domain_accuracy']:.2f}%@r{best_round})",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[WARN] Ignoring corrupt midrun_resume.pt for {run_id}: {exc}", flush=True)

        t_start = time.time()

        def _save_midrun_checkpoint(
            next_idx: int,
            sh_state: OrderedDict[str, Tensor],
            pr_states: dict[str, OrderedDict[str, Tensor]],
            rng_states: dict[str, Tensor],
        ) -> None:
            if next_idx <= 0:
                return
            save_torch(
                resume_ckpt_path,
                {
                    "run_id": run_id,
                    "dataset": dataset,
                    "seed": seed,
                    "arm": arm,
                    "next_round_idx": int(next_idx),
                    "shared_state": OrderedDict((k, v.clone()) for k, v in sh_state.items()),
                    "private_states": {
                        c: OrderedDict((k, v.clone()) for k, v in psd.items())
                        for c, psd in pr_states.items()
                    },
                    "loader_rng_states": {c: st.clone() for c, st in rng_states.items()},
                    "best_val_tuple": best_val_tuple,
                    "best_val_summary": best_val_summary,
                    "best_val_extra": best_val_extra,
                    "best_round": best_round,
                    "best_shared_snapshot": best_shared_snapshot,
                    "best_private_snapshot": best_private_snapshot,
                    "rounds_log": list(rounds_log),
                    "prior_wall_seconds": prior_wall_seconds + (time.time() - t_start),
                },
            )

        print(
            f"[START] {run_id} | ds={dataset} (C={num_classes}, K={len(clients)}) seed={seed} arm={arm} "
            f"| params={arm_profile['trainable_params']:,} upload={arm_profile['shared_upload_bytes_per_round']:,}B "
            f"| opt={cfg['optimizer']['name']} gpu={gpu_name} start_r={start_round_idx + 1}",
            flush=True,
        )

        for round_idx in range(start_round_idx, global_rounds):
            if _SHUTDOWN_SIGNAL_RECEIVED or pause_flag_path.exists():
                cur_rng = {c: train_loaders[c].sampler.generator.get_state() for c in clients}
                _save_midrun_checkpoint(round_idx, shared_state, private_states, cur_rng)
                print(f"[CHECKPOINT-SAVED] {run_id} saved at round {round_idx}/{global_rounds} before shutdown.", flush=True)
                raise GracefulPauseExit(f"Paused cleanly at round {round_idx}")

            t_rnd = time.time()
            round_start_priv = {
                c: OrderedDict((k, v.clone()) for k, v in psd.items())
                for c, psd in private_states.items()
            }
            round_start_rng = {
                c: train_loaders[c].sampler.generator.get_state().clone()
                for c in clients
            }
            lr = round_learning_rate(base_lr, round_idx, planned_rounds, cfg["scheduler"])
            prev_shared = shared_state
            client_shared_out: list[OrderedDict[str, Tensor]] = []
            sample_counts: list[int] = []
            train_losses: list[float] = []

            for cid in clients:
                if _SHUTDOWN_SIGNAL_RECEIVED or pause_flag_path.exists():
                    _save_midrun_checkpoint(round_idx, prev_shared, round_start_priv, round_start_rng)
                    print(
                        f"[CHECKPOINT-SAVED] {run_id} rolled back & saved exact round {round_idx}/{global_rounds} before shutdown.",
                        flush=True,
                    )
                    raise GracefulPauseExit(f"Paused mid-round cleanly at round {round_idx}")
                work_model.load_state_dict(compose_state(prev_shared, private_states[cid], all_keys), strict=True)
                seed_everything(derived_seed(seed, "client_round", round_idx, cid), deterministic=True)
                stats = train_local_scheme2a(
                    arm,
                    work_model,
                    train_loaders[cid],
                    class_counts=class_counts_by_client[cid],
                    n_client_samples=int(client_sizes[cid]),
                    priv_keys=priv_keys,
                    device=device,
                    epochs=local_epochs,
                    lr=lr,
                    optimizer_config=dict(cfg["optimizer"]),
                    label_smoothing=label_smoothing,
                    grad_clip_norm=grad_clip_norm,
                    global_seed=seed,
                    round_id=round_idx,
                    client_id=cid,
                )
                new_shared, new_priv = split_state(cpu_state(work_model), priv_keys)
                private_states[cid] = new_priv
                client_shared_out.append(new_shared)
                sample_counts.append(int(client_sizes[cid]))
                train_losses.append(float(stats.get("loss", stats.get("priv_loss", 0.0))))

            shared_state = aggregate_shared_states(client_shared_out, sample_counts)
            before_params = {n: prev_shared[n] for n in shared_param_names if n in prev_shared}
            after_params = {n: shared_state[n] for n in shared_param_names if n in shared_state}
            drift = state_delta_norm(before_params, after_params) if before_params else 0.0
            upd_cos = mean_pairwise_delta_cosine(
                after_params,
                [{n: s[n] for n in shared_param_names if n in s} for s in client_shared_out],
            ) if after_params else 0.0

            val_sc, val_extra = evaluate_scheme2a_split(
                arm,
                eval_model,
                shared_state,
                private_states,
                all_keys,
                val_loaders,
                domain_clients,
                client_sizes,
                num_classes=num_classes,
                device=device,
            )

            round_num = round_idx + 1
            val_cand = {
                "round": round_num,
                "macro_domain_accuracy": val_sc["macro_domain_accuracy"],
                "worst_domain_accuracy": val_sc["worst_domain_accuracy"],
                "loss": val_sc["loss"],
            }
            if is_better_validation(val_cand, best_val_tuple):
                best_val_tuple = validation_tuple(val_cand)
                best_val_summary = {**val_sc, "round": round_num}
                best_val_extra = val_extra
                best_round = round_num
                best_shared_snapshot = OrderedDict((k, v.clone()) for k, v in shared_state.items())
                best_private_snapshot = {
                    cid: OrderedDict((k, v.clone()) for k, v in p_sd.items())
                    for cid, p_sd in private_states.items()
                }
            if round_num == global_rounds:
                round100_val_summary = {**val_sc, "round": round_num}

            rnd_sec = time.time() - t_rnd
            row: dict[str, Any] = {
                "round": round_num,
                "lr": lr,
                "train_loss": sum(train_losses) / max(len(train_losses), 1),
                "shared_drift_norm": drift,
                "pairwise_update_cosine": upd_cos,
                "val_macro_acc": val_sc["macro_domain_accuracy"],
                "val_worst_acc": val_sc["worst_domain_accuracy"],
                "val_bal_acc": val_sc["macro_domain_balanced_accuracy"],
                "val_macro_f1": val_sc["macro_domain_f1"],
                "val_loss": val_sc["loss"],
                "round_seconds": rnd_sec,
            }
            if "aux_stream_macro_acc" in val_extra:
                row["val_aux_macro_acc"] = val_extra["aux_stream_macro_acc"]
            rounds_log.append(row)

            if round_num < global_rounds and (
                round_num % 2 == 0 or _SHUTDOWN_SIGNAL_RECEIVED or pause_flag_path.exists()
            ):
                cur_rng = {c: train_loaders[c].sampler.generator.get_state() for c in clients}
                _save_midrun_checkpoint(round_num, shared_state, private_states, cur_rng)
                if _SHUTDOWN_SIGNAL_RECEIVED or pause_flag_path.exists():
                    print(
                        f"[CHECKPOINT-SAVED] {run_id} saved completed round {round_num}/{global_rounds} before shutdown.",
                        flush=True,
                    )
                    raise GracefulPauseExit(f"Paused cleanly after round {round_num}")

            if round_num == 1 or round_num % 10 == 0 or round_num == global_rounds:
                assert best_val_summary is not None
                print(
                    f"[{run_id}] r={round_num:03d}/{global_rounds} "
                    f"val={100*val_sc['macro_domain_accuracy']:.2f}% "
                    f"(bal={100*val_sc['macro_domain_balanced_accuracy']:.2f}%, "
                    f"worst={100*val_sc['worst_domain_accuracy']:.2f}%) "
                    f"best={100*best_val_summary['macro_domain_accuracy']:.2f}%@r{best_round} "
                    f"({rnd_sec:.1f}s)",
                    flush=True,
                )

        assert best_val_summary is not None and round100_val_summary is not None
        assert best_shared_snapshot is not None and best_private_snapshot is not None

        # Save selected checkpoint & compute exact SHA-256 hash BEFORE any offline selection or sealed TEST
        ckpt_path = run_dir / "selected_val_checkpoint.pt"
        save_torch(
            ckpt_path,
            {
                "run_id": run_id,
                "dataset": dataset,
                "seed": seed,
                "arm": arm,
                "selected_round": best_round,
                "all_keys": all_keys,
                "shared_state": best_shared_snapshot,
                "private_states": best_private_snapshot,
                "domain_clients": domain_clients,
                "client_sizes": client_sizes,
            },
        )
        ckpt_sha256 = sha256_file(ckpt_path)

        # Compose selected per-client states for RQ3 / RQ4 / offline val_select diagnostics
        best_composed = {
            cid: compose_state(best_shared_snapshot, best_private_snapshot[cid], all_keys)
            for cid in clients
        }

        rq3_head_off: dict[str, Any] | None = None
        if arm == "K_feds3a_dv_h":
            assert isinstance(eval_model, FedS3ADVModel)
            rq3_head_off = evaluate_rq3_head_off_intervention(
                eval_model,
                best_composed,
                val_loaders,
                domain_clients,
                client_sizes,
                device=device,
            )

        rq4_head_div: dict[str, Any] | None = None
        if arm in {"F_ccs_uniform", "G_ccs_classwise"}:
            assert isinstance(eval_model, FedCCSModel)
            rq4_head_div = compute_rq4_head_divergence_metrics(
                eval_model,
                best_composed,
                val_loaders,
                domain_clients,
                num_classes=num_classes,
                label_smoothing=label_smoothing,
                device=device,
            )

        val_select_summary: dict[str, Any] | None = None
        if val_select_loaders is not None:
            vs_sc, vs_extra = evaluate_scheme2a_split(
                arm,
                eval_model,
                best_shared_snapshot,
                best_private_snapshot,
                all_keys,
                val_select_loaders,
                domain_clients,
                client_sizes,
                num_classes=num_classes,
                device=device,
            )
            val_select_summary = {
                "macro_domain_accuracy": vs_sc["macro_domain_accuracy"],
                "worst_domain_accuracy": vs_sc["worst_domain_accuracy"],
                "macro_domain_balanced_accuracy": vs_sc["macro_domain_balanced_accuracy"],
                "macro_domain_f1": vs_sc["macro_domain_f1"],
                "loss": vs_sc["loss"],
                "per_domain_accuracy": vs_sc["per_domain_accuracy"],
                "per_domain_balanced_accuracy": vs_sc["per_domain_balanced_accuracy"],
                "aux_stream_macro_acc": vs_extra.get("aux_stream_macro_acc"),
            }

        total_sec = prior_wall_seconds + (time.time() - t_start)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        last20_macros = [float(r["val_macro_acc"]) for r in rounds_log[-20:]]

        # Write rounds CSV
        csv_buf = io.StringIO()
        writer = csv.DictWriter(csv_buf, fieldnames=list(rounds_log[0].keys()))
        writer.writeheader()
        writer.writerows(rounds_log)
        atomic_write_bytes(run_dir / "rounds.csv", csv_buf.getvalue().encode("utf-8"))

        result: dict[str, Any] = {
            "run_id": run_id,
            "status": "completed",
            "test_access_allowed": False,
            "dataset": dataset,
            "is_blind_holdout_benchmark": bool(dataset in BLIND_2_DATASETS),
            "seed": seed,
            "arm": arm,
            "arm_paper_name": SCHEME2A_ARM_NAMES[arm],
            "completed_rounds": global_rounds,
            "best_round": best_round,
            "best_val_macro_acc": best_val_summary["macro_domain_accuracy"],
            "best_val_worst_acc": best_val_summary["worst_domain_accuracy"],
            "best_val_bal_acc": best_val_summary["macro_domain_balanced_accuracy"],
            "best_val_macro_f1": best_val_summary["macro_domain_f1"],
            "best_val_loss": best_val_summary["loss"],
            "best_val_per_domain_acc": best_val_summary["per_domain_accuracy"],
            "best_val_per_domain_bal_acc": best_val_summary["per_domain_balanced_accuracy"],
            "best_val_aux_stream_macro_acc": best_val_extra.get("aux_stream_macro_acc"),
            "round100_val_macro_acc": round100_val_summary["macro_domain_accuracy"],
            "round100_val_worst_acc": round100_val_summary["worst_domain_accuracy"],
            "round100_val_bal_acc": round100_val_summary["macro_domain_balanced_accuracy"],
            "last20_val_macro_mean": statistics.mean(last20_macros),
            "last20_val_macro_std": statistics.pstdev(last20_macros),
            "val_select_offline": val_select_summary,
            "selected_checkpoint_path": str(ckpt_path),
            "selected_checkpoint_sha256": ckpt_sha256,
            "arm_profile": arm_profile,
            "proposition1_equivalence_audit": equiv_audit if arm in {"F_ccs_uniform", "G_ccs_classwise"} else {
                "f_and_g_algebraically_equivalent": equiv_audit["f_and_g_algebraically_equivalent"],
                "max_operator_frob_diff": equiv_audit["max_operator_frob_diff"],
                "max_relative_operator_diff": equiv_audit["max_relative_operator_diff"],
            },
            "rq3_head_off_intervention": rq3_head_off,
            "rq4_head_divergence": rq4_head_div,
            "class_counts_by_client": class_counts_by_client,
            "domain_clients": domain_clients,
            "client_sizes": client_sizes,
            "hash_meta": hash_meta,
            "environment": {
                "hostname": socket.gethostname(),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "device": str(device),
                "gpu_name": gpu_name,
                "cache_raw_in_ram": cache_raw,
                "loader_pool_workers": int(loader_pool_workers),
            },
            "peak_vram_mb": round(peak_vram_mb, 2),
            "total_wall_seconds": round(total_sec, 2),
            "mean_round_seconds": round(total_sec / max(global_rounds, 1), 3),
        }
        atomic_write_json(result_path, result)
        resume_ckpt_path.unlink(missing_ok=True)
        print(
            f"[DONE] {run_id} | best_val={100*result['best_val_macro_acc']:.2f}%@r{best_round} "
            f"(r100={100*result['round100_val_macro_acc']:.2f}%, last20={100*result['last20_val_macro_mean']:.2f}%) "
            f"| time={total_sec/60:.1f}m vram={peak_vram_mb:.0f}MB",
            flush=True,
        )
        del work_model, eval_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result
    finally:
        if owns_pool and pool_handle is not None:
            pool_handle.close()
            pool_handle.join()


def build_scheme2a_specs(
    datasets_csv: str,
    seeds_csv: str = "45,46,47",
    arms_csv: str = "auto",
) -> list[dict[str, Any]]:
    datasets = [d.strip() for d in datasets_csv.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in seeds_csv.split(",") if s.strip()]
    custom_arms = None if arms_csv.strip().lower() == "auto" else [a.strip() for a in arms_csv.split(",") if a.strip()]

    specs: list[dict[str, Any]] = []
    idx = 1
    # Group by (dataset, seed) so a worker holding `(dataset, seed)` reuses its loaded RAM/pool cache across arms!
    for ds in datasets:
        if ds not in ALL_7_DATASETS:
            raise ValueError(f"Unknown dataset in Scheme 2A: {ds}")
        arms_for_ds = custom_arms if custom_arms is not None else (
            list(SCHEME2A_ALL_ARMS) if ds in DEV_5_DATASETS else list(SCHEME2A_1X_ARMS)
        )
        for sd in seeds:
            for arm in arms_for_ds:
                if arm not in SCHEME2A_ALL_ARMS:
                    raise ValueError(f"Unknown arm: {arm}")
                specs.append({
                    "index": idx,
                    "run_id": f"{idx:03d}_{ds}_seed{sd}_{arm}",
                    "dataset": ds,
                    "seed": sd,
                    "arm": arm,
                })
                idx += 1
    return specs


def _try_claim_run(run_dir: Path, worker_tag: str) -> bool:
    run_dir.mkdir(parents=True, exist_ok=True)
    res_p = run_dir / "result.json"
    if res_p.exists():
        try:
            if json.loads(res_p.read_text(encoding="utf-8")).get("status") == "completed":
                return False
        except Exception:
            pass
    claim_p = run_dir / "worker_claim.json"
    payload = json.dumps({"worker": worker_tag, "pid": os.getpid(), "ts": time.time()}).encode("utf-8")
    try:
        fd = os.open(str(claim_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        return True
    except FileExistsError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="KBS Scheme-2A Unified 4-GPU Multi-Seed Runner (Zero TEST Access)")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--datasets", type=str, required=True, help="Comma-separated dataset names")
    parser.add_argument("--seeds", type=str, default="45,46,47")
    parser.add_argument("--arms", type=str, default="auto", help="'auto' runs A..K on dev5 and A..H on blind2")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--loader-pool-workers",
        type=int,
        default=int(os.environ.get("FORTH_SCI_LOADER_THREADS", "8")),
    )
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--shared-queue", action="store_true")
    parser.add_argument("--wait-for-pid", type=int, default=0, help="Optional PID to wait for before claiming GPU")
    args = parser.parse_args()

    if args.wait_for_pid > 0:
        wait_until_pid_exits(args.wait_for_pid)

    output_root: Path = args.output_root
    (output_root / "runs").mkdir(parents=True, exist_ok=True)
    specs = build_scheme2a_specs(args.datasets, args.seeds, args.arms)
    plan_path = output_root / "study_plan.json"
    if not plan_path.exists():
        atomic_write_json(
            plan_path,
            {
                "study_id": output_root.name,
                "protocol": "KBS_SCHEME_2A_DIAGNOSTIC_FRAMEWORK",
                "test_access_allowed": False,
                "datasets": args.datasets.split(","),
                "seeds": [int(s) for s in args.seeds.split(",") if s.strip()],
                "total_planned_runs": len(specs),
                "runs": specs,
            },
        )

    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    worker_tag = f"{socket.gethostname()}_w{args.worker_index}_{args.device}"

    # Keep at most ONE `dataset` loader cache alive per worker across ALL seeds (45,46,47) & arms (A..K)!
    active_cache: dict[str, tuple[Any, Any, Any, dict[str, int], Any]] = {}

    def _evict_other_caches(keep_key: str) -> None:
        for k in list(active_cache.keys()):
            if k != keep_key:
                _, _, _, _, old_pool = active_cache.pop(k)
                if old_pool is not None:
                    old_pool.close()
                    old_pool.join()

    signal.signal(signal.SIGTERM, _handle_graceful_shutdown_signal)
    signal.signal(signal.SIGINT, _handle_graceful_shutdown_signal)

    try:
        for sp in specs:
            if _SHUTDOWN_SIGNAL_RECEIVED or (output_root / "PAUSE_FOR_SHUTDOWN").exists():
                print("[PAUSE] PAUSE_FOR_SHUTDOWN active; exiting worker loop cleanly.", flush=True)
                break
            rdir = output_root / "runs" / str(sp["run_id"])
            if args.shared_queue and not _try_claim_run(rdir, worker_tag):
                continue
            key = str(sp["dataset"])
            _evict_other_caches(key)
            try:
                run_single_scheme2a(
                    sp,
                    output_root=output_root,
                    device=device,
                    workers=args.num_workers,
                    loader_pool_workers=args.loader_pool_workers,
                    shared_loader_cache=active_cache,
                )
            except GracefulPauseExit as pexc:
                # Release worker_claim.json so the run automatically resumes from midrun_resume.pt on next boot!
                (rdir / "worker_claim.json").unlink(missing_ok=True)
                print(f"[PAUSED-OK] {sp['run_id']}: {pexc} (claim released for next-boot auto-resume)", flush=True)
                break
            except Exception as exc:
                tb = traceback.format_exc()
                print(f"[ERROR] {sp['run_id']} failed: {exc}\n{tb}", file=sys.stderr, flush=True)
                atomic_write_json(
                    rdir / "error.json",
                    {"run_id": sp["run_id"], "worker": worker_tag, "error": str(exc), "traceback": tb},
                )
                raise
    finally:
        for k in list(active_cache.keys()):
            _, _, _, _, old_pool = active_cache.pop(k)
            if old_pool is not None:
                old_pool.close()
                old_pool.join()


if __name__ == "__main__":
    main()
