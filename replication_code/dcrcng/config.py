"""Immutable configuration loader and SHA-256 sidecar/manifest verifier for CPARS control configs."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from .hashing import sha256_file

DATASET_CLASSES = {"officehome": 65, "officecaltech10": 10, "pacs": 7}
PROTOCOLS = {
    "officehome": "CNGNET_DCR_V10_OFFICEHOME_B128",
    "officecaltech10": "CNGNET_DCR_V10_OFFICECALTECH10_B128",
    "pacs": "CNGNET_DCR_V10_PACS_B128",
}


def validate_config(config: dict[str, Any]) -> None:
    dataset = str(config.get("dataset", ""))
    if dataset not in PROTOCOLS:
        raise ValueError(f"Unsupported anchor config dataset: {dataset}")
    if config.get("protocol_version") != PROTOCOLS[dataset]:
        raise ValueError("protocol_version does not match dataset")
    model_cfg = config.get("model", {})
    if model_cfg.get("name") != "fedavg_base_stage3":
        raise ValueError(f"CPARS requires control backbone 'fedavg_base_stage3', got {model_cfg.get('name')}")
    if int(model_cfg.get("num_classes", -1)) != DATASET_CLASSES[dataset]:
        raise ValueError("model.num_classes mismatch")


def _resolve_manifest_bytes_sha256(artifact: Path) -> str:
    if artifact.is_file():
        return sha256_file(artifact)
    gz_artifact = Path(str(artifact) + ".gz")
    if gz_artifact.is_file():
        raw = gzip.decompress(gz_artifact.read_bytes())
        return hashlib.sha256(raw).hexdigest()
    raise FileNotFoundError(f"Missing manifest {artifact} (and {gz_artifact})")


def load_config(
    path: str | Path, *, verify_sidecar: bool = False, verify_data_hashes: bool = False
) -> dict[str, Any]:
    source = Path(path).resolve(strict=True)
    project_root = source.parents[2]
    config = json.loads(source.read_text(encoding="utf-8"))
    validate_config(config)
    if verify_sidecar:
        sidecar = source.with_suffix(source.suffix + ".sha256")
        expected_sidecar = (sha256_file(source) + "\n").encode("ascii")
        if not sidecar.is_file() or sidecar.read_bytes().replace(b"\r\n", b"\n") != expected_sidecar:
            raise PermissionError(f"Frozen config SHA-256 sidecar missing or mismatched: {sidecar}")
    if verify_data_hashes:
        for path_key, hash_key in (
            ("content_manifest", "content_manifest_hash"),
            ("assignment_manifest", "assignment_manifest_hash"),
        ):
            rel_or_abs = Path(str(config[path_key]))
            artifact = rel_or_abs if rel_or_abs.is_absolute() else (project_root / rel_or_abs)
            if _resolve_manifest_bytes_sha256(artifact) != config[hash_key]:
                raise PermissionError(f"{path_key} SHA-256 does not match frozen config: {artifact}")
    return config
