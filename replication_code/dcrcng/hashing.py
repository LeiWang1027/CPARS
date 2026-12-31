"""Canonical hashing, source identity, and atomic writes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch


EXCLUDED_PARTS = {
    ".git", "runs", "artifacts", ".pytest_cache", "__pycache__", ".mypy_cache",
    ".ruff_cache", "cache", "caches",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp", ".swp"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def hash_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def hash_state_dict(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _source_file(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    if any(part in EXCLUDED_PARTS or part.endswith(".egg-info") for part in relative.parts):
        return False
    if path.suffix in EXCLUDED_SUFFIXES or path.name.endswith("~"):
        return False
    if relative.parts[0] in {"src", "configs", "docs", "scripts", "tests"}:
        return True
    return relative.as_posix() in {"AGENTS.md", "README.md", "pyproject.toml", "environment.yml", "requirements.txt", "requirements-dev.txt", "dcr"}


def source_tree_hash(root: Path) -> str:
    """DCR_SOURCE_TREE_SHA256_V1.

    Sort POSIX relative paths, then update SHA-256 with
    ``relative_path + NUL + file_sha256 + newline`` for each formal file.
    """
    resolved = root.resolve(strict=True)
    files = sorted(
        (path for path in resolved.rglob("*") if path.is_file() and _source_file(path, resolved)),
        key=lambda path: path.relative_to(resolved).as_posix(),
    )
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(resolved).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def atomic_write_bytes(path: Path, payload: bytes, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str).encode("utf-8") + b"\n"
    atomic_write_bytes(path, payload, exclusive=exclusive)
