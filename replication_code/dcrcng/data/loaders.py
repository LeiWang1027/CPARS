from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch
from torch.utils.data import DataLoader

from dcrcng.reproducibility import derived_seed, worker_seed

from .dataset import ManifestDataset, read_jsonl
from .transforms import evaluation_transform, training_transform


DatasetFactory = Callable[[Path, list[dict[str, object]], str, Any], Any]


def _project_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def build_train_val_loaders(
    config: dict[str, Any], project_root: Path, *, dataset_factory: DatasetFactory = ManifestDataset,
    num_workers_override: int | None = None,
) -> tuple[dict[str, DataLoader], dict[str, DataLoader], dict[str, int]]:
    rows = read_jsonl(_project_path(project_root, config["content_manifest"]))
    assignments = read_jsonl(_project_path(project_root, config["assignment_manifest"]))
    by_sample = {str(row["sample_id"]): row for row in rows if row["split"] == "train"}
    by_client: dict[str, list[dict[str, object]]] = defaultdict(list)
    for assignment in assignments:
        sample_id = str(assignment["sample_id"])
        if sample_id not in by_sample:
            raise ValueError("assignment references a non-train sample")
        by_client[str(assignment["client_id"])].append(by_sample[sample_id])
    workers = config["num_workers"] if num_workers_override is None else num_workers_override
    common = {
        "num_workers": workers, "pin_memory": True, "persistent_workers": False,
        "worker_init_fn": worker_seed,
    }
    if workers > 0:
        common["prefetch_factor"] = 2
    train_transform = training_transform(config["image_size"], **config["augmentation"])
    train: dict[str, DataLoader] = {}
    for client, client_rows in sorted(by_client.items()):
        dataset = dataset_factory(Path(config["data_root"]), client_rows, "train", train_transform)
        train[client] = DataLoader(
            dataset, batch_size=config["batch_size"], shuffle=True, drop_last=False,
            generator=torch.Generator().manual_seed(derived_seed(config["training_seed"], "loader", client)),
            **common,
        )
    val: dict[str, DataLoader] = {}
    val_transform = evaluation_transform(config["image_size"])
    for domain in sorted(config["domain_mapping"].values()):
        domain_rows = [row for row in rows if row["split"] == "val" and row["domain"] == domain]
        dataset = dataset_factory(Path(config["data_root"]), domain_rows, "val", val_transform)
        val[domain] = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, drop_last=False, **common)
    return train, val, {client: len(client_rows) for client, client_rows in sorted(by_client.items())}


def build_validation_loaders(
    config: dict[str, Any], project_root: Path, *, num_workers_override: int | None = None,
) -> dict[str, DataLoader]:
    rows = read_jsonl(_project_path(project_root, config["content_manifest"]))
    workers = config["num_workers"] if num_workers_override is None else num_workers_override
    common: dict[str, Any] = {
        "batch_size": config["batch_size"], "shuffle": False, "drop_last": False,
        "num_workers": workers, "pin_memory": True, "persistent_workers": False,
        "worker_init_fn": worker_seed,
    }
    if workers > 0:
        common["prefetch_factor"] = 2
    transform = evaluation_transform(config["image_size"])
    return {
        domain: DataLoader(
            ManifestDataset(Path(config["data_root"]), [row for row in rows if row["split"] == "val" and row["domain"] == domain], "val", transform),
            **common,
        )
        for domain in sorted(config["domain_mapping"].values())
    }


def build_authorized_test_loaders(config: dict[str, Any], project_root: Path) -> dict[str, DataLoader]:
    """Construct test loaders only from inside the guarded evaluation callback."""
    rows = read_jsonl(_project_path(project_root, config["content_manifest"]))
    common: dict[str, Any] = {
        "batch_size": config["batch_size"], "shuffle": False, "drop_last": False,
        "num_workers": config["num_workers"], "pin_memory": True, "persistent_workers": False,
        "worker_init_fn": worker_seed,
    }
    if config["num_workers"] > 0:
        common["prefetch_factor"] = 2
    transform = evaluation_transform(config["image_size"])
    return {
        domain: DataLoader(ManifestDataset(
            Path(config["data_root"]),
            [row for row in rows if row["split"] == "test" and row["domain"] == domain],
            "test", transform, authorized_test=True,
        ), **common)
        for domain in sorted(config["domain_mapping"].values())
    }
