from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Callable

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    gz_path = Path(str(path) + ".gz")
    opener = (lambda: path.open(encoding="utf-8")) if path.is_file() else (lambda: gzip.open(gz_path, "rt", encoding="utf-8"))
    with opener() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL line {line_number}") from error
    return rows


def secure_resolve(root: Path, relative_path: str) -> Path:
    if Path(relative_path).is_absolute():
        raise ValueError("manifest paths must be relative")
    resolved_root = root.resolve(strict=True)
    resolved = (resolved_root / relative_path).resolve(strict=False)
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"path escapes data root: {relative_path}")
    return resolved


class ManifestDataset(Dataset[tuple[Tensor, int]]):
    def __init__(self, root: Path, records: list[dict[str, object]], split: str,
                 transform: Callable[[Image.Image], Tensor], *, authorized_test: bool = False) -> None:
        if split not in {"train", "val"} and not (split == "test" and authorized_test):
            raise PermissionError("this project phase only permits train/val datasets")
        self.root = root.resolve(strict=True)
        self.records = [row for row in records if row["split"] == split]
        self.split = split
        self.transform = transform
        for row in self.records:
            secure_resolve(self.root, str(row["relative_path"]))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        row = self.records[index]
        path = secure_resolve(self.root, str(row["relative_path"]))
        with Image.open(path) as image:
            image.load()
            return self.transform(image.convert("RGB")), int(row["label"])
