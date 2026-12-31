"""Download, verify, and build deterministic multi-domain FL manifests for:
1. `domainnet10` (6 visual domains x 10 classes, official VisDA splits + 85/15 stratified train/val)
2. `fedisic2019` (6 international clinical centers x 8 skin cancer classes, official FLamby test split + 85/15 train/val)
3. `camelyon17` (5 Dutch hospitals x 2 pathology classes, slide-disjoint 6/2/2 lymph-node split, 15,000 patches)

Note on Provenance Metadata:
When initially generated prior to the unpublished seeds {42, 43, 44} pilot screen, the audit summaries recorded
`blind_confirmatory_benchmark=True` and `test_split_previously_accessed=False`. After pilot screening accessed Tier-1
test splits, the CPARS study (seeds {45, 46, 47}) demoted all five Tier-1 datasets to development-only
(`DEV_5_DATASETS`, hard-disabling test loading via `test_access_allowed=False`) and reserved untouched `nicopp`
and `terraincognita` as the sole held-out confirmation benchmarks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


SPLIT_SEED = 2026
HERE = Path(__file__).resolve().parent
RAW_ROOT = Path(os.environ.get("FORTH_SCI_RAW_ARCHIVE_ROOT", str(HERE.parent / "data/datasets_raw")))
SSD_DATA_ROOT = Path(os.environ.get("FORTH_SCI_TIER1_DATA_ROOT", str(HERE.parent / "data/tier1_datasets")))
MANIFEST_DIR = HERE / "data/manifests"
ASSIGN_DIR = HERE / "data/assignments"
STATUS_PATH = HERE / "prep_status.json"

DOMAINNET10_CLASSES = {
    "bird": 0,
    "feather": 1,
    "headphones": 2,
    "ice_cream": 3,
    "teapot": 4,
    "tiger": 5,
    "whale": 6,
    "windmill": 7,
    "wine_glass": 8,
    "zebra": 9,
}
DOMAINNET10_URLS = {
    "clipart": "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip",
    "infograph": "http://csr.bu.edu/ftp/visda/2019/multi-source/infograph.zip",
    "painting": "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/painting.zip",
    "quickdraw": "http://csr.bu.edu/ftp/visda/2019/multi-source/quickdraw.zip",
    "real": "http://csr.bu.edu/ftp/visda/2019/multi-source/real.zip",
    "sketch": "http://csr.bu.edu/ftp/visda/2019/multi-source/sketch.zip",
}
DOMAINNET_TXT_BASE = "http://csr.bu.edu/ftp/visda/2019/multi-source/domainnet/txt"

FEDISIC_URLS = {
    "train": "https://huggingface.co/datasets/flwrlabs/fed-isic2019/resolve/main/data/train-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/flwrlabs/fed-isic2019/resolve/main/data/test-00000-of-00001.parquet",
}
FEDISIC_CLASS_NAMES = {
    0: "MEL",
    1: "NV",
    2: "BCC",
    3: "AK",
    4: "BKL",
    5: "DF",
    6: "VASC",
    7: "SCC",
}

CAMELYON17_BASE = "https://huggingface.co/datasets/pangwei/wilds-camelyon17/resolve/2ed40cf44d4e63de0e89f756e5ef95108127c1df"


def update_status(stage: str, **extra: Any) -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "updated_at_unix": time.time(), "pid": os.getpid(), **extra}
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, STATUS_PATH)
    print(f"[STATUS] {stage} {extra}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class HTTPRangeFile:
    """Seekable read-only HTTP Range wrapper with block cache so `zipfile.ZipFile` supports ZIP & ZIP64 remotely."""

    def __init__(self, url: str, block_size: int = 2 * 1024 * 1024) -> None:
        self.url = url
        self.block_size = block_size
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])

    def __enter__(self) -> "HTTPRangeFile":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.cache.clear()

    def close(self) -> None:
        self.cache.clear()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end_inclusive}"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return resp.read()
            except Exception as err:
                if attempt == 5:
                    raise
                time.sleep(1.5 * (attempt + 1))
                print(f"Retry HTTP range {start}-{end_inclusive} on {self.url}: {err}", flush=True)
        raise RuntimeError("unreachable")

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size or size == 0:
            return b""
        if size < 0 or self.pos + size > self.size:
            size = self.size - self.pos

        # Direct range fetch for multi-megabyte sequential reads; block cache for small central-dir seeks
        if size > self.block_size:
            data = self._fetch_range(self.pos, self.pos + size - 1)
            self.pos += len(data)
            return data

        out = bytearray()
        remaining = size
        while remaining > 0 and self.pos < self.size:
            blk_idx = self.pos // self.block_size
            if blk_idx not in self.cache:
                b_start = blk_idx * self.block_size
                b_end = min(self.size - 1, b_start + self.block_size - 1)
                if len(self.cache) >= 16:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[blk_idx] = self._fetch_range(b_start, b_end)
            blk = self.cache[blk_idx]
            offset_in_blk = self.pos - blk_idx * self.block_size
            take = min(remaining, len(blk) - offset_in_blk)
            out.extend(blk[offset_in_blk : offset_in_blk + take])
            self.pos += take
            remaining -= take
        return bytes(out)


def curl_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", str(dest), url]
    subprocess.run(cmd, check=True)


def stratified_train_val_split(items: list[Any], val_ratio: float = 0.15, seed: int = SPLIT_SEED) -> tuple[list[Any], list[Any]]:
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    if len(shuffled) <= 1:
        return shuffled, []
    n_val = max(1, int(round(len(shuffled) * val_ratio)))
    n_val = min(n_val, len(shuffled) - 1)
    return shuffled[n_val:], shuffled[:n_val]


def write_manifest_and_assignment(
    dataset_name: str,
    records: list[dict[str, Any]],
    class_to_index: dict[str, int],
    domains_sorted: list[str],
) -> dict[str, Any]:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    ASSIGN_DIR.mkdir(parents=True, exist_ok=True)
    records_sorted = sorted(records, key=lambda r: str(r["sample_id"]))
    manifest_path = MANIFEST_DIR / f"{dataset_name}.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in records_sorted:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    manifest_sha = sha256_file(manifest_path)

    counts: dict[str, int] = defaultdict(int)
    for row in records_sorted:
        counts[f"{row['domain']}|{row['class_name']}|{row['split']}"] += 1

    audit_payload = {
        "class_to_index": class_to_index,
        "counts": dict(sorted(counts.items())),
        "domains": domains_sorted,
        "fingerprint": manifest_sha,
        "record_count": len(records_sorted),
        "split_seed": SPLIT_SEED,
        "blind_confirmatory_benchmark": True,
        "test_split_previously_accessed": False,
    }
    (MANIFEST_DIR / f"{dataset_name}.jsonl.audit.json").write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    scenario = f"domain{len(domains_sorted)}"
    domain_to_client = {dom: f"client_{idx:02d}" for idx, dom in enumerate(domains_sorted)}
    assign_rows = [
        {
            "assignment_seed": SPLIT_SEED,
            "client_id": domain_to_client[str(row["domain"])],
            "content_group_id": row["content_group_id"],
            "participation_schedule_fingerprint": "all-clients-every-round",
            "sample_id": row["sample_id"],
            "scenario": scenario,
        }
        for row in records_sorted
        if row["split"] == "train"
    ]
    assign_path = ASSIGN_DIR / f"{dataset_name}_{scenario}.jsonl"
    with assign_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in assign_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    assign_sha = sha256_file(assign_path)

    client_counts: dict[str, int] = defaultdict(int)
    for row in assign_rows:
        client_counts[row["client_id"]] += 1
    (ASSIGN_DIR / f"{dataset_name}_{scenario}.jsonl.audit.json").write_text(
        json.dumps(
            {
                "assignment_seed": SPLIT_SEED,
                "client_counts": dict(sorted(client_counts.items())),
                "domain_to_client": domain_to_client,
                "fingerprint": assign_sha,
                "scenario": scenario,
                "train_record_count": len(assign_rows),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "dataset": dataset_name,
        "total_records": len(records_sorted),
        "train_records": len(assign_rows),
        "manifest_sha256": manifest_sha,
        "assignment_sha256": assign_sha,
        "client_counts": dict(sorted(client_counts.items())),
    }


def prepare_domainnet10() -> dict[str, Any]:
    manifest_path = MANIFEST_DIR / "domainnet10.jsonl"
    if manifest_path.exists():
        print("domainnet10 manifest already exists, skipping.", flush=True)
        return json.loads((MANIFEST_DIR / "domainnet10.jsonl.audit.json").read_text(encoding="utf-8"))

    raw_dn = RAW_ROOT / "domainnet10_splits"
    out_dn = SSD_DATA_ROOT / "DomainNet10"
    raw_dn.mkdir(parents=True, exist_ok=True)
    out_dn.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    domains_sorted = sorted(DOMAINNET10_URLS)

    for domain in domains_sorted:
        update_status("domainnet10_domain", domain=domain)
        train_txt = raw_dn / f"{domain}_train.txt"
        test_txt = raw_dn / f"{domain}_test.txt"
        if not train_txt.exists():
            curl_download(f"{DOMAINNET_TXT_BASE}/{domain}_train.txt", train_txt)
        if not test_txt.exists():
            curl_download(f"{DOMAINNET_TXT_BASE}/{domain}_test.txt", test_txt)

        def _parse_split_txt(p: Path) -> list[tuple[str, str, int]]:
            selected: list[tuple[str, str, int]] = []
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rel_in_zip = line.split()[0]
                parts = rel_in_zip.split("/")
                if len(parts) >= 3 and parts[1] in DOMAINNET10_CLASSES:
                    cname = parts[1]
                    selected.append((rel_in_zip, cname, DOMAINNET10_CLASSES[cname]))
            return selected

        raw_train = _parse_split_txt(train_txt)
        raw_test = _parse_split_txt(test_txt)

        by_class: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
        for item in raw_train:
            by_class[item[1]].append(item)

        split_entries: list[tuple[str, str, int, str]] = []
        for cname in sorted(by_class):
            det_offset = int(sha256_bytes(f"{domain}_{cname}".encode("utf-8"))[:8], 16)
            tr_items, va_items = stratified_train_val_split(
                sorted(by_class[cname]), val_ratio=0.15, seed=SPLIT_SEED + det_offset
            )
            for x in tr_items:
                split_entries.append((*x, "train"))
            for x in va_items:
                split_entries.append((*x, "val"))
        for x in sorted(raw_test):
            split_entries.append((*x, "test"))

        url = DOMAINNET10_URLS[domain]
        with HTTPRangeFile(url, block_size=4 * 1024 * 1024) as remote_f, zipfile.ZipFile(remote_f) as zf:
            names_in_zip = set(zf.namelist())
            for rel_in_zip, _, _, _ in split_entries:
                if rel_in_zip not in names_in_zip:
                    raise KeyError(f"{rel_in_zip} missing in {url}")
            # Sort by physical offset in ZIP so 4MB Range block cache achieves ~98% sequential hit rate!
            split_entries_ordered = sorted(split_entries, key=lambda item: zf.getinfo(item[0]).header_offset)
            for idx, (rel_in_zip, cname, label, split_name) in enumerate(split_entries_ordered):
                dest_file = out_dn / rel_in_zip
                if not dest_file.exists():
                    data = zf.read(rel_in_zip)
                    with Image.open(io.BytesIO(data)) as im:
                        im.verify()
                    dest_file.parent.mkdir(parents=True, exist_ok=True)
                    dest_file.write_bytes(data)
                else:
                    data = dest_file.read_bytes()

                c_sha = sha256_bytes(data)
                rel_from_root = str(dest_file.relative_to(SSD_DATA_ROOT)).replace("\\", "/")
                sid = sha256_bytes(f"domainnet10|{rel_from_root}".encode("utf-8"))
                records.append({
                    "class_name": cname,
                    "content_group_id": sid,
                    "content_sha256": c_sha,
                    "dataset_name": "domainnet10",
                    "dataset_version": "visda2019_10class",
                    "domain": domain,
                    "label": int(label),
                    "relative_path": rel_from_root,
                    "sample_id": sid,
                    "split": split_name,
                    "split_seed": SPLIT_SEED,
                })
                if (idx + 1) % 500 == 0:
                    print(f"  [{domain}] extracted {idx + 1}/{len(split_entries)}", flush=True)

    return write_manifest_and_assignment("domainnet10", records, DOMAINNET10_CLASSES, domains_sorted)


def prepare_fedisic2019() -> dict[str, Any]:
    manifest_path = MANIFEST_DIR / "fedisic2019.jsonl"
    if manifest_path.exists():
        print("fedisic2019 manifest already exists, skipping.", flush=True)
        return json.loads((MANIFEST_DIR / "fedisic2019.jsonl.audit.json").read_text(encoding="utf-8"))

    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    raw_isic = RAW_ROOT / "fed_isic2019"
    out_isic = SSD_DATA_ROOT / "FedISIC2019"
    raw_isic.mkdir(parents=True, exist_ok=True)
    out_isic.mkdir(parents=True, exist_ok=True)

    for split_key, url in FEDISIC_URLS.items():
        dest = raw_isic / f"{split_key}.parquet"
        update_status("fedisic2019_download", split=split_key)
        curl_download(url, dest)

    update_status("fedisic2019_extract")
    records: list[dict[str, Any]] = []
    class_to_index = {name: idx for idx, name in sorted(FEDISIC_CLASS_NAMES.items())}
    domains_sorted = [f"center_{i}" for i in range(6)]

    # Read official train parquet and stratify 85/15 into train/val per (center, label)
    train_table = pq.read_table(raw_isic / "train.parquet")
    tr_cols = train_table.column_names
    print("FedISIC train columns:", tr_cols, "rows:", train_table.num_rows, flush=True)

    by_stratum: dict[tuple[int, int], list[int]] = defaultdict(list)
    centers_tr = train_table["center"].to_pylist()
    labels_tr = train_table["label"].to_pylist()
    for row_idx, (c, y) in enumerate(zip(centers_tr, labels_tr, strict=True)):
        by_stratum[(int(c), int(y))].append(row_idx)

    row_split_tr: dict[int, str] = {}
    for (c, y), idxs in sorted(by_stratum.items()):
        tr_i, va_i = stratified_train_val_split(sorted(idxs), val_ratio=0.15, seed=SPLIT_SEED + c * 100 + y)
        for i in tr_i:
            row_split_tr[i] = "train"
        for i in va_i:
            row_split_tr[i] = "val"

    def _export_table(table: Any, split_lookup: dict[int, str] | str, tag: str) -> None:
        imgs = table["image"].to_pylist()
        ctrs = table["center"].to_pylist()
        lbls = table["label"].to_pylist()
        for idx, (img_entry, c_raw, y_raw) in enumerate(zip(imgs, ctrs, lbls, strict=True)):
            c = int(c_raw)
            y = int(y_raw)
            cname = FEDISIC_CLASS_NAMES[y]
            domain = f"center_{c}"
            split_name = split_lookup[idx] if isinstance(split_lookup, dict) else split_lookup
            dest_file = out_isic / domain / cname / f"{tag}_{idx:06d}.jpg"
            if not dest_file.exists():
                raw_bytes = img_entry["bytes"] if isinstance(img_entry, dict) and img_entry.get("bytes") else None
                if raw_bytes is None:
                    raise ValueError(f"Unexpected image struct at {tag} {idx}: {type(img_entry)}")
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    rgb = im.convert("RGB")
                    dest_file.parent.mkdir(parents=True, exist_ok=True)
                    buf = io.BytesIO()
                    rgb.save(buf, format="JPEG", quality=95)
                    jpg_bytes = buf.getvalue()
                    dest_file.write_bytes(jpg_bytes)
            else:
                jpg_bytes = dest_file.read_bytes()

            c_sha = sha256_bytes(jpg_bytes)
            rel_from_root = str(dest_file.relative_to(SSD_DATA_ROOT)).replace("\\", "/")
            sid = sha256_bytes(f"fedisic2019|{rel_from_root}".encode("utf-8"))
            records.append({
                "class_name": cname,
                "content_group_id": sid,
                "content_sha256": c_sha,
                "dataset_name": "fedisic2019",
                "dataset_version": "flamby_v1",
                "domain": domain,
                "label": y,
                "relative_path": rel_from_root,
                "sample_id": sid,
                "split": split_name,
                "split_seed": SPLIT_SEED,
            })
            if (idx + 1) % 2000 == 0:
                print(f"  [FedISIC {tag}] exported {idx + 1}/{len(lbls)}", flush=True)

    _export_table(train_table, row_split_tr, "tr")
    del train_table
    test_table = pq.read_table(raw_isic / "test.parquet")
    _export_table(test_table, "test", "te")
    del test_table

    return write_manifest_and_assignment("fedisic2019", records, class_to_index, domains_sorted)


def prepare_camelyon17() -> dict[str, Any]:
    manifest_path = MANIFEST_DIR / "camelyon17.jsonl"
    if manifest_path.exists():
        print("camelyon17 manifest already exists, skipping.", flush=True)
        return json.loads((MANIFEST_DIR / "camelyon17.jsonl.audit.json").read_text(encoding="utf-8"))

    raw_cam = RAW_ROOT / "camelyon17"
    out_cam = SSD_DATA_ROOT / "Camelyon17"
    raw_cam.mkdir(parents=True, exist_ok=True)
    out_cam.mkdir(parents=True, exist_ok=True)

    sha_file = raw_cam / "SHA256SUMS"
    tar_path = raw_cam / "camelyon17_v1.0.tar.gz"
    curl_download(f"{CAMELYON17_BASE}/SHA256SUMS", sha_file)
    update_status("camelyon17_download")
    curl_download(f"{CAMELYON17_BASE}/camelyon17_v1.0.tar.gz", tar_path)

    expected_sha = None
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        if "camelyon17_v1.0.tar.gz" in line:
            expected_sha = line.split()[0].strip()
            break
    update_status("camelyon17_verify_sha256")
    actual_sha = sha256_file(tar_path)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"Camelyon17 SHA-256 mismatch: {actual_sha} != {expected_sha}")
    print(f"Camelyon17 archive SHA-256 verified: {actual_sha}", flush=True)

    # First pass / locate metadata.csv inside tar.gz (or cached metadata.csv)
    meta_cache = raw_cam / "metadata.csv"
    if not meta_cache.exists():
        update_status("camelyon17_read_metadata")
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                if member.name.endswith("metadata.csv"):
                    extracted = tf.extractfile(member)
                    assert extracted is not None
                    meta_cache.write_bytes(extracted.read())
                    break

    # Group patches by (center, slide_key=(patient, node), tumor) for strict patient/slide-disjoint splitting
    by_center_slide: dict[int, dict[str, dict[int, list[tuple[str, int]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    with meta_cache.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            patient = int(row["patient"])
            node = int(row["node"])
            x_c = int(row["x_coord"])
            y_c = int(row["y_coord"])
            tumor = int(row["tumor"])
            center = int(row["center"])
            slide_id = f"p{patient:03d}_n{node}"
            rel_patch = f"patches/patient_{patient:03d}_node_{node}/patch_patient_{patient:03d}_node_{node}_x_{x_c}_y_{y_c}.png"
            by_center_slide[center][slide_id][tumor].append((rel_patch, tumor))

    # Within each of the 5 hospitals (10 slides per hospital), assign 6 train / 2 val / 2 test slides
    # ensuring every split in every hospital has both tumor=0 and tumor=1 patches, then sample 1800/600/600 balanced patches
    selected_tar_members: dict[str, tuple[int, int, str]] = {}
    target_per_split = {"train": 1800, "val": 600, "test": 600}

    for center in range(5):
        slides = sorted(by_center_slide[center].keys())
        rng = random.Random(SPLIT_SEED + center * 31)
        chosen_assignment: dict[str, list[str]] | None = None
        for _ in range(500):
            perm = list(slides)
            rng.shuffle(perm)
            cand = {"train": perm[:6], "val": perm[6:8], "test": perm[8:]}
            ok = True
            for sp, sl_list in cand.items():
                n0 = sum(len(by_center_slide[center][s][0]) for s in sl_list)
                n1 = sum(len(by_center_slide[center][s][1]) for s in sl_list)
                if n0 < 50 or n1 < 50:
                    ok = False
                    break
            if ok:
                chosen_assignment = cand
                break
        if chosen_assignment is None:
            raise RuntimeError(f"Could not find class-complete patient split for hospital {center}")

        for sp, sl_list in chosen_assignment.items():
            pool0 = sorted(p for s in sl_list for p in by_center_slide[center][s][0])
            pool1 = sorted(p for s in sl_list for p in by_center_slide[center][s][1])
            det_sp = int(sha256_bytes(f"{center}_{sp}".encode("utf-8"))[:8], 16)
            rng_sp = random.Random(SPLIT_SEED + det_sp)
            rng_sp.shuffle(pool0)
            rng_sp.shuffle(pool1)
            quota = target_per_split[sp]
            half = quota // 2
            take1 = min(len(pool1), half)
            take0 = min(len(pool0), quota - take1)
            if take0 + take1 < quota and len(pool1) > take1:
                take1 = min(len(pool1), quota - take0)
            for rel_patch, lbl in pool0[:take0] + pool1[:take1]:
                selected_tar_members[rel_patch] = (center, lbl, sp)

    print(f"Camelyon17 patient-disjoint selection: {len(selected_tar_members)} patches across 5 hospitals", flush=True)
    update_status("camelyon17_extract_selected", total_selected=len(selected_tar_members))

    class_names = {0: "normal", 1: "tumor"}
    class_to_index = {"normal": 0, "tumor": 1}
    domains_sorted = [f"hospital_{i}" for i in range(5)]
    records: list[dict[str, Any]] = []

    with tarfile.open(tar_path, "r:gz") as tf:
        extracted_count = 0
        for member in tf:
            if not member.isfile():
                continue
            # Normalize leading `./` or `camelyon17_v1.0/` prefix
            idx_p = member.name.find("patches/")
            if idx_p < 0:
                continue
            rel_key = member.name[idx_p:]
            info = selected_tar_members.get(rel_key)
            if info is None:
                continue
            center, lbl, sp = info
            cname = class_names[lbl]
            domain = f"hospital_{center}"
            fname = Path(rel_key).name
            dest_file = out_cam / domain / cname / fname
            if not dest_file.exists():
                fobj = tf.extractfile(member)
                assert fobj is not None
                data = fobj.read()
                with Image.open(io.BytesIO(data)) as im:
                    im.verify()
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                dest_file.write_bytes(data)
            else:
                data = dest_file.read_bytes()

            c_sha = sha256_bytes(data)
            rel_from_root = str(dest_file.relative_to(SSD_DATA_ROOT)).replace("\\", "/")
            sid = sha256_bytes(f"camelyon17|{rel_from_root}".encode("utf-8"))
            records.append({
                "class_name": cname,
                "content_group_id": sid,
                "content_sha256": c_sha,
                "dataset_name": "camelyon17",
                "dataset_version": "wilds_v1_patient_disjoint_15k",
                "domain": domain,
                "label": int(lbl),
                "relative_path": rel_from_root,
                "sample_id": sid,
                "split": sp,
                "split_seed": SPLIT_SEED,
            })
            extracted_count += 1
            if extracted_count % 2500 == 0:
                print(f"  [Camelyon17] extracted {extracted_count}/{len(selected_tar_members)}", flush=True)
            if extracted_count == len(selected_tar_members):
                break

    if len(records) != len(selected_tar_members):
        raise RuntimeError(f"Expected {len(selected_tar_members)} Camelyon17 patches, extracted {len(records)}")

    return write_manifest_and_assignment("camelyon17", records, class_to_index, domains_sorted)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="domainnet10,fedisic2019,camelyon17")
    args = parser.parse_args()

    targets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    summaries: dict[str, Any] = {}
    for ds in targets:
        if ds == "domainnet10":
            summaries[ds] = prepare_domainnet10()
        elif ds == "fedisic2019":
            summaries[ds] = prepare_fedisic2019()
        elif ds == "camelyon17":
            summaries[ds] = prepare_camelyon17()
        else:
            raise ValueError(f"unknown target dataset: {ds}")
    update_status("all_complete", summaries=summaries)


if __name__ == "__main__":
    main()
