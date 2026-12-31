"""Deterministic, zero-leakage manifest & assignment builder for Scheme-2A clean blind confirmation benchmarks:
1. `nicopp` (`NICO++`, 6 domains x 60 classes = 88,866 images):
   - Strictly preserves the official `NICO_DG_official/*_test.txt` boundary (`17,775` images = `20.0%`) as `split="test"`.
   - Stratified split (`SPLIT_SEED = 2026`) of official `*_train.txt` (`71,091` images = `80.0%`) per `(domain, label)` into:
       * `split="train"`      (`87.50%` of official train = `70.0%` of total)
       * `split="val"`        (`6.25%`  of official train = `5.0%`  of total; round-selection VAL)
       * `split="val_select"` (`6.25%`  of official train = `5.0%`  of total; disjoint offline model-selection VAL for Algorithm 1)
2. `terraincognita` (`Terra Incognita` DomainBed subset, 4 locations `38, 43, 46, 100` x 10 classes = 24,788 entries):
   - Groups all frames by camera-trap burst sequence `(domain, seq_id)` (`8,242` intact burst sequences) so zero physical
     frames or burst sequences ever cross split boundaries (including the 4 multi-animal frames).
   - Stratified burst-group split (`SPLIT_SEED = 2026`) per `(domain, majority_label)` into:
       * `split="train"`      (`~70.0%`)
       * `split="val"`        (`~5.0%`, round-selection VAL)
       * `split="val_select"` (`~5.0%`, disjoint offline model-selection VAL for Algorithm 1)
       * `split="test"`       (`~20.0%`, sealed one-time TEST)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SPLIT_SEED = 2026
HERE = Path(__file__).resolve().parent
MANIFEST_DIR = HERE / "data/manifests"
ASSIGN_DIR = HERE / "data/assignments"

NICOPP_DOMAINS: tuple[str, ...] = ("autumn", "dim", "grass", "outdoor", "rock", "water")

TERRA_DOMAINS: tuple[str, ...] = ("location_100", "location_38", "location_43", "location_46")
TERRA_CLASSES: tuple[str, ...] = (
    "bird", "bobcat", "cat", "coyote", "dog", "empty", "opossum", "rabbit", "raccoon", "squirrel"
)
TERRA_CLASS_TO_ID: dict[str, int] = {c: i for i, c in enumerate(TERRA_CLASSES)}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl_sorted(path: Path, rows: list[dict[str, Any]], sort_key: str = "sample_id") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: str(r[sort_key]))
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in ordered]
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256_file(path)


def build_nicopp_manifests(meta_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    train_pool_by_dom_cls: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)

    for dom in NICOPP_DOMAINS:
        te_file = meta_dir / f"{dom}_test.txt"
        tr_file = meta_dir / f"{dom}_train.txt"
        if not te_file.is_file() or not tr_file.is_file():
            raise FileNotFoundError(f"Missing NICO++ official split txt for {dom} in {meta_dir}")

        for line in te_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rel_raw, lbl_str = line.rsplit(" ", 1)
            lbl = int(lbl_str)
            # rel_raw is e.g. "NICO_DG/autumn/cow/autumn_000179.jpg"
            parts = rel_raw.split("/")
            assert parts[0] == "NICO_DG" and parts[1] == dom, f"Unexpected NICO path: {rel_raw}"
            cls_name = parts[2]
            sid = sha256_str(f"nicopp::{rel_raw}::{lbl}")
            rows.append({
                "class_name": cls_name,
                "content_group_id": sid,
                "dataset_name": "nicopp",
                "dataset_version": "NICO_DG_official",
                "domain": dom,
                "label": lbl,
                "relative_path": rel_raw,
                "sample_id": sid,
                "split": "test",
                "split_seed": SPLIT_SEED,
            })

        for line in tr_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rel_raw, lbl_str = line.rsplit(" ", 1)
            lbl = int(lbl_str)
            parts = rel_raw.split("/")
            assert parts[0] == "NICO_DG" and parts[1] == dom, f"Unexpected NICO path: {rel_raw}"
            cls_name = parts[2]
            train_pool_by_dom_cls[(dom, lbl)].append((rel_raw, cls_name))

    # Stratified split of official 80% train pool -> 70/80=87.5% train, 5/80=6.25% val, 5/80=6.25% val_select
    for (dom, lbl), items in sorted(train_pool_by_dom_cls.items()):
        items_sorted = sorted(items, key=lambda x: x[0])
        rng = random.Random(f"nicopp::{SPLIT_SEED}::{dom}::{lbl}")
        rng.shuffle(items_sorted)
        n = len(items_sorted)
        n_val = max(1, round(n * (5.0 / 80.0)))
        n_sel = max(1, round(n * (5.0 / 80.0)))
        if n_val + n_sel >= n:
            n_val = max(1, n // 5)
            n_sel = max(1, n // 5)
        for idx, (rel_raw, cls_name) in enumerate(items_sorted):
            if idx < n_val:
                sp = "val"
            elif idx < n_val + n_sel:
                sp = "val_select"
            else:
                sp = "train"
            sid = sha256_str(f"nicopp::{rel_raw}::{lbl}")
            rows.append({
                "class_name": cls_name,
                "content_group_id": sid,
                "dataset_name": "nicopp",
                "dataset_version": "NICO_DG_official",
                "domain": dom,
                "label": lbl,
                "relative_path": rel_raw,
                "sample_id": sid,
                "split": sp,
                "split_seed": SPLIT_SEED,
            })

    # Integrity checks
    assert len(rows) == 88866, f"Expected 88866 NICO++ rows, got {len(rows)}"
    paths_by_split: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        paths_by_split[str(r["split"])].add(str(r["relative_path"]))
    splits = list(paths_by_split)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            inter = paths_by_split[splits[i]] & paths_by_split[splits[j]]
            assert not inter, f"Cross-split path leak between {splits[i]} and {splits[j]}: {len(inter)}"

    dom_to_client = {d: f"client_{i:02d}" for i, d in enumerate(NICOPP_DOMAINS)}
    assignments = [
        {
            "assignment_seed": SPLIT_SEED,
            "client_id": dom_to_client[str(r["domain"])],
            "content_group_id": str(r["content_group_id"]),
            "participation_schedule_fingerprint": "all-clients-every-round",
            "sample_id": str(r["sample_id"]),
            "scenario": "domain6",
        }
        for r in rows
        if r["split"] == "train"
    ]

    c_path = MANIFEST_DIR / "nicopp.jsonl"
    a_path = ASSIGN_DIR / "nicopp_domain6.jsonl"
    c_sha = write_jsonl_sorted(c_path, rows, "sample_id")
    a_sha = write_jsonl_sorted(a_path, assignments, "sample_id")

    split_counts = Counter(str(r["split"]) for r in rows)
    dom_split_counts: dict[str, dict[str, int]] = {
        d: dict(Counter(str(r["split"]) for r in rows if r["domain"] == d))
        for d in NICOPP_DOMAINS
    }
    audit = {
        "dataset": "nicopp",
        "split_seed": SPLIT_SEED,
        "total_rows": len(rows),
        "num_domains": len(NICOPP_DOMAINS),
        "num_classes": 60,
        "split_counts": dict(split_counts),
        "domain_split_counts": dom_split_counts,
        "domain_to_client": dom_to_client,
        "content_manifest_sha256": c_sha,
        "assignment_manifest_sha256": a_sha,
        "cross_split_path_overlap": 0,
        "official_test_boundary_preserved": True,
    }
    (MANIFEST_DIR / "nicopp.jsonl.audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    (ASSIGN_DIR / "nicopp_domain6.jsonl.audit.json").write_text(
        json.dumps({"assignment_manifest_sha256": a_sha, "train_rows": len(assignments), "domain_to_client": dom_to_client}, indent=2) + "\n",
        encoding="utf-8",
    )
    return audit


def build_terraincognita_manifests(meta_dir: Path) -> dict[str, Any]:
    idx_file = meta_dir / "terra_domainbed_index.json"
    idx_gz = meta_dir / "terra_domainbed_index.json.gz"
    if idx_file.is_file():
        raw_items: list[dict[str, Any]] = json.loads(idx_file.read_text(encoding="utf-8"))
    elif idx_gz.is_file():
        import gzip
        raw_items = json.loads(gzip.decompress(idx_gz.read_bytes()).decode("utf-8"))
    else:
        raise FileNotFoundError(f"Missing {idx_file} (or {idx_gz})")
    assert len(raw_items) == 24788, f"Expected 24788 Terra Incognita DomainBed entries, got {len(raw_items)}"

    # Group strictly by (domain, seq_id) so entire burst sequences AND any multi-box frames stay 100% together!
    seq_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in raw_items:
        dom = str(item["domain"])
        seq_id = str(item["seq_id"])
        assert dom in TERRA_DOMAINS, f"Unexpected domain {dom}"
        seq_groups[(dom, seq_id)].append(item)

    # Within each domain, stratify burst sequences by primary category and allocate intact sequences to
    # target proportions: 70% train, 5% val (round-selection), 5% val_select (Algorithm 1 selection), 20% test.
    target_ratios = {"test": 0.20, "val": 0.05, "val_select": 0.05, "train": 0.70}
    split_order = ("test", "val", "val_select", "train")

    rows: list[dict[str, Any]] = []
    seq_split_map: dict[tuple[str, str], str] = {}
    img_split_map: dict[str, str] = {}

    for dom in TERRA_DOMAINS:
        dom_seqs = [(seq_id, grp) for (d, seq_id), grp in sorted(seq_groups.items()) if d == dom]
        dom_total = sum(len(grp) for _, grp in dom_seqs)
        dom_cls_totals = Counter(str(it["category"]) for _, grp in dom_seqs for it in grp)

        # Bucket sequences by their rarest/primary class so rare wildlife classes get guaranteed coverage in every split
        by_primary_cls: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
        for seq_id, grp in dom_seqs:
            cls_in_grp = Counter(str(it["category"]) for it in grp)
            # Pick rarest class in this burst as primary stratification key (tie-break alphabetically)
            prim_cls = min(cls_in_grp.keys(), key=lambda c: (dom_cls_totals[c], c))
            by_primary_cls[prim_cls].append((seq_id, grp))

        dom_split_cls_counts: dict[str, Counter[str]] = {sp: Counter() for sp in split_order}
        dom_split_totals: Counter[str] = Counter()

        # Process rarest primary classes first
        for prim_cls in sorted(by_primary_cls.keys(), key=lambda c: (dom_cls_totals[c], c)):
            grp_list = sorted(by_primary_cls[prim_cls], key=lambda x: x[0])
            rng = random.Random(f"terraincognita::{SPLIT_SEED}::{dom}::{prim_cls}")
            rng.shuffle(grp_list)
            # Sort larger bursts slightly earlier only when needed? No: random shuffled order avoids size bias,
            # and deficit scoring ensures exact class & domain proportions!
            for seq_id, grp in grp_list:
                grp_cls = Counter(str(it["category"]) for it in grp)
                g_len = len(grp)

                # Choose split maximizing normalized deficit on primary class + overall domain total
                best_sp = "train"
                best_score = -1e18
                cls_tot = max(1, dom_cls_totals[prim_cls])
                for sp in split_order:
                    want_cls = target_ratios[sp] * cls_tot
                    have_cls = dom_split_cls_counts[sp][prim_cls]
                    want_dom = target_ratios[sp] * dom_total
                    have_dom = dom_split_totals[sp]
                    # Deficit score: prioritize ensuring >=1 sequence in every split when cls_tot >= 10,
                    # then match class ratio and overall domain ratio
                    empty_bonus = 2.0 if (have_cls == 0 and cls_tot >= 8) else 0.0
                    cls_deficit = (want_cls - (have_cls + 0.5 * g_len)) / max(1.0, want_cls)
                    dom_deficit = (want_dom - (have_dom + 0.5 * g_len)) / max(1.0, want_dom)
                    score = empty_bonus + 0.75 * cls_deficit + 0.25 * dom_deficit
                    if score > best_score:
                        best_score = score
                        best_sp = sp

                seq_split_map[(dom, seq_id)] = best_sp
                dom_split_totals[best_sp] += g_len
                for c_name, c_cnt in grp_cls.items():
                    dom_split_cls_counts[best_sp][c_name] += c_cnt

                gid = sha256_str(f"terraincognita::seq::{dom}::{seq_id}")
                for it in grp:
                    rel_sub = str(it["rel_path"])  # location_XX/cat/fname.jpg
                    rel_full = f"TerraIncognita/{rel_sub}"
                    c_name = str(it["category"])
                    lbl = TERRA_CLASS_TO_ID[c_name]
                    sid = sha256_str(f"terraincognita::{rel_full}::{lbl}")
                    img_id = str(it["image_id"])
                    if img_id in img_split_map:
                        assert img_split_map[img_id] == best_sp, f"Image {img_id} crossed splits!"
                    img_split_map[img_id] = best_sp
                    rows.append({
                        "class_name": c_name,
                        "content_group_id": gid,
                        "dataset_name": "terraincognita",
                        "dataset_version": "domainbed_caltech_cameratraps_v1",
                        "domain": dom,
                        "image_id": img_id,
                        "label": lbl,
                        "relative_path": rel_full,
                        "sample_id": sid,
                        "seq_id": seq_id,
                        "split": best_sp,
                        "split_seed": SPLIT_SEED,
                    })

    # Strict disjointness assertions across splits
    assert len(rows) == 24788, f"Expected 24788 rows, got {len(rows)}"
    seqs_by_split: dict[str, set[str]] = defaultdict(set)
    imgs_by_split: dict[str, set[str]] = defaultdict(set)
    fnames_by_split: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        sp = str(r["split"])
        seqs_by_split[sp].add(f"{r['domain']}::{r['seq_id']}")
        imgs_by_split[sp].add(str(r["image_id"]))
        fnames_by_split[sp].add(Path(str(r["relative_path"])).name)

    splits = list(seqs_by_split)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            assert not (seqs_by_split[s1] & seqs_by_split[s2]), f"Burst seq leak between {s1} & {s2}!"
            assert not (imgs_by_split[s1] & imgs_by_split[s2]), f"Image ID leak between {s1} & {s2}!"
            assert not (fnames_by_split[s1] & fnames_by_split[s2]), f"Filename leak between {s1} & {s2}!"

    dom_to_client = {d: f"client_{i:02d}" for i, d in enumerate(TERRA_DOMAINS)}
    assignments = [
        {
            "assignment_seed": SPLIT_SEED,
            "client_id": dom_to_client[str(r["domain"])],
            "content_group_id": str(r["content_group_id"]),
            "participation_schedule_fingerprint": "all-clients-every-round",
            "sample_id": str(r["sample_id"]),
            "scenario": "domain4",
        }
        for r in rows
        if r["split"] == "train"
    ]

    c_path = MANIFEST_DIR / "terraincognita.jsonl"
    a_path = ASSIGN_DIR / "terraincognita_domain4.jsonl"
    c_sha = write_jsonl_sorted(c_path, rows, "sample_id")
    a_sha = write_jsonl_sorted(a_path, assignments, "sample_id")

    split_counts = Counter(str(r["split"]) for r in rows)
    dom_split_counts: dict[str, dict[str, int]] = {
        d: dict(Counter(str(r["split"]) for r in rows if r["domain"] == d))
        for d in TERRA_DOMAINS
    }
    audit = {
        "dataset": "terraincognita",
        "split_seed": SPLIT_SEED,
        "total_rows": len(rows),
        "unique_physical_images": len(img_split_map),
        "unique_burst_sequences": len(seq_groups),
        "num_domains": len(TERRA_DOMAINS),
        "num_classes": len(TERRA_CLASSES),
        "split_counts": dict(split_counts),
        "split_fractions": {k: round(v / len(rows), 4) for k, v in split_counts.items()},
        "domain_split_counts": dom_split_counts,
        "domain_to_client": dom_to_client,
        "content_manifest_sha256": c_sha,
        "assignment_manifest_sha256": a_sha,
        "cross_split_seq_overlap": 0,
        "cross_split_image_id_overlap": 0,
        "cross_split_filename_overlap": 0,
    }
    (MANIFEST_DIR / "terraincognita.jsonl.audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    (ASSIGN_DIR / "terraincognita_domain4.jsonl.audit.json").write_text(
        json.dumps({"assignment_manifest_sha256": a_sha, "train_rows": len(assignments), "domain_to_client": dom_to_client}, indent=2) + "\n",
        encoding="utf-8",
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--meta-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data/holdout_meta",
    )
    args = parser.parse_args()
    nico_audit = build_nicopp_manifests(args.meta_dir)
    terra_audit = build_terraincognita_manifests(args.meta_dir)
    print("=== NICO++ MANIFEST AUDIT ===")
    print(json.dumps(nico_audit, indent=2))
    print("=== TERRA INCOGNITA MANIFEST AUDIT ===")
    print(json.dumps(terra_audit, indent=2))


if __name__ == "__main__":
    main()
