"""Zero-tuning validation & guarded-ready runner for `camelyon17`, `fedisic2019`, and `domainnet10`."""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import traceback
from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dcrcng.data.dataset import read_jsonl
from dcrcng.data.loaders import build_train_val_loaders
from dcrcng.federated.aggregation import mean_pairwise_delta_cosine, state_delta_norm
from dcrcng.federated.trainer import is_better_validation, validation_tuple
from dcrcng.hashing import atomic_write_json, hash_json, sha256_file
from dcrcng.metrics import evaluate_domains
from dcrcng.optimization import round_learning_rate
from dcrcng.reproducibility import derived_seed, seed_everything

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from models_exp import (  # type: ignore[no-redef]
        METHOD_PAPER_NAMES,
        METHODS,
        TES_GASD_FROZEN,
        aggregate_shared_states,
        build_expansion_model,
        collect_mechanism_telemetry,
        private_state_keys,
        train_local_fedted2,
    )
else:
    from .models_exp import (
        METHOD_PAPER_NAMES,
        METHODS,
        TES_GASD_FROZEN,
        aggregate_shared_states,
        build_expansion_model,
        collect_mechanism_telemetry,
        private_state_keys,
        train_local_fedted2,
    )


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SSD_DATA_ROOT = Path(os.environ.get("FORTH_SCI_TIER1_DATA_ROOT", str(ROOT / "data/tier1_datasets")))

BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "camelyon17": {
        "num_classes": 2,
        "scenario": "domain5",
        "domains": ("hospital_0", "hospital_1", "hospital_2", "hospital_3", "hospital_4"),
    },
    "fedisic2019": {
        "num_classes": 8,
        "scenario": "domain6",
        "domains": ("center_0", "center_1", "center_2", "center_3", "center_4", "center_5"),
    },
    "domainnet10": {
        "num_classes": 10,
        "scenario": "domain6",
        "domains": ("clipart", "infograph", "painting", "quickdraw", "real", "sketch"),
    },
}

# Exact frozen V10 / Fair-Controls optimization & augmentation recipe (zero dataset-specific tuning!)
FROZEN_RECIPE = {
    "image_size": 224,
    "batch_size": 128,
    "local_epochs": 5,
    "global_rounds": 100,
    "optimizer": {
        "name": "adamw",
        "lr": 0.001322772580129918,
        "beta1": 0.85,
        "beta2": 0.995,
        "eps": 1e-8,
        "amsgrad": False,
        "weight_decay": 1.0866632625723957e-7,
    },
    "scheduler": {"name": "cosine", "min_lr_ratio": 0.001},
    "regularization": {"label_smoothing": 0.2, "grad_clip_norm": 5.0},
    "augmentation": {
        "crop_scale_min": 0.6,
        "horizontal_flip_p": 0.0,
        "color_jitter": 0.3,
        "random_erasing_p": 0.0,
    },
}


def build_benchmark_config(dataset: str, seed: int, workers: int) -> dict[str, Any]:
    spec = BENCHMARK_SPECS[dataset]
    c_manifest = HERE / f"data/manifests/{dataset}.jsonl"
    a_manifest = HERE / f"data/assignments/{dataset}_{spec['scenario']}.jsonl"
    return {
        "dataset": dataset,
        "scenario": spec["scenario"],
        "data_root": str(SSD_DATA_ROOT),
        "content_manifest": str(c_manifest),
        "assignment_manifest": str(a_manifest),
        "content_manifest_sha256": sha256_file(c_manifest),
        "assignment_manifest_sha256": sha256_file(a_manifest),
        "domain_mapping": {d: d for d in spec["domains"]},
        "num_classes": int(spec["num_classes"]),
        "num_clients": len(spec["domains"]),
        "num_workers": int(workers),
        "training_seed": int(seed),
        **FROZEN_RECIPE,
    }


def cpu_state(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())


def save_torch(path: Path, value: object) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def split_state(
    state: Mapping[str, torch.Tensor], priv_keys: set[str]
) -> tuple[OrderedDict[str, torch.Tensor], OrderedDict[str, torch.Tensor]]:
    shared = OrderedDict((k, v.detach().cpu().clone()) for k, v in state.items() if k not in priv_keys)
    priv = OrderedDict((k, v.detach().cpu().clone()) for k, v in state.items() if k in priv_keys)
    return shared, priv


def compose_state(
    shared: Mapping[str, torch.Tensor], priv: Mapping[str, torch.Tensor], all_keys: list[str]
) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((k, (priv if k in priv else shared)[k]) for k in all_keys)


def domain_client_map(config: dict[str, Any]) -> dict[str, str]:
    rows = {str(r["sample_id"]): r for r in read_jsonl(Path(config["content_manifest"])) if r["split"] == "train"}
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for a in read_jsonl(Path(config["assignment_manifest"])):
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


@torch.no_grad()
def evaluate_composed(
    model: nn.Module,
    method: str,
    shared: Mapping[str, torch.Tensor],
    private_by_client: Mapping[str, Mapping[str, torch.Tensor]],
    all_keys: list[str],
    loaders: dict[str, Any],
    domain_clients: Mapping[str, str],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if method == "ours_shared_bn":
        model.load_state_dict(compose_state(shared, {}, all_keys), strict=True)
        return evaluate_domains(model, loaders, device), {}

    per_domain: dict[str, float] = {}
    domain_counts: dict[str, int] = {}
    domain_tele: dict[str, Any] = {}
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for dom, loader in sorted(loaders.items()):
        client = domain_clients[dom]
        model.load_state_dict(compose_state(shared, private_by_client[client], all_keys), strict=True)
        metrics = evaluate_domains(model, {dom: loader}, device)
        per_domain[dom] = float(metrics["per_domain_accuracy"][dom])
        cnt = int(metrics["domain_sample_count"][dom])
        domain_counts[dom] = cnt
        total_loss += float(metrics["loss"]) * cnt
        total_correct += int(round(per_domain[dom] * cnt))
        total_count += cnt
        domain_tele[dom] = collect_mechanism_telemetry(model)

    vals = list(per_domain.values())
    agg_tele: dict[str, Any] = {"by_domain": domain_tele}
    for f in ("ted_w_mean", "ted_tau_mean", "ted_active_frac"):
        fv = [t[f] for t in domain_tele.values() if f in t]
        if fv:
            agg_tele[f] = sum(fv) / len(fv)
    return {
        "loss": total_loss / total_count,
        "per_domain_accuracy": per_domain,
        "macro_domain_accuracy": sum(vals) / len(vals),
        "worst_domain_accuracy": min(vals),
        "pooled_accuracy": total_correct / total_count,
        "sample_count": total_count,
        "domain_sample_count": domain_counts,
    }, agg_tele


def summarize_campaign(root: Path) -> None:
    plan = json.loads((root / "study_plan.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for p in sorted((root / "runs").glob("*/result.json")):
        res = json.loads(p.read_text(encoding="utf-8"))
        hist = json.loads((p.parent / "metrics.json").read_text(encoding="utf-8"))
        l20 = hist[-20:]
        records.append({
            **res["identity"],
            "method": res["method"],
            "paper_name": res["paper_name"],
            "total_params": res["total_parameters"],
            "macro_pct": 100.0 * float(res["macro_domain_accuracy"]),
            "pooled_pct": 100.0 * float(res["pooled_accuracy"]),
            "worst_pct": 100.0 * float(res["worst_domain_accuracy"]),
            "per_domain": {k: 100.0 * float(v) for k, v in res["per_domain_accuracy"].items()},
            "best_round": int(res["best_round"]),
            "last20_macro_pct": 100.0 * statistics.mean(float(x["macro_domain_accuracy"]) for x in l20),
            "cos_last20": statistics.mean(float(x["client_delta_mean_pairwise_cosine"]) for x in l20),
            "ted_act": res.get("telemetry", {}).get("ted_active_frac"),
        })

    if records:
        flat = []
        for r in records:
            row = {k: v for k, v in r.items() if k != "per_domain"}
            for d, val in sorted(r["per_domain"].items()):
                row[f"dom_{d}_pct"] = val
            flat.append(row)
        fnames: list[str] = []
        for row in flat:
            for k in row:
                if k not in fnames:
                    fnames.append(k)
        with (root / "run_results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fnames)
            w.writeheader()
            w.writerows(flat)

    lines = [
        "# Zero-Tuning Multi-Benchmark Expansion Report (Blind Confirmatory Benchmarks)",
        "",
        f"完成 {len(records)}/{len(plan['runs'])} 组（计划 seeds={plan['seeds']}）。训练期间零测试集访问（`test_access_allowed=False`）。",
        "",
        "| 数据集 | 方法（论文真实角色） | 参数量 | n | VAL Macro (%) | VAL Pooled (%) | 最差域/医院 (%) | 各域/医院明细 (%) | 末20轮 (%) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for ds in plan["datasets"]:
        for m in plan["methods"]:
            sel = [r for r in records if r["dataset"] == ds and r["method"] == m]
            if not sel:
                continue
            doms = sorted(sel[0]["per_domain"])
            d_str = ", ".join(f"{d}:{statistics.mean(r['per_domain'][d] for r in sel):.2f}" for d in doms)
            mac_m = statistics.mean(r["macro_pct"] for r in sel)
            mac_sd = f" ± {statistics.stdev(r['macro_pct'] for r in sel):.2f}" if len(sel) > 1 else ""
            pool_m = statistics.mean(r["pooled_pct"] for r in sel)
            wst_m = statistics.mean(r["worst_pct"] for r in sel)
            l20_m = statistics.mean(r["last20_macro_pct"] for r in sel)
            pm_m = sel[0]["total_params"] / 1e6
            lines.append(
                f"| `{ds}` | {METHOD_PAPER_NAMES[m]} | `{pm_m:.2f}M` | {len(sel)} | **{mac_m:.2f}{mac_sd}** | {pool_m:.2f} | **{wst_m:.2f}** | {d_str} | {l20_m:.2f} |"
            )
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_one_run(
    model: nn.Module,
    method: str,
    train: dict[str, Any],
    val: dict[str, Any],
    counts: dict[str, int],
    config: dict[str, Any],
    directory: Path,
    identity: dict[str, Any],
    device: torch.device,
    domain_clients: dict[str, str],
    *,
    deadline: float,
) -> bool:
    directory.mkdir(parents=True, exist_ok=True)
    all_keys = list(model.state_dict())
    priv_keys = private_state_keys(model, method)
    last_path = directory / "last.pt"
    rounds = int(config["global_rounds"])
    local_epochs = int(config["local_epochs"])
    clients = sorted(train)

    history: list[dict[str, Any]] = []
    best: tuple[float, float, float, int] | None = None
    best_shared: OrderedDict[str, torch.Tensor] | None = None
    best_private: dict[str, OrderedDict[str, torch.Tensor]] = {}

    if last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        if ckpt["identity"] != identity:
            raise ValueError("resume identity mismatch")
        history = ckpt["history"]
        best = tuple(ckpt["best"]) if ckpt["best"] is not None else None
        best_shared = OrderedDict(ckpt["best_shared"]) if ckpt["best_shared"] is not None else None
        best_private = {c: OrderedDict(s) for c, s in ckpt["best_private"].items()}
        private_by_client = {c: OrderedDict(s) for c, s in ckpt["private_by_client"].items()}
        current_shared = OrderedDict(ckpt["shared_state"])
    else:
        init_sd = cpu_state(model)
        current_shared, init_priv = split_state(init_sd, priv_keys)
        private_by_client = {c: OrderedDict(init_priv) for c in clients}

    start = len(history)
    model.to(device)
    weights = [counts[c] for c in clients]
    total_w = sum(weights)
    shared_param_names = sorted(n for n, _ in model.named_parameters() if n not in priv_keys)
    total_params = sum(p.numel() for p in model.parameters())

    for round_id in range(start, rounds):
        if time.time() >= deadline:
            return False
        began = time.monotonic()
        local_states: list[OrderedDict[str, torch.Tensor]] = []
        local_private: dict[str, OrderedDict[str, torch.Tensor]] = {}
        c_stats: list[dict[str, float]] = []
        lr = round_learning_rate(float(config["optimizer"]["lr"]), round_id, rounds, config["scheduler"])
        for client in clients:
            model.load_state_dict(compose_state(current_shared, private_by_client[client], all_keys), strict=True)
            seed_everything(derived_seed(int(config["training_seed"]), "client_round", round_id, client))
            st = train_local_fedted2(
                model,
                train[client],
                method=method,
                device=device,
                epochs=local_epochs,
                lr=lr,
                optimizer_config=config["optimizer"],
                label_smoothing=float(config["regularization"]["label_smoothing"]),
                grad_clip_norm=float(config["regularization"]["grad_clip_norm"]),
                global_seed=int(config["training_seed"]),
                round_id=round_id,
                client_id=client,
            )
            c_stats.append(st)
            s_out, p_out = split_state(cpu_state(model), priv_keys)
            local_states.append(s_out)
            local_private[client] = p_out

        prev_shared = current_shared
        current_shared = aggregate_shared_states(local_states, weights)
        private_by_client = local_private

        val_metrics, round_tele = evaluate_composed(
            model, method, current_shared, private_by_client, all_keys, val, domain_clients, device
        )
        before = {n: prev_shared[n] for n in shared_param_names if n in prev_shared}
        after = {n: current_shared[n] for n in shared_param_names if n in current_shared}
        record: dict[str, Any] = {
            "round": round_id,
            "learning_rate": lr,
            **val_metrics,
            "global_update_norm": state_delta_norm(before, after) if before else 0.0,
            "client_delta_mean_pairwise_cosine": mean_pairwise_delta_cosine(
                after,
                [{n: s[n] for n in shared_param_names if n in s} for s in local_states],
            ),
            "kd_loss": sum(s.get("kd_loss", 0.0) * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "feat_loss": sum(s.get("feat_loss", 0.0) * w for s, w in zip(c_stats, weights, strict=True)) / total_w,
            "telemetry": {k: v for k, v in round_tele.items() if k != "by_domain"},
        }
        if is_better_validation(record, best):
            best = validation_tuple(record)
            best_shared = OrderedDict(current_shared)
            best_private = {c: OrderedDict(s) for c, s in private_by_client.items()}
        assert best is not None and best_shared is not None
        record["round_wall_seconds"] = time.monotonic() - began
        history.append(record)
        save_torch(last_path, {
            "identity": identity, "round": round_id, "shared_state": current_shared,
            "private_by_client": private_by_client, "history": history, "best": list(best),
            "best_shared": best_shared, "best_private": best_private, "method": method,
        })
        atomic_write_json(directory / "metrics.json", history)
        print(json.dumps({
            "run": directory.name, "round": round_id + 1, "method": method,
            "val_macro": round(record["macro_domain_accuracy"], 4),
            "best_macro": round(best[0], 4),
            "pooled": round(record["pooled_accuracy"], 4),
            "worst": round(record["worst_domain_accuracy"], 4),
            "sec": round(record["round_wall_seconds"], 1),
        }), flush=True)

    assert best is not None and best_shared is not None
    final_metrics, final_tele = evaluate_composed(
        model, method, best_shared, best_private, all_keys, val, domain_clients, device
    )
    save_torch(directory / "best_val.pt", {
        "identity": identity, "round": -best[3], "shared_state": best_shared,
        "private_by_client": best_private, "method": method, "selection": "validation_only",
    })
    res = {
        "identity": identity,
        "method": method,
        "paper_name": METHOD_PAPER_NAMES[method],
        "total_parameters": total_params,
        "split": "val",
        "confirmatory_eligible": True,
        "test_accessed_by_this_campaign": False,
        "best_round": -best[3],
        **final_metrics,
        "telemetry": final_tele,
        "rounds_completed": rounds,
        "training_wall_seconds": sum(float(r["round_wall_seconds"]) for r in history),
        "checkpoint_sha256": sha256_file(directory / "best_val.pt"),
    }
    atomic_write_json(directory / "result.json", res)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", type=str, default="fedisic2019,camelyon17,domainnet10")
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--methods", type=str, default=",".join(METHODS))
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-hours", type=float, default=36.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    for ds in datasets:
        if ds not in BENCHMARK_SPECS:
            raise ValueError(f"unknown dataset: {ds}")
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"unknown method: {m}")

    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    plan_path = args.output / "study_plan.json"

    if args.resume:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        rows = []
        order = 0
        for seed in seeds:
            for ds in datasets:
                cfg_preview = build_benchmark_config(ds, seed, args.workers)
                for m in methods:
                    order += 1
                    rows.append({
                        "order": order,
                        "dataset": ds,
                        "seed": seed,
                        "method": m,
                        "content_manifest_sha256": cfg_preview["content_manifest_sha256"],
                        "assignment_manifest_sha256": cfg_preview["assignment_manifest_sha256"],
                    })
        plan = {
            "study_id": "zero-tuning-multi-benchmark-expansion-20261211",
            "datasets": datasets,
            "seeds": seeds,
            "methods": methods,
            "rounds": int(args.rounds),
            "workers": int(args.workers),
            "max_active_hours": float(args.max_hours),
            "frozen_recipe": FROZEN_RECIPE,
            "tes_gasd_frozen": TES_GASD_FROZEN,
            "test_access_allowed": False,
            "confirmatory_eligible": True,
            "runs": rows,
        }
        atomic_write_json(plan_path, plan, exclusive=True)

    fingerprint = hash_json(plan)
    status_path = args.output / "campaign_status.json"
    started = time.time()
    deadline = started + float(plan["max_active_hours"]) * 3600.0
    completed: list[dict[str, Any]] = []

    def set_status(phase: str, **extra: Any) -> None:
        atomic_write_json(status_path, {
            "status": phase, "pid": os.getpid(), "plan_sha256": fingerprint,
            "completed_runs": len(completed), "total_runs": len(plan["runs"]),
            "active_seconds": time.time() - started, **extra,
        })

    try:
        summarize_campaign(args.output)
        for row in plan["runs"]:
            name = f"{int(row['order']):02d}_{row['dataset']}_seed{row['seed']}_{row['method']}"
            directory = args.output / "runs" / name
            identity = {**row, "study_plan_sha256": fingerprint}
            if (directory / "result.json").exists():
                completed.append(json.loads((directory / "result.json").read_text(encoding="utf-8")))
                continue
            cfg = build_benchmark_config(row["dataset"], int(row["seed"]), int(plan["workers"]))
            cfg["global_rounds"] = int(plan["rounds"])
            seed_everything(int(row["seed"]), deterministic=True)
            model = build_expansion_model(int(cfg["num_classes"]), row["method"]).to(device)
            train_ld, val_ld, counts = build_train_val_loaders(cfg, ROOT, num_workers_override=int(plan["workers"]))
            dmap = domain_client_map(cfg)
            set_status("running", active_run=name, dataset=row["dataset"], method=row["method"], seed=row["seed"])
            print(f"START {name} ({METHOD_PAPER_NAMES[row['method']]})", flush=True)
            ok = train_one_run(
                model, row["method"], train_ld, val_ld, counts, cfg, directory, identity, device, dmap, deadline=deadline
            )
            if not ok:
                set_status("budget_stopped", active_run=name)
                return
            completed.append(json.loads((directory / "result.json").read_text(encoding="utf-8")))
            atomic_write_json(args.output / "completed_results.json", completed)
            summarize_campaign(args.output)
            del model, train_ld, val_ld
            torch.cuda.empty_cache()
        summarize_campaign(args.output)
        set_status("complete")
    except BaseException as err:
        set_status("failed", error=str(err), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
