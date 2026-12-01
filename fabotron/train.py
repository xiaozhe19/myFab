"""Train the Fabotron distributional predictor (Token v3 input; S-T backbone + step stream; linear heads)."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from fabotron.dataset import load_collection_datasets
from fabotron.loss import FabotronLoss, StateMetrics
from fabotron.layout import TargetCoder, TokenLayout
from fabotron.model.fabotron import Fabotron
from fabotron.model.step_decoder_block import UPSTREAM
from fabotron.model.temporal_attention import WINDOW


ROOT = Path(__file__).resolve().parents[1]
HK_TIME = timezone(timedelta(hours=8))
EVAL_INTERVAL = 10   # 每 10 个 epoch 做一次完整抽样评估（其余 epoch 只算验证 loss）
UPSTREAM_L1 = 0.001                # 上游距离权重的 L1（权重为正，即平均值）
# 固定的训练设置（不做成命令行参数）
MODEL_DATABASE = ROOT / "data/model/fab_model.sqlite"   # 核对模型库与采集数据的 schema 一致
FF_MULT = 4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
LR_FACTOR, LR_PATIENCE = 0.25, 2   # ReduceLROnPlateau：验证 loss 连续 2 个 epoch 不降 -> lr × 0.25
THREADS = 2
FINAL_EVAL_STRIDE = 8              # 最终 val / test 评估每 8 帧一个窗口（相邻窗口大多重复）


def to_device(batch, device):
    *tables, indices = batch
    return [t.to(device, non_blocking=True) for t in tables], indices


def train_one_batch(model, tables, optimizer, objective, grad_clip=1.0):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    x_counts, x_features, _, _ = tables
    # 每帧都预测下一帧：第 t 帧（只看 0..t）的目标是第 t+1 帧，loss 对所有帧平均
    targets = model.frame_targets(*tables)
    loss, _ = objective(model(x_counts, x_features, targets, all_frames=True), targets)
    loss = loss + UPSTREAM_L1 * model.upstream_weights().mean()
    # 不在每步检查 NaN：检查要等 GPU 算完（同步），CPU 就没法提前准备下一步（实测慢 20–30%）。
    # NaN 会传进参数和累计的 loss，由 epoch 末的 loss 检查和验证的 logits 检查报错。
    loss.backward()
    if grad_clip > 0:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return loss.detach()


@torch.no_grad()
def evaluate_loss(model, loader, objective, device):
    """Teacher-forcing loss only, with the same batch weighting as full evaluation."""
    model.eval()
    sums, count = {}, 0
    for batch in loader:
        tables, _ = to_device(batch, device)
        targets = model.coder.targets(*tables)
        outputs = model(tables[0], tables[1], targets)
        if not all(torch.isfinite(outputs[k]).all() for k in ("flow", "stage", "c")):
            raise RuntimeError("Non-finite logits")
        size = len(tables[0])
        for name, value in objective.components(outputs, targets).items():
            sums[name] = sums.get(name, 0.0) + value.double() * size
        count += size
    if not count:
        raise ValueError("Empty evaluation set")
    parts = {name: float(value / count) for name, value in sums.items()}
    return {"samples": count, "components": parts, "loss": float(objective.combine(parts))}


@torch.no_grad()
def evaluate(model, loader, objective, device, trajectories, persistence=False, samples=8, seed=0):
    """persistence=True: 下一帧 = 上一帧，在完全相同的样本上算点估计指标。

    模型：联合 NLL 用 teacher forcing；分布指标用 ``model.sample_many`` 抽 samples 份下一帧
    （固定随机种子，所以每个 epoch 的评估可比；覆盖率按秩 PIT 算，对 samples 无偏）。
    """
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    coder = model.coder
    metric_objective = None if persistence else objective
    total = StateMetrics(coder, metric_objective)
    separate = {index: StateMetrics(coder, metric_objective) for index in range(len(trajectories))}
    for batch in loader:
        tables, indices = to_device(batch, device)
        targets = coder.targets(*tables)
        outputs = ensemble = None
        if not persistence:
            # 主干只算一次，teacher-forcing NLL 和抽样共用
            encoded = model.backbone(tables[0], tables[1])
            outputs = model(tables[0], tables[1], targets, encoded=encoded)
            if not all(torch.isfinite(outputs[k]).all() for k in ("flow", "stage", "c")):
                raise RuntimeError("Non-finite logits")
            ensemble = model.sample_many(tables[0], tables[1], samples, generator, encoded=encoded)
        total.update(targets, ensemble, outputs)
        for index in indices.unique().tolist():
            mask = (indices == index).to(device)
            sub_targets = {key: value[mask] for key, value in targets.items()}
            def pick(result, dim=0):
                if result is None:
                    return None
                return {key: value.index_select(dim, mask.nonzero().squeeze(1)) for key, value in result.items()}
            separate[index].update(sub_targets, pick(ensemble, dim=1), pick(outputs))
    result = total.result()
    result["per_trajectory"] = [
        {"name": trajectories[index].name, "database": str(trajectories[index].database),
         "run_id": trajectories[index].run_id, **metrics.result()}
        for index, metrics in separate.items() if metrics.count
    ]
    return result


def check_model_database(model_database, trajectory):
    from fab.model.sqlite_loader import load_fab_model_from_sqlite
    from fab.plugins.tokenizer_core import TokenizerConfig, ToolGroupTokenizer

    schema = trajectory.schema
    model = load_fab_model_from_sqlite(model_database)
    config = TokenizerConfig(
        processing_edges_minutes=schema["processing_edges_minutes"],
        downtime_ratio_edges=schema["downtime_ratio_edges"],
        dispatch_rules=schema["dispatch_rules"], horizon_minutes=schema["horizon_minutes"],
        wip_scale=schema["normalization"]["W"], queue_scale=schema["normalization"]["Q"],
    )
    recipe_mapping = None
    if schema["recipe_source"] == "explicit_static_mapping":
        recipe_mapping = {(p, step): recipe for p, step, group, recipe, visit in schema["steps"]}
    tokenizer = ToolGroupTokenizer(model, config, recipe_by_step=recipe_mapping)
    if tokenizer.schema_id != trajectory.schema_id:
        raise ValueError("Model database and snapshot schema differ; supply the matching model database")


def source_hashes():
    paths = [Path(__file__), ROOT / "fabotron/dataset.py", ROOT / "fabotron/loss.py", ROOT / "fabotron/layout.py",
             ROOT / "fabotron/token_view.py", ROOT / "fabotron/data_collection/common.py",
             *sorted((ROOT / "fabotron/model").glob("*.py"))]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-manifest", type=Path, required=True,
                        help="Complete collection manifest; hold out whole simulation seeds")
    parser.add_argument("--history-len", type=int, default=16,
                        help="Frames per window (attention itself is a sliding window of 8; 16 lets the last frame "
                             "see its full 15-frame context); train and in-training validation windows are this many "
                             "frames apart")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--group-layers", type=int, default=1, help="Stacked [spatial -> temporal] layers (N)")
    parser.add_argument("--step-layers", type=int, default=1, help="Stacked step blocks (M)")
    parser.add_argument("--heads", type=int, default=1, help="Attention heads (d-model is split across them)")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-snapshots", type=int, help="Prefix per run, for short smoke checks")
    args = parser.parse_args(argv)
    if min(args.history_len, args.batch_size, args.epochs, args.patience, args.group_layers, args.step_layers,
           args.heads) < 1:
        parser.error("History length, batch size, epochs, patience, layers and heads must be positive")
    if args.d_model < 2 or args.d_model % 2:
        parser.error("d-model must be a positive even number for RoPE")
    if args.d_model % args.heads or (args.d_model // args.heads) % 2:
        parser.error("d-model / heads must be an even integer for RoPE")
    if not 0 <= args.dropout < 1 or args.lr <= 0:
        parser.error("Invalid dropout or learning rate")
    return args


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    output_dir = args.output_dir or ROOT / "data/training/fabotron" / datetime.now(HK_TIME).strftime("%Y%m%d_%H%M%S_%f")
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty; refusing to overwrite: {output_dir}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(THREADS)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    # 确定性模式默认会把每块新分配的显存先填 NaN（每步约 9 ms）；结果不依赖未初始化内存，关掉不影响结果
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"Training device: {device}", flush=True)
    trajectories, datasets = load_collection_datasets(args.collection_manifest, args.history_len, args.max_snapshots)
    databases = [trajectory.database for trajectory in trajectories]
    schema = trajectories[0].schema
    objective = FabotronLoss({"C": 4.0, "F": 1.0, "P": 0.4})                                   # 加权 NLL；history 里 C/F/P 仍是未加权值
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        name: DataLoader(dataset, batch_size=args.batch_size, shuffle=name == "train", num_workers=0,
                         pin_memory=device.type == "cuda", generator=generator if name == "train" else None)
        for name, dataset in datasets.items()
    }
    print("Sequences: " + ", ".join(f"{name}={len(dataset)}" for name, dataset in datasets.items()), flush=True)
    check_model_database(MODEL_DATABASE, trajectories[0])
    model_config = {"d_model": args.d_model, "ff_mult": FF_MULT, "dropout": args.dropout,
                    "group_layers": args.group_layers, "step_layers": args.step_layers, "step_temporal": True,
                    "heads": args.heads}
    # 只用训练集拟合 C 的范围和先验、流量先验，再建模型。头的权重置零 + 偏置 = 先验，初始输出就是边际分布。
    coder = TargetCoder(TokenLayout(schema))
    calibration = coder.calibrate(datasets["train"])
    print("C tiers (column -> {R: groups}): " + json.dumps(calibration["C"]["groups_per_tier"]), flush=True)
    model = Fabotron(schema, coder, **model_config)
    model.init_from_coder()
    model = model.to(device)
    model.amp = device.type == "cuda"                            # 主干 bf16（头、loss、抽样仍 fp32）
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY,
                                  fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=LR_FACTOR,
                                                           patience=LR_PATIENCE)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"model_database": str(MODEL_DATABASE), "ff_mult": FF_MULT, "weight_decay": WEIGHT_DECAY,
                   "grad_clip": GRAD_CLIP, "lr_factor": LR_FACTOR, "lr_patience": LR_PATIENCE, "threads": THREADS,
                   "train_stride": args.history_len, "val_stride": args.history_len,
                   "final_eval_stride": FINAL_EVAL_STRIDE, "amp": model.amp})
    config["database"] = [str(Path(path).resolve()) for path in databases]
    config["output_dir"] = str(output_dir)
    config["architecture"] = {"backbone": ("(S -> T causal) x group_layers -> step stream "
                                           "((step block -> step temporal causal) x step_layers, every frame)"),
                              "head": "linear", "c_range": model.c_range, "train_loss_frames": "all",
                              "eval_loss_frames": "last", "upstream_hops": UPSTREAM,
                              "temporal_window": WINDOW, "context_frames": model.context_frames,
                              "upstream_l1": UPSTREAM_L1}
    config["split_method"] = "whole_simulation_seed"
    config["collection_manifest"] = str(args.collection_manifest.resolve())
    config["collection_manifest_sha256"] = hashlib.sha256(args.collection_manifest.read_bytes()).hexdigest()
    manifest = {
        "started_at": datetime.now(HK_TIME).isoformat(), "config": config, "device": str(device),
        "torch_version": str(torch.__version__), "model_config": model_config,
        "parameters": sum(p.numel() for p in model.parameters()), "schema_id": trajectories[0].schema_id,
        "schema": schema, "loss": objective.configuration(), "calibration": calibration,
        "trajectories": [trajectory.manifest() for trajectory in trajectories],
        "splits": {name: dataset.segments for name, dataset in datasets.items()},
        "source_sha256": source_hashes(),
    }
    write_json(output_dir / "config.json", manifest)
    # 训练中的验证（早停 / 调 lr / 每 EVAL_INTERVAL 轮的完整评估）只取每 history_len 帧一个窗口、固定起点；
    # stride 1 时相邻窗口重叠 history_len−1 帧，几乎是重复计算。选定模型后的 val/test 评估每 FINAL_EVAL_STRIDE 帧一个窗口。
    datasets["validation"].set_window(args.history_len, 0)
    baseline_validation = evaluate(model, loaders["validation"], objective, device, trajectories, persistence=True)
    initial_validation = evaluate(model, loaders["validation"], objective, device, trajectories)
    best_loss, best_epoch = initial_validation["loss"], 0
    checkpoint_path = output_dir / "best.pt"

    def save_checkpoint(epoch, validation):
        torch.save({
            "epoch": epoch, "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "model_config": model_config,
            "schema_id": trajectories[0].schema_id, "schema": schema, "loss_config": objective.configuration(),
            "history_len": args.history_len, "sample_interval_minutes": trajectories[0].interval_minutes,
            "validation": validation, "source_sha256": manifest["source_sha256"], "config": config,
        }, checkpoint_path)

    save_checkpoint(0, initial_validation)
    history = [{"epoch": 0, "validation": initial_validation}]
    print(f"Initial validation={best_loss:.6f} (marginal prior); persistence WIP MAE="
          f"{baseline_validation['wip_mae_lots']:.3f}", flush=True)
    epochs_run = 0
    window_rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        datasets["train"].set_window(args.history_len, window_rng.randrange(args.history_len))
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        samples = 0
        epoch_started = time.perf_counter()
        for batch in loaders["train"]:
            tables, _ = to_device(batch, device)
            loss = train_one_batch(model, tables, optimizer, objective, GRAD_CLIP)
            loss_sum += loss.double() * len(tables[0])
            samples += len(tables[0])
        if not torch.isfinite(loss_sum):
            raise RuntimeError("Non-finite training loss")
        full_eval = epoch % EVAL_INTERVAL == 0
        validation = (evaluate(model, loaders["validation"], objective, device, trajectories) if full_eval
                      else evaluate_loss(model, loaders["validation"], objective, device))
        row = {"epoch": epoch, "train_loss": float(loss_sum / samples), "validation": validation,
               "seconds": time.perf_counter() - epoch_started, "lr": optimizer.param_groups[0]["lr"]}
        scheduler.step(validation["loss"])
        row["train_windows"] = len(datasets["train"])
        row["upstream_weights"] = model.upstream_weights().detach().cpu().tolist()
        history.append(row)
        epochs_run = epoch
        if validation["loss"] < best_loss:
            best_loss, best_epoch = validation["loss"], epoch
            save_checkpoint(epoch, validation)
        write_json(output_dir / "history.json", history)
        metric = (f" WIP MAE={validation['wip_mae_lots']:.3f} total WIP bias={validation['total_wip_bias_lots']:+.2f}"
                  if full_eval else "")
        print(f"Epoch {epoch:03d}: train={row['train_loss']:.6f} validation={validation['loss']:.6f}"
              f"{metric} lr={row['lr']:.2e} best_epoch={best_epoch} ({row['seconds']:.1f}s)", flush=True)
        if epoch - best_epoch >= args.patience:
            print("Early stopping", flush=True)
            break
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    for name in ("validation", "test"):                           # 最终评估
        datasets[name].set_window(FINAL_EVAL_STRIDE, 0)
    baseline_validation = evaluate(model, loaders["validation"], objective, device, trajectories, persistence=True)
    selected_validation = evaluate(model, loaders["validation"], objective, device, trajectories)
    selected_test = evaluate(model, loaders["test"], objective, device, trajectories)
    baseline_test = evaluate(model, loaders["test"], objective, device, trajectories, persistence=True)
    summary = {
        "completed_at": datetime.now(HK_TIME).isoformat(), "best_epoch": best_epoch, "epochs_run": epochs_run,
        "wall_seconds": time.perf_counter() - started, "checkpoint": str(checkpoint_path),
        "input_shape": {"step_counts": ["batch", args.history_len, *schema["step_counts"]["shape"]],
                        "group_features": ["batch", args.history_len, *schema["group_features"]["shape"]]},
        "output": "categorical: C change per column, per-boundary flows (step outflow, product release), per-step stage composition",
        "loss": objective.configuration(), "initial_validation": initial_validation,
        "selected_validation": selected_validation, "selected_test": selected_test,
        "persistence_validation": baseline_validation, "persistence_test": baseline_test,
        "limitations": [
            "Distribution metrics come from sampled next frames (rank PIT coverage, fair CRPS).",
            "Lots are conserved by construction (next = on hand + inflow - outflow); wanted flows are independent across boundaries given the history.",
            "Token v3 input: per group cell counts + idle/down + policy (M/B, busy, total not used); "
            "policy is an input. Persistence has no likelihood, only point metrics.",
            "Simulation seeds are held out by the collection manifest; no rollout evaluation is performed.",
        ],
    }
    write_json(output_dir / "summary.json", summary)
    print(f"Selected test loss={selected_test['loss']:.6f}; WIP MAE {selected_test['wip_mae_lots']:.3f} "
          f"vs persistence {baseline_test['wip_mae_lots']:.3f}", flush=True)
    print(f"Saved training artifacts: {output_dir}", flush=True)
    return summary


if __name__ == "__main__":
    main()
