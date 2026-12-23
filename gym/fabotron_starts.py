"""从 v4 轨迹里抽 Fabotron 环境的起点：每个起点 = 连续 16 帧真实历史。

训练起点只来自 train 轨迹，训练途中的评估起点只来自 validation 轨迹（种子不同）；test 不用。
每条轨迹等分成几段、每段随机抽一个。
用法：python -m gym.fabotron_starts          -> data/rl/fabotron_starts.npz、fabotron_starts_validation.npz
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from fabotron.token_view import decode_snapshot

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "result" / "branches_v4_modes"
OUTPUT = ROOT / "data" / "rl"
HISTORY = 16
PLAN = {"train": ("fabotron_starts.npz", 4), "validation": ("fabotron_starts_validation.npz", 2)}  # 文件、每条轨迹抽几个


def read_starts(task):
    """一条轨迹 -> (工步表 [n,16,926,7] int16, 组表 [n,16,106,19] float32, 各起点最后一帧的时间)。"""

    database, seed, count = task
    with closing(sqlite3.connect(Path(database).as_uri() + "?mode=ro", uri=True)) as connection:
        def rows(kind):
            return connection.execute("""SELECT payload_json FROM plugin_records WHERE run_id=1 AND
                plugin_name='tokenizer' AND record_type=? ORDER BY event_time, record_id""", (kind,)).fetchall()
        schema = json.loads(rows("schema")[0][0])["tokenizer_schema"]
        snapshots = [row[0] for row in rows("snapshot")]
    bounds = np.linspace(0, len(snapshots) - HISTORY + 1, count + 1).astype(int)
    rng = np.random.default_rng(seed)
    steps, group, times = [], [], []
    for low, high in zip(bounds, bounds[1:]):
        first = int(rng.integers(low, high))
        window = [json.loads(raw) for raw in snapshots[first:first + HISTORY]]
        gaps = np.diff([frame["time"] for frame in window])
        if not np.allclose(gaps, 360):
            raise ValueError(f"{database}: 快照不是每 6 小时一帧")
        tables = [decode_snapshot(frame, schema) for frame in window]
        steps.append(np.stack([s for s, _ in tables]).astype(np.int16))
        group.append(np.stack([g for _, g in tables]).astype(np.float32))
        times.append(window[-1]["time"])
    return np.stack(steps), np.stack(group), times, json.dumps(schema, sort_keys=True)


def build(split: str) -> None:
    name, count = PLAN[split]
    jobs = [job for job in json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["jobs"]
            if job["split"] == split and job["status"] == "complete"]
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(read_starts, [(str(DATA / job["database"]), i, count) for i, job in enumerate(jobs)],
                              chunksize=8))
    if len({part[3] for part in parts}) != 1:
        raise ValueError("各轨迹的 schema 不一致")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT / name, steps=np.concatenate([p[0] for p in parts]), group=np.concatenate([p[1] for p in parts]),
        time=np.concatenate([p[2] for p in parts]), job=np.repeat([job["id"] for job in jobs], count),
        schema=parts[0][3])
    print(f"{split}: {len(jobs)} 条轨迹 -> {len(jobs) * count} 个起点：{OUTPUT / name}")


if __name__ == "__main__":
    for split in PLAN:
        build(split)
