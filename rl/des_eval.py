"""DES paired validation. From the repo root run python -m rl.des_eval OUT STATES PYPY."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import threading

import numpy as np
import torch

from fabotron.token_view import decode_snapshot
from gym.fabotron_env import load_model, encode
from rl.evaluate import HOLD_DAYS, TABLE_B
from rl.policy import Fixed16Actor


def request(worker, **msg):
    worker.stdin.write(json.dumps(msg) + "\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError("DES exited unexpectedly")
    data = json.loads(line)
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


@torch.inference_mode()
def choose(history, model, actor):
    counts, groups = (torch.tensor(np.stack(x), dtype=torch.float32)[None] for x in zip(*history))
    h = encode(model, counts, groups)
    if h.shape != (1, 106, 128):
        raise ValueError(h.shape)
    mask, weights = actor.best(h)
    names = model.schema["group_ids"]
    rules = model.schema["dispatch_rules"][1:]
    action = {names[g]: dict(zip(rules, weights[0, g].tolist())) for g in mask[0].nonzero().flatten().tolist()}
    if len(action) != 16 or not torch.isfinite(weights).all():
        raise ValueError("invalid V3 action")
    return action


def run(args, checkpoint, mode, model, actor, lock, policy=None):
    name = f"{mode}_{checkpoint.stem}"
    with subprocess.Popen([args.pypy, "-B", "-m", "gym.worker"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding="utf-8") as worker:
        try:
            reset = request(worker, op="reset", checkpoint=str(checkpoint), tag=None, history_days=4)
            schema = request(worker, op="spec")["schema"]
            for k in ("group_ids", "steps", "dispatch_rules"):
                if schema[k] != model.schema[k]:
                    raise ValueError(f"schema mismatch {k}")
            history = deque((decode_snapshot(f, schema) for f in reset["frames"]), maxlen=16)
            initial = hashlib.sha256(json.dumps(reset["frames"], sort_keys=True).encode()).hexdigest()
            products = np.array([row[0] for row in schema["steps"]])
            slot = slice(*schema["group_features"]["slices"]["policy"])
            days, actions = [], []
            for day in range(args.days):
                if day % HOLD_DAYS == 0:
                    with lock:
                        if policy is not None:
                            table = policy(history)
                        else:
                            table = choose(history, model, actor) if mode == "V3" else (TABLE_B if mode == "B" else {})
                    actions.append(table)
                    expected = np.zeros((106, 7))
                    for g, group in enumerate(schema["group_ids"]):
                        if group in table:
                            expected[g, 1:] = [table[group][r] for r in schema["dispatch_rules"][1:]]
                            expected[g] /= expected[g].sum()
                        else:
                            expected[g, 0] = 1
                    print(name, day, len(table), flush=True)
                reply = request(worker, op="step", weights=table)
                frames = [decode_snapshot(f, schema) for f in reply["frames"]]
                for _, group in frames:
                    np.testing.assert_allclose(group[:, slot], expected, atol=1e-6)
                # Ten days between decisions replace the full four-day input window.
                history.extend(frames)
                by_step = np.stack([s for s, _ in frames]).sum(-1).mean(0)
                days.append(dict(reply["kpi"], wip_6h={p: float(by_step[products == p].sum())
                                                       for p in np.unique(products)}))
                if day + 1 in (120, 365, args.days):
                    result = dict(mode=mode, checkpoint=checkpoint.name, initial=initial, days=days, actions=actions)
                    temp = args.out / (name + ".tmp")
                    temp.write_text(json.dumps(result), encoding="utf-8")
                    temp.replace(args.out / (name + ".json"))
            return initial
        finally:
            worker.stdin.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("pypy")
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--run", type=Path, default=Path("data/rl/runs/ppo_v3_2m"), help="rl.train output directory")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_model(device="cpu")
    ckpt = torch.load(args.run / "last.pt", map_location="cpu", weights_only=True)
    if not ckpt["args"].get("v3"):
        raise ValueError("--run must be trained with --v3")
    actor = Fixed16Actor().eval()
    actor.load_state_dict(ckpt["actor"])
    files = sorted(args.states.glob("fifo_*_d365.pkl"))
    if not files:
        raise FileNotFoundError(args.states)
    args.out.mkdir(parents=True, exist_ok=False)
    lock = threading.Lock()
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [[pool.submit(run, args, f, m, model, actor, lock) for m in ("V3", "A", "B")]
                for f in (files[:1] if args.smoke else files)]
        for triplet in jobs:
            if len({j.result() for j in triplet}) != 1:
                raise RuntimeError("start frames differ")
    print("DES_DONE", flush=True)


if __name__ == "__main__":
    main()

