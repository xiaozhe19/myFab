"""Gymnasium 环境外壳（CPython）。仿真在 PyPy 子进程里跑，这里只负责通信、动作检查和观测打包。

一步 = 一天。奖励公式在 reward.py。

动作：
    gate    [106]     1 = 这个组今天换规则，0 = 用 FIFO_SA（该组的 weights 被忽略）
    weights [106, 6]  FIFO / EDD / CR / SPT / SRPT / SETUP 的权重，非负，只看相对大小
观测：
    steps [16, 926, 7]、group [16, 106, 19]  最近 16 帧 Fabotron token，每 6 小时一帧，最后一帧 = 现在
    slack [106, 8]                           每组 lot 按关键比 CR 分桶的个数，第 0 桶 = 已经迟到
token 的策略槽 = "这一帧之后 6 小时执行的策略"。最后一帧的策略正是今天要决定的，所以先放昨天的策略；
动作定下后环境会把它改成今天的，历史里的策略槽因此始终与 Fabotron 训练数据的含义一致。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import gymnasium
from gymnasium import spaces
import numpy as np

from fabotron.token_view import decode_snapshot
from gym.reward import daily_reward
from strategy.mixed import RULES

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "data" / "rl" / "states"
LOCAL_PYPY = ROOT / "tmp" / "pypy3.12-v8.0.1-win64" / "pypy3.exe"
HISTORY = 16  # Fabotron v4 训练用的历史帧数


def default_python() -> str:
    """仿真用的解释器：环境变量 MYFAB_PYPY > 项目内的 PyPy > 当前 Python（结果相同，只是慢）。"""

    return os.environ.get("MYFAB_PYPY") or str(LOCAL_PYPY if LOCAL_PYPY.exists() else sys.executable)


class FabEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(self, checkpoints=None, *, episode_days: int = 120, late_weight: float = 1.0,
                 history_days: int = 4, python: str | None = None) -> None:
        """``checkpoints``：存档路径列表，默认 data/rl/states 下全部。训练和评估应传不同的存档。

        ``history_days``：agent 接手前先用 FIFO_SA 跑几天，攒够 16 帧历史（4 天）。更短时用最早一帧补齐，
        只用于和从第 365 天就切换策略的旧实验逐位对比。
        """

        self.checkpoints = [str(Path(p).resolve()) for p in (checkpoints or sorted(STATES.glob("*.pkl")))]
        if not self.checkpoints:
            raise FileNotFoundError(f"{STATES} 下没有存档")
        self.episode_days = int(episode_days)
        self.history_days = int(history_days)
        self.late_weight = float(late_weight)
        self._python = python or default_python()
        self._process = None
        self._day = None  # None = 还没 reset

        self._call(op="reset", checkpoint=self.checkpoints[0], tag=None, history_days=0)
        spec = self._call(op="spec")
        self.schema = spec["schema"]
        self.group_ids = tuple(self.schema["group_ids"])
        self._policy = slice(*self.schema["group_features"]["slices"]["policy"])
        n = len(self.group_ids)
        self.action_space = spaces.Dict({
            "gate": spaces.MultiBinary(n),
            "weights": spaces.Box(0, 1, (n, len(RULES)), np.float32),
        })
        self.observation_space = spaces.Dict({
            "steps": spaces.Box(0, np.inf, (HISTORY, *self.schema["step_counts"]["shape"]), np.float32),
            "group": spaces.Box(0, np.inf, (HISTORY, *self.schema["group_features"]["shape"]), np.float32),
            "slack": spaces.Box(0, np.inf, (n, spec["slack_buckets"]), np.float32),
        })

    # ------------------------------------------------------------ gymnasium 接口

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """默认由 ``seed`` 决定存档和随机流。

        比较策略时用同一个 seed（或同样的 options），各策略就面对同一套随机数（CRN）。
        ``options={"checkpoint": 序号, "tag": 字符串或 None}`` 可直接指定；tag=None 沿用存档原来的随机流。
        """

        super().reset(seed=seed)
        episode = int(self.np_random.integers(2**31))
        options = options or {}
        checkpoint = self.checkpoints[options.get("checkpoint", episode % len(self.checkpoints))]
        tag = options.get("tag", f"rl{episode}")
        reply = self._call(op="reset", checkpoint=checkpoint, tag=tag, history_days=self.history_days)
        self._day = 0
        frames = self._decode(reply["frames"])
        self._frames = ([frames[0]] * HISTORY + frames)[-HISTORY:]
        return self._obs(reply), {"checkpoint": checkpoint, "tag": tag}

    def step(self, action):
        if self._day is None or self._day >= self.episode_days:
            raise RuntimeError("先调用 reset()")
        gate, weights, policy = self._check_action(action)
        chosen = {self.group_ids[g]: dict(zip(RULES, weights[g].tolist())) for g in np.flatnonzero(gate)}
        reply = self._call(op="step", weights=chosen)
        steps, group = self._frames[-1]
        group = group.copy()
        group[:, self._policy] = policy  # 决策那一刻的帧：策略槽换成今天实际执行的
        self._frames = [*self._frames[:-1], (steps, group), *self._decode(reply["frames"])][-HISTORY:]
        self._day += 1
        reward = daily_reward(reply["kpi"], self.late_weight)
        # 工厂没有"终点"：到天数只是我们不看了，所以是 truncated，不是 terminated。
        return self._obs(reply), reward, False, self._day >= self.episode_days, {"kpi": reply["kpi"]}

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            process.stdin.close()  # 子进程读到 EOF 就退出
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()

    # ------------------------------------------------------------ 内部

    def _check_action(self, action):
        """返回 gate、weights（float64，原值）和对应的策略槽 [106, 7]。"""

        n = len(self.group_ids)
        gate = np.asarray(action["gate"])
        weights = np.asarray(action["weights"], dtype=np.float64)
        if gate.shape != (n,) or weights.shape != (n, len(RULES)):
            raise ValueError(f"动作形状必须是 gate {(n,)}、weights {(n, len(RULES))}，收到 {gate.shape}、{weights.shape}")
        if not np.isin(gate, (0, 1)).all():
            raise ValueError("gate 只能是 0 或 1")
        on = gate == 1
        used = weights[on]
        if not np.isfinite(used).all() or (used < 0).any() or (used.sum(1) <= 0).any():
            raise ValueError("换规则的组，权重必须非负且不全为 0")
        policy = np.zeros((n, 1 + len(RULES)), np.float32)
        policy[~on, 0] = 1
        policy[on, 1:] = used / used.sum(1, keepdims=True)
        return gate, weights, policy

    def _decode(self, packed: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(steps.astype(np.float32), group)
                for steps, group in (decode_snapshot(frame, self.schema) for frame in packed)]

    def _obs(self, reply: dict) -> dict[str, np.ndarray]:
        return {
            "steps": np.stack([steps for steps, _ in self._frames]),
            "group": np.stack([group for _, group in self._frames]),
            "slack": np.asarray(reply["slack"], dtype=np.float32),
        }

    def _call(self, **request) -> dict:
        if self._process is None:
            environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            environment.setdefault("PYPY_GC_NURSERY", "32MB")
            self._process = subprocess.Popen(
                [self._python, "-B", "-m", "gym.worker"], cwd=ROOT, env=environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self._process.stdin.write(json.dumps(request) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError(f"仿真子进程意外退出（退出码 {self._process.wait()}），错误见上方输出")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError("仿真子进程报错：\n" + reply["error"])
        return reply
