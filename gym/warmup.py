"""生成 DES 存档：用 FIFO 从空厂预热 365 天，供 env.py 和 rl/ 的 DES 验证使用。只用标准库，推荐用 PyPy 跑。

用法：python -m gym.warmup <seed> [<seed> ...] [--output data/rl/states]
输出：<output>/fifo_<seed>_d365.pkl。仿真终点是第 1095 天，所以存档之后最多再跑 730 天。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import time

import fab.run_model as rm
from fab.engine import FabEngine
from fab.plugins import FabPlugin, PluginManager
from fabotron.data_collection.branching import StopAt, StopAtFork, save_checkpoint
from strategy.fifo import FIFORule

DAY = 1440.0
T0_DAY = 365.0  # 1 年预热，与 SMT2020 / AutoSched 一致
END_DAY = 365.0 + 730.0
STATES = Path(__file__).resolve().parents[1] / "data" / "rl" / "states"


def _cell() -> list[float]:
    # [完工数, CT 和(天), 准时数, 拖期和(天), 有交期的完工数]
    return [0, 0.0, 0, 0.0, 0]


class DailyRecorder(FabPlugin):
    """逐日：时间平均 WIP、按 lot 类型的完工统计、CQT 违规数；T0 之后另存每个 lot 的 CT。"""

    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self.wip = 0
        self.last = 0.0
        self.wip_area: list[float] = []
        self.done: list[dict[str, list[float]]] = []
        self.cqt: list[int] = []
        self.type_by_lot: dict[str, str] = {}
        self.ct_after_t0: dict[str, list[tuple[int, float]]] = defaultdict(list)

    def _day(self, d: int) -> None:
        while len(self.wip_area) <= d:
            self.wip_area.append(0.0)
            self.done.append(defaultdict(_cell))
            self.cqt.append(0)

    def _advance(self, now: float) -> None:
        t = self.last
        while t < now:
            d = int(t // DAY)
            b = min(now, (d + 1) * DAY)
            self._day(d)
            self.wip_area[d] += self.wip * (b - t)
            t = b
        self.last = max(self.last, now)

    def on_lot_released(self, current_time, lot) -> None:
        self._advance(current_time)
        self.wip += 1
        self.type_by_lot[lot.id] = lot.lot_type_id or "?"

    def on_lot_completed(self, current_time, lot) -> None:
        self._advance(current_time)
        self.wip -= 1
        kind = self.type_by_lot.pop(lot.id, lot.lot_type_id or "?")
        d = int(current_time // DAY)
        self._day(d)
        ct = (current_time - lot.release_time) / DAY
        cell = self.done[d][kind]
        cell[0] += 1
        cell[1] += ct
        if lot.due_time is not None:
            late = current_time - lot.due_time
            cell[2] += late <= 0
            cell[3] += max(0.0, late) / DAY
            cell[4] += 1
        if current_time >= self.t0:
            self.ct_after_t0[kind].append((d, round(ct, 4)))

    def on_cqt_violation(self, current_time, lot_id, target_step) -> None:
        d = int(current_time // DAY)
        self._day(d)
        self.cqt[d] += 1

    def series(self, end: float) -> dict[str, object]:
        self._advance(end)
        n = int(end // DAY)
        self._day(n - 1)
        return {
            "wip": [a / DAY for a in self.wip_area[:n]],
            "done": [dict(day) for day in self.done[:n]],
            "cqt": self.cqt[:n],
            "ct_after_t0": dict(self.ct_after_t0),
        }


def warm(seed: int, path: Path, *, t0_day: float = T0_DAY, end_day: float = END_DAY) -> None:
    base = rm.load_fab_model_from_sqlite(rm.DEFAULT_MODEL_DATABASE)
    model = replace(base, simulation=replace(base.simulation, end_time=end_day * DAY))
    recorder = DailyRecorder(t0_day * DAY)
    stopper = StopAt([t0_day * DAY])  # 必须排在插件最前面
    engine = FabEngine(model, order_seed=seed, plugin_manager=PluginManager([stopper, recorder]))
    started = time.perf_counter()
    try:
        engine.run(FIFORule())
    except StopAtFork:
        pass
    else:
        raise RuntimeError("仿真在 T0 之前就结束了")
    size = save_checkpoint(path, (engine, recorder))
    print("warm", seed, round(time.perf_counter() - started, 1), f"{size / 1e6:.0f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", type=int, nargs="+")
    parser.add_argument("--output", type=Path, default=STATES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        warm(seed, args.output / f"fifo_{seed}_d{T0_DAY:g}.pkl")


if __name__ == "__main__":
    main()
