"""每天的 KPI 统计插件：在制时间积分、拖期时间积分、完工、CQT。

对每个 lot 算"今天它在厂里待了多久、其中多久已经过了交期"，再全厂相加：
    在厂 = 离开时刻 - max(进厂, 今天开始)
    拖期 = max(0, 离开时刻 - max(交期, 进厂, 今天开始))
没完工的 lot，离开时刻 = 今天结束。除以一天，就是当天的平均 WIP 和平均"已过交期的在制 lot 数"；
后者逐日相加 = 所有 lot 的总拖期（lot·天）。

这里只统计，不算奖励；奖励公式在 reward.py，改公式不用动仿真。
"""

from __future__ import annotations

from fab.plugins.base import FabPlugin

DAY = 1440.0


class KpiPlugin(FabPlugin):
    def __init__(self, lots, start: float) -> None:
        """``lots``：接入时引擎里的 lot（存档中途接入）；``start``：第一天的开始时刻。"""

        self.lots = {lot.id: (lot.release_time, lot.due_time) for lot in lots if lot.end_time is None}
        self._open(start)

    def _open(self, start: float) -> None:
        self.start = start
        self.wip_area = 0.0
        self.late_area = 0.0
        self.cqt = 0
        self.released = 0
        self.done: dict[str, list[float]] = {}  # lot 类型 -> [完工数, CT 之和(天), 准时数]

    def _add(self, entered: float, due: float | None, end: float) -> None:
        begin = max(entered, self.start)
        self.wip_area += end - begin
        if due is not None:
            self.late_area += max(0.0, end - max(due, begin))

    def on_lot_released(self, current_time, lot) -> None:
        self.lots[lot.id] = (current_time, lot.due_time)
        self.released += 1

    def on_lot_completed(self, current_time, lot) -> None:
        entered, due = self.lots.pop(lot.id)
        self._add(entered, due, current_time)
        cell = self.done.setdefault(lot.lot_type_id or "?", [0, 0.0, 0])
        cell[0] += 1
        cell[1] += (current_time - entered) / DAY
        cell[2] += due is None or current_time <= due

    def on_cqt_violation(self, current_time, lot_id, target_step) -> None:
        self.cqt += 1

    def close(self, end: float) -> dict[str, object]:
        """结算到 ``end`` 为止的这一天，并开始新的一天。"""

        for entered, due in self.lots.values():
            self._add(entered, due, end)
        length = end - self.start
        stats = {
            "wip": self.wip_area / length,
            "late": self.late_area / length,
            "released": self.released,
            "done": self.done,
            "cqt": self.cqt,
        }
        self._open(end)
        return stats
