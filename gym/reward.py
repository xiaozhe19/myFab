"""奖励公式：把一天的 KPI（kpi.py 统计）变成一个分数，越大越好。

    r = -[(平均 WIP - WIP_REF) + late_weight × 平均已过交期的在制 lot 数] / WIP_REF

减去 WIP_REF 只是平移，每局长度固定，不影响哪个策略更好；好处是奖励在 0 附近，便于训练。
"""

from __future__ import annotations

WIP_REF = 2262.0  # 全厂 FIFO_SA 在 [425, 485) 天的平均 WIP（4 个种子）


def daily_reward(kpi: dict, late_weight: float) -> float:
    return -((kpi["wip"] - WIP_REF) + late_weight * kpi["late"]) / WIP_REF
