"""仿真核心：从存档开一局、装上动作跑一天。只用标准库，PyPy / CPython 都能跑，不改引擎。

动作：{组名: {规则: 权重}}，只列要换规则的组；没列出的组用 FIFO_SA。权重只看相对大小（MixedRule 会归一化）。
空字典 = 全厂 FIFO_SA。
"""

from __future__ import annotations

import sys
from pathlib import Path

from experiments.rule_comparison_d365_20261204 import run_one
from fab.plugins import PluginManager
from fabotron.data_collection.branching import StopAt, StopAtFork, load_checkpoint, reseed_branch
from gym.kpi import DAY, KpiPlugin
from gym.obs import ObsEncoder
from strategy.mixed import MixedRule

FRAMES_PER_DAY = 4  # 每 6 小时一帧，与 Fabotron 的采样间隔相同

# d365 存档是 `python -m ...run_one warm` 写的，pickle 里把这两个名字记在 __main__ 下。
for _name in ("DailyRecorder", "_cell"):
    if not hasattr(sys.modules["__main__"], _name):
        setattr(sys.modules["__main__"], _name, getattr(run_one, _name))


class FabSim:
    def __init__(self) -> None:
        self.engine = None

    def reset(self, checkpoint: str, tag: str | None, history_days: int) -> dict[str, object]:
        """读存档，用 FIFO_SA 跑 ``history_days`` 天攒历史帧，然后交给 agent。

        ``tag``：换成由它决定的随机流；None = 沿用存档原来的随机流。
        同一个 (checkpoint, tag, history_days) 下，不同策略面对相同的投料、故障和加工时长（CRN）。
        """

        engine, self.recorder = load_checkpoint(Path(checkpoint))
        self.engine = engine
        if tag is not None:
            reseed_branch(engine, tag)
        self._use_mixed_rule()

        self.now = engine.current_time // DAY * DAY  # 存档停在第 365 天整、之后的事件都没结算
        plugins = engine._plugin_manager.plugins
        self.stopper = plugins[0]
        if not isinstance(self.stopper, StopAt):
            raise RuntimeError("存档的第一个插件必须是 StopAt")
        self.kpi = KpiPlugin(engine.lots, self.now)
        engine._plugin_manager = PluginManager([*plugins, self.kpi])
        self.encoder = ObsEncoder(engine.model)

        frames = [self.encoder.frame(engine, self.now)]
        for _ in range(history_days):
            frames += self._run_day()
        return {"frames": frames, "slack": self.encoder.slack(engine, self.now)}

    def _use_mixed_rule(self) -> None:
        """把存档里的 FIFO 策略原地换成 MixedRule，保留运行状态；没有权重的组 = FIFO_SA。"""

        strategy = self.engine._strategy
        strategy.__class__ = MixedRule
        strategy.setup_aware_ranking = True
        strategy.name = "MIXED"
        strategy._weights = None
        strategy._scores = {}
        strategy.set_schedule(None)
        # 只是缓存。_expected_setup_cache 的键含 id(step)，读档后对象 id 全变了，必须清。
        strategy._idle_groups.clear()
        strategy._expected_setup_cache.clear()

    def _run_day(self) -> list[dict[str, str]]:
        """按当前装着的权重跑一天，返回途中的 4 帧；这一天的 KPI 放在 self.day_kpi。"""

        frames = []
        for _ in range(FRAMES_PER_DAY):
            end = self.now + DAY / FRAMES_PER_DAY
            self.stopper.set([end])
            try:
                self.engine.advance()
            except StopAtFork:
                pass
            else:
                raise RuntimeError("仿真在这一天结束前就停了：超出了存档的仿真终点")
            self.now = end
            frames.append(self.encoder.frame(self.engine, end))
        self.day_kpi = self.kpi.close(self.now)
        return frames

    def step(self, weights: dict[str, dict[str, float]]) -> dict[str, object]:
        """装上动作，跑一天。"""

        self.engine._strategy.set_schedule([{"start_day": 0, "weights": weights}])
        frames = self._run_day()
        return {"frames": frames, "slack": self.encoder.slack(self.engine, self.now), "kpi": self.day_kpi}
