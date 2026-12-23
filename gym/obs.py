"""状态编码（在仿真进程里跑，只用标准库）。

- frame：一帧 Fabotron token（工步表 + 组表），编码参数与 v4 采集计划相同，Fabotron 可以直接读；
- slack：每组 lot 按关键比 CR 分桶的个数。CR = (交期 - 现在) / 剩余名义加工时间，第 0 桶 (CR < 0) = 已经迟到。
  token 里没有交期，所以单独给。
"""

from __future__ import annotations

from bisect import bisect_right
from types import SimpleNamespace

from fab.plugins.tokenizer_core import TokenizerConfig, ToolGroupTokenizer, current_status_forecast
from fabotron.data_collection.policy_control import VOCAB

# FIFO 稳态（d365）下 CR 的 5% / 50% / 95% 分位约为 1.9 / 2.2 / 4.4，桶在 2 附近切得细一些。
CR_EDGES = (0.0, 1.2, 1.8, 2.0, 2.2, 2.5, 4.0)
_FIFO_SA = tuple(float(rule == "FIFO_SA") for rule in VOCAB)


class ObsEncoder:
    def __init__(self, model) -> None:
        self.tokenizer = ToolGroupTokenizer(model, TokenizerConfig(
            processing_edges_minutes=(30, 60, 120), downtime_ratio_edges=(.05, .10, .20),
            dispatch_rules=VOCAB, horizon_minutes=360, wip_scale=100, queue_scale=100))
        self.group_ids = self.tokenizer.group_ids

    def frame(self, engine, now: float) -> dict[str, str]:
        """``now`` 时刻的 token（压缩文本）。策略槽 = 引擎当前装着的权重，即下一个窗口会执行的策略。

        引擎的时钟已指向下一个事件，但状态仍是 ``now`` 时刻的，所以用一个改了时间的只读视图。
        """

        view = SimpleNamespace(
            current_time=now, model=engine.model, lots=engine.lots, tool_states=engine.tool_states,
            _active=engine._active, _paused=engine._paused, _pending_batches=engine._pending_batches,
            _ready_group_by_lot=engine._ready_group_by_lot)
        weights = engine._strategy.weights_at(now)
        policy = {g: (0.0, *weights[g]) if g in weights else _FIFO_SA for g in self.group_ids}
        config = self.tokenizer.config
        return self.tokenizer.encode(view, dispatch_policy=policy, forecast=current_status_forecast(
            view, horizon_minutes=config.horizon_minutes, ratio_edges=config.downtime_ratio_edges)).packed()

    def slack(self, engine, now: float) -> list[list[int]]:
        table = {g: [0] * (len(CR_EDGES) + 1) for g in self.group_ids}
        remaining_work = engine._strategy.remaining_work
        for lot in engine.lots:
            if lot.end_time is not None or lot.due_time is None:
                continue
            # 没完工的 lot 至少还有当前这一步；下限只防名义工时为 0 的工步。
            ratio = (lot.due_time - now) / max(remaining_work(lot), 1.0)
            table[lot.current_step.tool_group_id][bisect_right(CR_EDGES, ratio)] += 1
        return [table[g] for g in self.group_ids]
