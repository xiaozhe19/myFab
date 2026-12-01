"""Fabotron：输入 Token v3（每个设备组一个 token），输出下一帧的分布（按过线流量建模，全厂 lot 守恒）。

Token v3（``TokenLayout.group_tokens``）：组 g = [本组各工步 × 各阶段的 lot 个数 | 空闲, 停机 | 策略]。
W、Q、忙台数可由它算出，工步归属 / 路线 / 总台数是静态的，都不进 token。

这个文件只负责组装：

    backbone.py  主干：Token -> 每帧每组 H、每帧每道工步 Z
    heads.py     头：H、Z -> C / 流量 / 阶段的概率表（teacher forcing 用真实条件）
    sampling.py  抽样：概率表 -> 一份下一帧（lot 守恒）

时间 attention 是因果滑动窗口（每帧看自己 + 前 7 帧），所以每一帧都可以预测下一帧：
训练时 ``forward(..., all_frames=True)`` 对每帧都给 logits（目标用 ``frame_targets``）；
评估和 ``sample`` 只用最后一帧。

多步推理用 KV cache（每步只算新的一帧；不偷看未来规则的完整滚动见 fabotron/rollout.py）：

    h, z, cache = model.prefill(x_counts, x_features)          # 真实历史，至少 context_frames − 1 帧
    for _ in range(horizon):
        drawn = model.sample_next(h, z, 当前帧工步表, 当前帧 C)
        h, z, cache = model.step(下一帧工步表, 下一帧组表, cache)

C 的范围 R 和流量先验由训练集决定，所以先 ``TargetCoder.calibrate``，再用它构造模型：

    coder = TargetCoder(TokenLayout(schema)); coder.calibrate(train_set)
    model = Fabotron(schema, coder, ...); model.init_from_coder()
"""

import torch
from torch import nn

from fabotron.layout import TargetCoder, TokenLayout
from fabotron.model.backbone import FabotronBackbone
from fabotron.model.heads import FabotronHeads
from fabotron.model.sampling import sample_next
from fabotron.model.temporal_attention import WINDOW


class Fabotron(nn.Module):
    def __init__(self, schema, coder, d_model=64, ff_mult=4, dropout=0.1, group_layers=1, step_layers=1,
                 step_temporal=False, heads=1):
        super().__init__()
        if not bool(coder.calibrated):
            raise ValueError("calibrate the TargetCoder before building the model (C range comes from data)")
        self.coder, self.layout = coder, coder.layout
        # 先主干后头：参数的创建顺序（随机初始化）和注册顺序都与拆分前一致
        self.backbone = FabotronBackbone(self.layout, d_model, ff_mult=ff_mult, dropout=dropout,
                                         group_layers=group_layers, step_layers=step_layers,
                                         step_temporal=step_temporal, heads=heads)
        self.heads = FabotronHeads(coder, d_model)
        # 流量修正只用于抽样，不进 state_dict：旧 checkpoint 照常加载，训练和 loss 不受影响
        # 新建的模型（训练）还没有校准值，为 0；加载 checkpoint 时必须明确给出
        self.schema = schema
        self.register_buffer("flow_tilt", torch.zeros(self.layout.steps), persistent=False)

    @property
    def amp(self):
        """主干是否用 bf16 autocast。"""
        return self.backbone.amp

    @amp.setter
    def amp(self, value):
        self.backbone.amp = bool(value)

    @property
    def c_range(self):
        return self.heads.c_range

    def init_from_coder(self):
        """头的权重置零、偏置 = 训练集先验：初始输出就是边际分布。"""
        if not bool(self.coder.calibrated):
            raise ValueError("calibrate the TargetCoder first")
        self.heads.init_from_coder(self.coder)

    # ---------- teacher forcing ----------
    def frame_targets(self, x_counts, x_features, y_counts, y_features):
        """每帧预测下一帧的目标：历史 + 下一帧拼成 T+1 帧，(第 t 帧, 第 t+1 帧) 两两配对，按 [B×T] 摊平。

        顺序与 ``forward(..., all_frames=True)`` 的输出一致（第 b 个样本第 t 帧在 b×T + t）。
        """
        counts = torch.cat([x_counts, y_counts.unsqueeze(1)], 1)
        features = torch.cat([x_features, y_features.unsqueeze(1)], 1)
        before = lambda x: x[:, :-1].flatten(0, 1).unsqueeze(1)
        after = lambda x: x[:, 1:].flatten(0, 1)
        return self.coder.targets(before(counts), before(features), after(counts), after(features))

    def forward(self, x_counts, x_features, targets, all_frames=False, encoded=None):
        """Teacher forcing：条件都用 targets 里的真实值。返回各头的 logits。

        all_frames=False：只预测最后一帧之后那一帧，targets = ``coder.targets(...)``；
        all_frames=True：每帧都预测下一帧，targets = ``frame_targets(...)``。
        encoded：已经算好的 ``backbone(...)`` 输出 (H, Z)，给了就不再算主干（评估时和抽样共用）。
        """
        h, z = self.backbone(x_counts, x_features, all_frames) if encoded is None else encoded
        return self.heads(h, z, targets)

    # ---------- 抽样 ----------
    def set_flow_tilt(self, delta):
        """流量修正系数 {组名: δ}，抽样时 logits += δ × 想走的数（δ > 0 多走）；None = 不修正。

        δ 由训练轨迹的长程闭环偏差校准而来，是某个 checkpoint 专用的，换模型要重新校准。
        """
        groups = self.schema["group_ids"]
        if delta is None:
            delta = dict.fromkeys(groups, 0.0)
        if set(delta) != set(groups):
            raise ValueError("flow tilt must cover exactly the model's tool groups")
        by_group = torch.tensor([float(delta[g]) for g in groups], device=self.layout.step_group.device)
        self.flow_tilt = by_group[self.layout.step_group]

    @torch.no_grad()
    def sample(self, x_counts, x_features, generator=None):
        """抽一份下一帧（整数工步表 + 组级 W、Q、C）。"""
        h, z = self.backbone(x_counts, x_features)
        return sample_next(self.heads, h, z, x_counts[:, -1].float(), self.layout.equipment(x_features[:, -1]),
                           self.flow_tilt, generator)

    @torch.no_grad()
    def sample_many(self, x_counts, x_features, samples=8, generator=None, encoded=None):
        """同一历史抽 samples 份下一帧（主干只算一次）。返回 w1、q1 [N,B,G]，c1 [N,B,G,列数]。

        encoded：已经算好的 ``backbone(x_counts, x_features)`` 输出 (H, Z)，给了就不再算主干。
        """
        h, z = self.backbone(x_counts, x_features) if encoded is None else encoded
        steps0, c0 = x_counts[:, -1].float(), self.layout.equipment(x_features[:, -1])
        drawn = [sample_next(self.heads, h, z, steps0, c0, self.flow_tilt, generator) for _ in range(samples)]
        return {key: torch.stack([d[key] for d in drawn]) for key in ("w1", "q1", "c1")}

    # ---------- 多步推理：KV cache ----------
    @property
    def context_frames(self):
        """最新帧间接看到的帧数；prefill 至少给 context_frames − 1 帧真实历史。"""
        return self.backbone.context_frames

    @torch.no_grad()
    def prefill(self, x_counts, x_features):
        """真实历史 -> 最后一帧的 (H, Z) 和缓存（见 FabotronBackbone.prefill）。"""
        return self.backbone.prefill(x_counts, x_features)

    @torch.no_grad()
    def step(self, counts, features, cache):
        """新的一帧 counts [B,S,K]、features [B,G,F] -> 这一帧的 (H, Z) 和新缓存。"""
        return self.backbone.step(counts, features, cache)

    @torch.no_grad()
    def sample_next(self, h, z, steps0, c0, generator=None):
        """从某一帧的 (H, Z) 抽一份下一帧；steps0 [B,S,K] 是这一帧的工步表，c0 = layout.equipment(这一帧组表)。"""
        return sample_next(self.heads, h, z, steps0, c0, self.flow_tilt, generator)

    def upstream_weights(self):
        return self.backbone.upstream_weights()

    @classmethod
    def from_checkpoint(cls, checkpoint, flow_tilt):
        """从 train.py 保存的 checkpoint 重建：先按保存的统计量建 coder，再建模型。

        flow_tilt：必填，这个 checkpoint 校准好的 {组名: δ}；明确不修正（例如校准时）才传 None。
        """
        state = checkpoint["model_state"]
        if not any(key.startswith("backbone.") for key in state):
            raise ValueError("Checkpoint predates the backbone/heads split; load it with the code from its training commit")
        window = checkpoint.get("config", {}).get("architecture", {}).get("temporal_window")
        if window != WINDOW:
            raise ValueError(f"Checkpoint was trained with temporal window {window} (current code: sliding window "
                             f"{WINDOW}); load it with the code from its training commit")
        if "backbone.route_bias" in state:
            raise ValueError("Checkpoint was trained with route_bias (removed); load it with the code from its training commit")
        coder = TargetCoder(TokenLayout(checkpoint["schema"]))
        coder.load_state_dict({key[len("coder."):]: value for key, value in state.items() if key.startswith("coder.")})
        model = cls(checkpoint["schema"], coder, **checkpoint["model_config"])
        model.load_state_dict(state)
        model.set_flow_tilt(flow_tilt)
        return model
