"""Fabotron：输入 Token v3（每个设备组一个 token），输出下一帧的分布（按过线流量建模，全厂 lot 守恒）。

Token v3（``TokenLayout.group_tokens``）：组 g = [本组各工步 × 各阶段的 lot 个数 | 空闲, 停机 | 策略]。
W、Q、忙台数可由它算出，工步归属 / 路线 / 总台数是静态的，都不进 token。

这个文件只负责组装：

    backbone.py  主干：Token -> 每帧每组 H、每帧每道工步 Z
    heads.py     头：H、Z -> C / 流量 / 阶段的概率表（teacher forcing 用真实条件）
    sampling.py  抽样：概率表 -> 一份下一帧（lot 守恒）

时间 attention 有因果 mask，第 t 帧的输出只看第 0..t 帧，所以每一帧都可以预测下一帧：
训练时 ``forward(..., all_frames=True)`` 对每帧都给 logits（目标用 ``frame_targets``）；
评估和 ``sample`` 只用最后一帧（与"8 帧历史预测下一帧"同口径）。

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


class Fabotron(nn.Module):
    def __init__(self, schema, coder, d_model=64, ff_mult=4, dropout=0.1, group_layers=1, step_layers=1,
                 step_temporal=False, route_bias=None):
        super().__init__()
        if not bool(coder.calibrated):
            raise ValueError("calibrate the TargetCoder before building the model (C range comes from data)")
        self.coder, self.layout = coder, coder.layout
        # 先主干后头：参数的创建顺序（随机初始化）和注册顺序都与拆分前一致
        self.backbone = FabotronBackbone(self.layout, d_model, ff_mult=ff_mult, dropout=dropout,
                                         group_layers=group_layers, step_layers=step_layers,
                                         step_temporal=step_temporal, route_bias=route_bias)
        self.heads = FabotronHeads(coder, d_model)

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
    @torch.no_grad()
    def sample(self, x_counts, x_features, generator=None):
        """抽一份下一帧（整数工步表 + 组级 W、Q、C）。"""
        h, z = self.backbone(x_counts, x_features)
        return sample_next(self.heads, h, z, x_counts[:, -1].float(), self.layout.equipment(x_features[:, -1]),
                           generator)

    @torch.no_grad()
    def sample_many(self, x_counts, x_features, samples=8, generator=None, encoded=None):
        """同一历史抽 samples 份下一帧（主干只算一次）。返回 w1、q1 [N,B,G]，c1 [N,B,G,列数]。

        encoded：已经算好的 ``backbone(x_counts, x_features)`` 输出 (H, Z)，给了就不再算主干。
        """
        h, z = self.backbone(x_counts, x_features) if encoded is None else encoded
        steps0, c0 = x_counts[:, -1].float(), self.layout.equipment(x_features[:, -1])
        drawn = [sample_next(self.heads, h, z, steps0, c0, generator) for _ in range(samples)]
        return {key: torch.stack([d[key] for d in drawn]) for key in ("w1", "q1", "c1")}

    def upstream_weights(self):
        return self.backbone.upstream_weights()

    @classmethod
    def from_checkpoint(cls, checkpoint, route_bias=None):
        """从 train.py 保存的 checkpoint 重建：先按保存的统计量建 coder，再建模型。"""
        state = checkpoint["model_state"]
        if not any(key.startswith("backbone.") for key in state):
            raise ValueError("Checkpoint predates the backbone/heads split; load it with the code from its training commit")
        coder = TargetCoder(TokenLayout(checkpoint["schema"]))
        coder.load_state_dict({key[len("coder."):]: value for key, value in state.items() if key.startswith("coder.")})
        if route_bias is None:
            route_bias = state.get("backbone.route_bias")
        model = cls(checkpoint["schema"], coder, **checkpoint["model_config"], route_bias=route_bias)
        model.load_state_dict(state)
        return model
