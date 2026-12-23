"""对照基线的整模型：和 Fabotron 一样的头、loss、抽样，只把主干换成 MLP / 普通 transformer。

不改 fabotron/model/fabotron.py：这里继承 Fabotron，只重写建模型（换主干）和读 checkpoint（窗口按基线核对）。

    model = BaselineFabotron(schema, coder, backbone="mlp", d_model=128, heads=4)
    model = load_model(checkpoint, flow_tilt)      # Fabotron 和基线的 checkpoint 都能读
"""

import torch
from torch import nn

from fabotron.baselines import build_backbone, temporal_window
from fabotron.layout import TargetCoder, TokenLayout
from fabotron.model.fabotron import Fabotron
from fabotron.model.heads import FabotronHeads


def backbone_of(checkpoint):
    """checkpoint 用的主干名。12-03 的基线把它记在 model_config 里，fabotron.baselines.train 记在 config 里。"""
    return (checkpoint.get("model_config", {}).get("backbone")
            or checkpoint.get("config", {}).get("backbone") or "fabotron")


def load_model(checkpoint, flow_tilt):
    """按 checkpoint 的主干选类：Fabotron 或 BaselineFabotron。"""
    cls = Fabotron if backbone_of(checkpoint) == "fabotron" else BaselineFabotron
    return cls.from_checkpoint(checkpoint, flow_tilt)


class BaselineFabotron(Fabotron):
    def __init__(self, schema, coder, backbone, d_model=64, ff_mult=4, dropout=0.1, heads=1,
                 group_layers=None, step_layers=None, step_temporal=None):
        # group_layers / step_layers / step_temporal 只是为了能直接吃 train.py 的 model_config，不用：
        # 基线的层数、窗口固定在 mlp.py / transformer.py 里
        # 不调用 Fabotron.__init__（它会先建 FabotronBackbone，打乱随机初始化的顺序）；
        # 下面逐行照抄它，只换主干。test_baselines 核对两者的属性一致，Fabotron.__init__ 改了这里也要跟着改。
        nn.Module.__init__(self)
        if not bool(coder.calibrated):
            raise ValueError("calibrate the TargetCoder before building the model (C range comes from data)")
        self.coder, self.layout = coder, coder.layout
        self.backbone_name = backbone
        self.backbone = build_backbone(backbone, self.layout, d_model, ff_mult=ff_mult, dropout=dropout, heads=heads)
        self.heads = FabotronHeads(coder, d_model)
        self.schema = schema
        self.register_buffer("flow_tilt", torch.zeros(self.layout.steps), persistent=False)

    @classmethod
    def from_checkpoint(cls, checkpoint, flow_tilt):
        """同 Fabotron.from_checkpoint，时间窗口按这个基线核对。"""
        name = backbone_of(checkpoint)
        if name == "fabotron":
            raise ValueError("Not a baseline checkpoint; use Fabotron.from_checkpoint or load_model")
        window = checkpoint.get("config", {}).get("architecture", {}).get("temporal_window")
        if window != temporal_window(name):
            raise ValueError(f"Baseline {name} checkpoint has temporal window {window} (current code: "
                             f"{temporal_window(name)}); load it with the code from its training commit")
        state = checkpoint["model_state"]
        coder = TargetCoder(TokenLayout(checkpoint["schema"]))
        coder.load_state_dict({key[len("coder."):]: value for key, value in state.items() if key.startswith("coder.")})
        model = cls(checkpoint["schema"], coder, **{**checkpoint["model_config"], "backbone": name})
        model.load_state_dict(state)
        model.set_flow_tilt(flow_tilt)
        return model
