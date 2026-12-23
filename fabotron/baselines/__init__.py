"""对照基线：只换主干的"交互"部分，输入编码、头、loss、抽样、训练设置都和 Fabotron 一样。

    mlp          每个组只看自己最近 15 帧（mlp.py）
    transformer  时间 × 组联合 attention，4 层，窗口 5 帧（transformer.py）

整模型见 model.py（BaselineFabotron、load_model），训练入口见 train.py；fabotron/model、fabotron/train.py 不为基线改动。
"""

from fabotron.baselines.mlp import MLPBackbone
from fabotron.baselines.transformer import PlainTransformerBackbone

BACKBONES = {"mlp": MLPBackbone, "transformer": PlainTransformerBackbone}
DESCRIPTIONS = {
    "mlp": "per-group MLP over the last 15 frames (no cross-group / cross-step interaction) -> per-step FFN",
    "transformer": "4 x joint time-group attention (causal sliding window 5 frames, RoPE over frames) -> per-step FFN",
}


def build_backbone(name, layout, d_model, ff_mult=4, dropout=0.1, heads=1):
    if name not in BACKBONES:
        raise ValueError(f"unknown baseline backbone {name!r}; choose from {sorted(BACKBONES)}")
    return BACKBONES[name](layout, d_model, ff_mult=ff_mult, dropout=dropout, heads=heads)


def temporal_window(name):
    """基线每层的时间窗口（MLP 没有 attention，记它看到的帧数）。"""
    from fabotron.baselines import mlp, transformer
    return {"mlp": mlp.HISTORY, "transformer": transformer.WINDOW}[name]
