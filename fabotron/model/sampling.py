"""从头的概率表抽一份下一帧：C -> 流量（截断，lot 守恒）-> 工步 lot 数 -> 阶段 -> 整数工步表。"""

import torch


def draw(logits, generator=None):
    """按 logits 的最后一维抽一个类别。"""
    probs = logits.softmax(-1)
    flat = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator)
    return flat.reshape(probs.shape[:-1])


def split_counts(total, probs, generator=None):
    """total [...] 个 lot 按 probs [..., K] 分到 K 格（多项分布，逐格二项抽样），返回整数个数（float）。"""
    parts, remaining, rest = [], total.float().clone(), torch.ones_like(total, dtype=torch.float)
    for k in range(probs.shape[-1] - 1):
        p = (probs[..., k] / rest.clamp(min=1e-12)).clamp(0.0, 1.0)
        n = torch.binomial(remaining, p, generator=generator)
        parts.append(n)
        remaining = remaining - n
        rest = rest - probs[..., k]
    parts.append(remaining)
    return torch.stack(parts, -1)


def sample_next(heads, h, z, steps0, c0, generator=None):
    """heads：FabotronHeads；h [N,G,d]、z [N,S,d]：主干最后一帧；steps0 [N,S,K]、c0 [N,G,列数]：当前帧。"""
    layout = heads.layout
    delta = draw(heads.c_logits(h, c0), generator) - heads.c_range
    c1 = heads.c_feasible(c0 + delta)
    h, z = heads.conditioned(h, z, c1 / layout.capacity)
    wanted = draw(heads.flow_logits(h, z), generator).float()                   # [N, S+P]
    n0 = steps0.sum(-1)
    release = wanted[:, layout.steps:]
    out = layout.capped_flows(n0, wanted[:, :layout.steps], release)
    inflow = layout.inflow(out, release)
    n1 = (n0 + inflow - out).round().clamp(min=0)
    stages = heads.stage_logits(z, steps0, n1, inflow, out).softmax(-1)
    steps1 = split_counts(n1, stages, generator)
    w1, q1 = layout.totals(steps1)
    return {"steps1": steps1, "w1": w1, "q1": q1, "c1": c1, "out": out, "release": release}
