"""训练目标（负对数似然）和评估指标。

loss = 下一帧的联合 NLL ÷ LOSS_SCALE，联合 NLL 按链式法则分解（teacher forcing）：

    −log P(下一帧 | 历史) = −log P(C) − log P(F | C) − log P(P | C, F) = C + F + P

C、F、P 都是"每帧所有项之和"（nats / 帧，对帧取平均），三者直接相加；不按各自的项数取平均，
所以 1 个设备列、1 个流量边界、1 个 lot 的权重相同。
（SMT2020 每帧约 212 个 C 项、880 个流量项、2260 个 lot。）

- C：所有 (组, 列) 的 CE 之和。
- F：流量头给每个边界一个"想走的数"F̃ 的分布，实际出流 = min(F̃, 可走数)。
  真实出流 < 可走数 -> −log p(出流)；真实出流 = 可走数（可走的全部走完）-> −log P(F̃ ≥ 可走数)。
  可走数 = 0 时出流必为 0、不计入；对其余边界求和。
- P：每道工步下一帧 lot 在各阶段的分布，−Σ_格子 lot 数 × log 预测比例（省略与参数无关的多项系数）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

PARTS = ("C", "F", "P")
LOSS_SCALE = 1000.0                # 联合 NLL 约 3000 nats/帧，除以常数使 loss 在 3 左右（梯度裁剪、L1 的量级不变）


def flow_nll(logits, flow_class, flow_cap, active, *, total=False):
    """截断分布的 NLL。logits [..., 类别]；flow_class / flow_cap 为 [...] long；active 为 [...] bool。"""
    log_probs = logits.log_softmax(-1)
    probs = log_probs.exp()
    # tail[k] = P(F̃ ≥ k)，用上三角矩阵乘法算（确定性）
    upper = torch.ones(probs.shape[-1], probs.shape[-1], device=probs.device, dtype=probs.dtype).triu()
    tail = (probs @ upper.T).clamp(min=1e-30).log()
    hit = flow_class >= flow_cap
    picked = torch.where(hit, tail.gather(-1, flow_cap.unsqueeze(-1)).squeeze(-1),
                         log_probs.gather(-1, flow_class.unsqueeze(-1)).squeeze(-1))
    nll = -(picked * active).sum()
    count = active.sum()
    return (nll, count) if total else nll / count.clamp(min=1)


def stage_nll(logits, steps1, *, total=False):
    """阶段的 NLL：logits、steps1 都是 [B, S, K]。默认每 lot 平均；total=True 返回 (总和, lot 数)。"""
    nll = -(steps1 * logits.log_softmax(-1)).sum()
    count = steps1.sum()
    return (nll, count) if total else nll / count.clamp(min=1)


class FabotronLoss(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.weights = {name: 1.0 for name in PARTS}
        if weights:
            if set(weights) - set(PARTS):
                raise ValueError("Unknown loss weights")
            self.weights.update(weights)
        if any(v < 0 for v in self.weights.values()) or not sum(self.weights.values()):
            raise ValueError("Loss weights must be nonnegative and not all zero")

    def components(self, outputs, targets):
        """各部分的 NLL，单位 nats / 帧（每帧求和，对 N 帧取平均）。C 的 logits [N, G, 列数, 2R+1]。"""
        logits = outputs["c"]
        frames = logits.shape[0]
        c = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), outputs["c_class"].reshape(-1), reduction="sum")
        flow, _ = flow_nll(outputs["flow"], targets["flow_class"], targets["flow_cap"], targets["flow_active"], total=True)
        stage, _ = stage_nll(outputs["stage"], targets["steps1"], total=True)
        return {"C": c / frames, "F": flow / frames, "P": stage / frames}

    def combine(self, parts):
        """联合 NLL ÷ LOSS_SCALE（权重默认都是 1；改权重就不再是联合似然）。"""
        return sum(self.weights[name] * parts[name] for name in PARTS) / LOSS_SCALE

    def forward(self, outputs, targets):
        parts = self.components(outputs, targets)
        return self.combine(parts), parts

    def configuration(self):
        return {"weights": dict(self.weights), "units": "nats per frame", "scale": LOSS_SCALE,
                "loss": "joint NLL per frame (C + F + P) / scale; each part is summed over the frame, averaged over frames",
                "C": ("sum of CE over (group, column); class = integer change in -R..R shared by all groups "
                      "(R = largest calibrated tier); infeasible masked by capacity; larger changes clamp to the edge"),
                "F": ("sum of NLL over boundaries with available lots > 0; per-step outflow and per-product release, "
                      "128 classes (127 = >=127); outflow = min(wanted, on hand + inflow), so a full pass scores P(wanted >= available)"),
                "P": ("sum over lots of the NLL of each step's next-frame stage composition "
                      "(multinomial coefficient omitted)")}


# ---------------- 分布指标（离散分布，保留给旧分析脚本和测试） ----------------
COVERAGE_LEVELS = (0.5, 0.8, 0.9)
PIT_BINS = 10


def crps_discrete(probs, atoms, y):
    """离散分布（原子 atoms、概率 probs，[..., K]）对真实值 y [...] 的 CRPS。

    CRPS = E|X − y| − ½·E|X − X'|。点分布时就是 |x − y|，所以和 MAE 同单位、可直接比。
    """
    first = (probs * (atoms - y.unsqueeze(-1)).abs()).sum(-1)
    pair = (atoms.unsqueeze(-1) - atoms.unsqueeze(-2)).abs()                    # [..., K, K]
    second = torch.einsum("...j,...jk,...k->...", probs, pair, probs)
    return first - 0.5 * second


def pit_overlap(probs, true_bin, low, high):
    """随机化 PIT 落在 [low, high] 的期望概率（对 U 取期望，无随机数）。

    类别分布的 PIT = F(真实区间之前) + U·p(真实区间)，U~均匀(0,1)，即在 [F−, F] 上均匀。
    校准良好时 PIT ~ 均匀(0,1)，所以落进中间 c 的比例应 = c。
    """
    cdf = probs.cumsum(-1)
    upper = cdf.gather(-1, true_bin.unsqueeze(-1)).squeeze(-1)
    p = probs.gather(-1, true_bin.unsqueeze(-1)).squeeze(-1)
    lower = upper - p
    overlap = (torch.minimum(upper, torch.as_tensor(high)) - torch.maximum(lower, torch.as_tensor(low))).clamp(min=0)
    point = ((lower >= low) & (lower < high)).float()
    return torch.where(p > 1e-9, overlap / p.clamp(min=1e-9), point)


def central_width(probs, atoms, level):
    """中间 level 区间 [q_(1−level)/2, q_(1+level)/2] 的宽度（lot），衡量分布有多"尖"。"""
    cdf = probs.cumsum(-1)
    last = probs.shape[-1] - 1
    lo = (cdf < (1 - level) / 2).sum(-1, keepdim=True).clamp(max=last)
    hi = (cdf < (1 + level) / 2).sum(-1, keepdim=True).clamp(max=last)
    return (atoms.gather(-1, hi) - atoms.gather(-1, lo)).squeeze(-1)


# ---------------- 抽样集合的指标 ----------------
def fair_crps(samples, y):
    """N 份抽样（最后一维）对 y 的 CRPS 无偏估计：E|X−y| − Σ_{i,j}|Xi−Xj| / (2N(N−1))。N = 1 时就是 |x − y|。"""
    n = samples.shape[-1]
    first = (samples - y.unsqueeze(-1)).abs().mean(-1)
    if n == 1:
        return first
    pair = (samples.unsqueeze(-1) - samples.unsqueeze(-2)).abs().sum((-1, -2))
    return first - pair / (2 * n * (n - 1))


def rank_pit_overlap(samples, y, low, high):
    """秩 PIT 落在 [low, high] 的期望比例。

    真实值在 N 份抽样里的秩 PIT 在 [少于数/(N+1), (少于数+相等数+1)/(N+1)] 上均匀；
    预测校准时它 ~ 均匀(0,1)，与 N 无关（不像"抽 N 次取概率平均"那样 N 小时偏窄）。
    """
    n = samples.shape[-1]
    less = (samples < y.unsqueeze(-1)).sum(-1).float()
    ties = (samples == y.unsqueeze(-1)).sum(-1).float()
    lower, upper = less / (n + 1), (less + ties + 1) / (n + 1)
    overlap = torch.minimum(upper, torch.as_tensor(high)) - torch.maximum(lower, torch.as_tensor(low))
    return overlap.clamp(min=0) / (upper - lower)


class StateMetrics:
    """累计抽样集合的分布指标 + teacher-forcing 的联合 NLL（只有模型有）。

    update(targets, ensemble, outputs)：
    - ensemble：``Fabotron.sample_many`` 的结果（w1、q1 [N,B,G]，c1 [N,B,G,列数]）；None = 持续性基线（N = 1，下一帧 = 上一帧）；
    - outputs：teacher-forcing 的 logits，用来算联合 NLL。
    分布指标分三组：wip、queue（每个 (样本, 组)）和 total_wip（每个样本的全厂总 WIP）。
    """

    def __init__(self, coder, objective=None):
        self.coder, self.objective = coder, objective
        self.count = 0
        self.sums = {}
        self.parts = {name: 0.0 for name in PARTS}
        self.pit = {}

    def _ensemble(self, name, samples, y, size):
        """samples [..., N]、y [...]：CRPS、覆盖率、区间宽度、PIT 直方图、中位数 / 均值 MAE、均值偏差。"""
        self._add(f"{name}_crps_lots", fair_crps(samples, y).mean(), size)
        for level in COVERAGE_LEVELS:
            tag = int(round(level * 100))
            low, high = (1 - level) / 2, (1 + level) / 2
            self._add(f"{name}_coverage_{tag}", rank_pit_overlap(samples, y, low, high).mean(), size)
            width = samples.quantile(high, dim=-1) - samples.quantile(low, dim=-1)
            self._add(f"{name}_width_{tag}_lots", width.mean(), size)
        hist = torch.stack([rank_pit_overlap(samples, y, j / PIT_BINS, (j + 1) / PIT_BINS).mean()
                            for j in range(PIT_BINS)]) * size
        self.pit[name] = self.pit.get(name, 0) + hist
        median = samples.sort(-1).values[..., (samples.shape[-1] - 1) // 2]     # 同 torch.median（CUDA 上它不确定）
        self._add(f"{name}_mae_lots", (median - y).abs().mean(), size)
        self._add(f"{name}_mae_lots_mean_estimate", (samples.mean(-1) - y).abs().mean(), size)
        self._add(f"{name}_bias_lots", (samples.mean(-1) - y).mean(), size)

    def _add(self, name, value, size):
        self.sums[name] = self.sums.get(name, 0.0) + value.detach().double() * size

    @torch.no_grad()
    def update(self, targets, ensemble=None, outputs=None):
        size = len(targets["w0"])
        capacity = self.coder.layout.capacity
        if outputs is not None:
            for name, value in self.objective.components(outputs, targets).items():
                self.parts[name] += value.detach().double() * size
        if ensemble is None:
            w, q, c = targets["w0"][None], targets["q0"][None], targets["c0"].float()[None]
        else:
            w, q, c = ensemble["w1"].float(), ensemble["q1"].float(), ensemble["c1"].float()
        w1, q1 = targets["w1"].float(), targets["q1"].float()
        for name, samples, y in (("wip", w, w1), ("queue", q, q1), ("total_wip", w.sum(-1), w1.sum(-1))):
            self._ensemble(name, samples.movedim(0, -1), y, size)
        c_hat = c.mean(0)
        # 与旧 E 指标同口径：各列比例的 MSE
        self._add("equipment_mse", ((c_hat - targets["c1"]) / capacity).square().mean(), size)
        self._add("equipment_mae_count", (c_hat - targets["c1"]).abs().mean(), size)
        self.count += size

    def result(self):
        if not self.count:
            raise ValueError("Empty evaluation set")
        result = {"samples": self.count, **{name: float(value / self.count) for name, value in self.sums.items()},
                  **{f"{name}_pit_hist": (hist / self.count).tolist() for name, hist in self.pit.items()}}
        if self.objective is not None:
            parts = {name: float(value / self.count) for name, value in self.parts.items()}
            result["components"] = parts
            result["loss"] = float(self.objective.combine(parts))
        return result
