"""120 天影响表小实验（Fabotron）：各组换规则的长期影响能不能用"相加"的 ridge 学出来？看状态有没有用？

一局 = 开局选一张表（106 组，每组 FIFO_SA 或 6 条纯规则之一），保持 120 天不变，成绩 = 第 60-120 天平均 WIP。
1. 训练采集：train 起点，每个起点 8 个分支，每个分支随机换 16 个组；(组, 规则) 均衡发牌；8 个分支用同一随机流。
2. 拟合：成绩和设计矩阵都减去同起点 8 个分支的平均，再做 ridge。投料作为协变量一起拟合，扣掉它的影响。
     fixed：每格一个数
     state：每格 = 常数 + a × 本组开局排队 + b × 开局全厂 WIP
   正则强度只在训练集内交叉验证，按预热种子分折（同种子的轨迹共享历史，比按轨迹分更严）。
3. 预测检查：validation 起点上的随机分支，预测和实际是否相关。
4. 实际推演：同样的 validation 起点和随机流，比较 A / B / fixed / state。
validation 只用于第 3、4 步的报告，不参与任何选择。

用法：python -m rl.pilot_additive <新输出目录> [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from gym.fabotron_env import FRAMES_PER_DAY, STARTS, VALIDATION_STARTS, FabotronEnv, load_model
from rl.evaluate import TABLE_B, fixed_table

BRANCHES, SWITCHED = 8, 16   # 每个起点几个分支、每个分支换几个组
MAX_GROUPS = 8               # 学出来的表最多换几个组，可以一个都不换
Z = 1.0                      # 预测影响 + Z × 后验标准差 < 0 才换；事先定好，不调
LAMBDAS = (6, 15, 40, 100, 250, 600, 1500, 4000, 10000, 30000)  # ridge 强度 ≈ (噪声 / 单格影响的典型大小)²
RELEASE_BLOCK = 30           # 投料协变量：每个产品每 30 天的投料数
SERIES = ("wip", "release", "exits", "remaining")


# ---------- 采集 ----------
def deal(starts: int, groups: int, rules: int, rng, *, branches=BRANCHES, switched=SWITCHED) -> np.ndarray:
    """随机均衡组合 [起点, 分支, 组]：0 = FIFO_SA，1.. = 第几条纯规则。各组次数最多差 1，每组内各规则也最多差 1。"""

    table = np.zeros((starts, branches, groups), dtype=np.int64)
    deck, rule_decks = [], [[] for _ in range(groups)]
    for row in table.reshape(-1, groups):
        hand = deck[:switched]
        deck = deck[switched:]
        if len(hand) < switched:  # 牌发完了：洗一副新的，已在手里的组留到后面再发
            fresh = rng.permutation(groups).tolist()
            new = [g for g in fresh if g not in hand][:switched - len(hand)]
            deck = [g for g in fresh if g not in new]
            hand = hand + new
        for g in hand:
            if not rule_decks[g]:
                rule_decks[g] = (rng.permutation(rules) + 1).tolist()
            row[g] = rule_decks[g].pop()
    return table


def pick_starts(trajectory: np.ndarray, count: int, rng) -> np.ndarray:
    """先每条轨迹各取一个起点，不够再取第二个……"""

    order = np.empty(len(trajectory), dtype=int)
    for t in np.unique(trajectory):
        rows = np.flatnonzero(trajectory == t)
        order[rows] = rng.permutation(len(rows))
    return np.lexsort((rng.random(len(trajectory)), order))[:count]


def to_action(choice: np.ndarray, rules: int):
    """选择 [N, 组] -> 环境的 (gate, 权重)。"""

    choice = torch.as_tensor(choice)
    weights = torch.nn.functional.one_hot(choice, rules + 1)[..., 1:].float()
    return (choice > 0).long(), weights


@torch.no_grad()
def rollout(env: FabotronEnv, starts, seed: int, gate, weights, days: int) -> dict[str, np.ndarray]:
    """动作保持 days 天，返回每天的 {名字: [N, 天, 产品]}。

    和反复调用 env.step 结果相同；动作不变，所以每天不必重算"现在"那一帧（省 1/5 时间）。
    wip = 当天平均；release / exits = 当天投料 / 完工；remaining = 当天结束时 Σ lot 数 × 剩余工步数。
    """

    model, layout = env.model, env.layout
    starts = torch.as_tensor(starts)
    env.num_envs = len(starts)
    env.reset(seed=seed, starts=starts)
    env._day = None  # 下面直接推演，不经过 env.step；防止之后误接着用
    policy = env._policy_slots(gate, weights)
    steps, group, past = env._steps, env._group.clone(), env._past
    group[..., env._policy] = policy
    h, z, past = model.step(steps, group, past)
    last = torch.tensor([stop - 1 for _, stop in layout.segments], device=env.device)
    left = torch.cat([torch.arange(b - a, 0, -1) for a, b in layout.segments]).to(env.device).float()
    by_segment = torch.zeros(layout.steps, len(layout.segments), device=env.device)
    for p, (a, b) in enumerate(layout.segments):
        by_segment[a:b, p] = 1
    result = {name: [] for name in SERIES}
    for _ in range(days):
        wip = release = exits = 0
        for _ in range(FRAMES_PER_DAY):
            drawn = model.sample_next(h, z, steps, layout.equipment(group), env._random)
            steps, group = drawn["steps1"], env._next_group(drawn["c1"], policy)
            lots = steps.sum(-1)
            wip = wip + lots @ by_segment / FRAMES_PER_DAY
            release = release + drawn["release"]
            exits = exits + drawn["out"][:, last]
            h, z, past = model.step(steps, group, past)
        for name, value in zip(SERIES, (wip, release, exits, (lots * left) @ by_segment)):
            result[name].append(value)
    return {name: torch.stack(values, 1).float().cpu().numpy() for name, values in result.items()}


def start_features(env: FabotronEnv) -> tuple[np.ndarray, np.ndarray]:
    """每个起点最后一帧：(各组 log1p(排队 lot 数) [M, 组]，全厂 WIP [M])。"""

    now = env.start_steps[:, -1].to(env.device).float()
    queue = env.layout.totals(now)[1]
    return queue.log1p().cpu().double().numpy(), now.sum((1, 2)).cpu().double().numpy()


class Scaler:
    """用训练起点的均值、标准差标准化，截到 ±3。"""

    def __init__(self, queue, wip):
        self.queue = queue.mean(0), np.maximum(queue.std(0), 0.1)  # 几乎从不排队的组：不放大微小变化
        self.wip = wip.mean(), max(wip.std(), 1e-9)

    def __call__(self, queue, wip) -> np.ndarray:
        """-> [M, 组, 3]：常数 1、本组排队、全厂 WIP。"""

        q = np.clip((queue - self.queue[0]) / self.queue[1], -3, 3)
        w = np.clip((wip - self.wip[0]) / self.wip[1], -3, 3)
        return np.stack([np.ones_like(q), q, np.broadcast_to(w[:, None], q.shape)], -1)


# ---------- 拟合 ----------
def center(x: np.ndarray) -> np.ndarray:
    """[起点, 分支, ...] 减去同起点各分支的平均。"""

    return x - x.mean(1, keepdims=True)


def design(choice: np.ndarray, state: np.ndarray, rules: int, terms: int) -> np.ndarray:
    """选择 [M, 分支, 组]、state [M, 组, 3] -> 未中心化的设计矩阵 [M, 分支, terms × 组 × 规则]。"""

    cells = (choice[..., None] == np.arange(1, rules + 1)).astype(float)                # [M, 分支, 组, 规则]
    return np.concatenate([(cells * state[:, None, :, k, None]).reshape(*choice.shape[:2], -1)
                           for k in range(terms)], -1)


def release_covariates(release: np.ndarray) -> np.ndarray:
    """每天投料 [..., 天, 产品] -> 每个产品每 30 天的投料数 [..., 段 × 产品]。"""

    edges = np.arange(0, release.shape[-2], RELEASE_BLOCK)
    blocks = np.add.reduceat(release.astype(float), edges, axis=-2)
    return blocks.reshape(*blocks.shape[:-2], -1)


class Ridge:
    """中心化数据上的 ridge；投料协变量几乎不惩罚。terms = 1 固定收益，3 = 带状态交互。"""

    def __init__(self, x, r, y, cells: int, lam: tuple[float, float], degrees_used: int):
        """x [n, terms × cells]、r [n, 协变量]、y [n] 都已中心化；degrees_used = 中心化用掉的自由度（起点数）。"""

        self.cells, self.lam = cells, lam
        full = np.concatenate([x, r], 1)
        self.beta, inverse = solve(full.T @ full, full.T @ y, x.shape[1], cells, lam)
        self.effect, self.release = self.beta[:x.shape[1]], self.beta[x.shape[1]:]
        residual = y - full @ self.beta
        used = np.einsum("ij,ji->", full.T @ full, inverse)                              # 有效参数个数
        self.sigma2 = float(residual @ residual / max(len(y) - degrees_used - used, 1))
        self.covariance = self.sigma2 * inverse[:x.shape[1], :x.shape[1]]

    def cells_at(self, state: np.ndarray, rules: int) -> tuple[np.ndarray, np.ndarray]:
        """各起点每格的预测影响和后验标准差 [M, 组, 规则]。"""

        groups, terms = state.shape[1], len(self.effect) // self.cells
        u = np.repeat(state[:, :, None, :terms], rules, 2).reshape(len(state), self.cells, terms)
        beta = self.effect.reshape(terms, self.cells)
        index = np.arange(self.cells)
        block = np.stack([[self.covariance[a * self.cells + index, b * self.cells + index]
                           for b in range(terms)] for a in range(terms)])                # [terms, terms, 格]
        mean = np.einsum("mct,tc->mc", u, beta)
        variance = np.einsum("mct,tsc,mcs->mc", u, block, u)
        shape = (len(state), groups, rules)
        return mean.reshape(shape), np.sqrt(np.maximum(variance, 0)).reshape(shape)


def solve(gram, xy, columns: int, cells: int, lam):
    penalty = np.full(len(gram), 1e-6)
    penalty[:cells] = lam[0]
    penalty[cells:columns] = lam[1]
    inverse = np.linalg.inv(gram + np.diag(penalty))
    return inverse @ xy, inverse


def cross_validate(x, r, y, cells: int, folds: np.ndarray, grid) -> tuple[tuple, dict]:
    """x、r、y [起点, 分支, ...] 已中心化；folds [起点]。返回留出误差最小的 lam 和各 lam 的留出 R²。"""

    full = np.concatenate([x, r], -1)
    parts = []
    for fold in np.unique(folds):
        a, b = full[folds == fold].reshape(-1, full.shape[-1]), y[folds == fold].reshape(-1)
        parts.append((a.T @ a, a.T @ b, a, b))
    gram, xy = sum(p[0] for p in parts), sum(p[1] for p in parts)
    scores = {}
    for lam in grid:
        error = null = 0.0
        for g, c, a, b in parts:
            beta = solve(gram - g, xy - c, x.shape[-1], cells, lam)[0]
            only_release = np.linalg.lstsq(gram[-r.shape[-1]:, -r.shape[-1]:] - g[-r.shape[-1]:, -r.shape[-1]:],
                                           (xy - c)[-r.shape[-1]:], rcond=None)[0]
            error += np.square(b - a @ beta).sum()
            null += np.square(b - a[:, -r.shape[-1]:] @ only_release).sum()             # 对照：动作完全没影响
        scores[lam] = 1 - error / null
    return max(scores, key=scores.get), scores


def choose(mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """每个起点选一张表 [M, 组]：每组取预测最好的规则，把握够大才换，最多 MAX_GROUPS 个组。"""

    rule = mean.argmin(-1)
    best = np.take_along_axis(mean, rule[..., None], -1)[..., 0]
    spread = np.take_along_axis(sd, rule[..., None], -1)[..., 0]
    best = np.where(best + Z * spread < 0, best, np.inf)
    table = np.zeros(rule.shape, dtype=np.int64)
    for m, order in enumerate(np.argsort(best, 1)[:, :MAX_GROUPS]):
        for g in order:
            if np.isfinite(best[m, g]):
                table[m, g] = rule[m, g] + 1
    return table


# ---------- 统计 ----------
def t_quantile(df: int) -> float:
    """t 分布 97.5% 分位数（展开式，df ≥ 4 时误差 < 0.01）。"""

    z = 1.959964
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def interval(values: np.ndarray, cluster: np.ndarray) -> list[float]:
    """[均值, 95% 误差]：先在每条轨迹（或种子）内平均，再当独立样本。"""

    index = np.unique(cluster, return_inverse=True)[1]
    means = np.bincount(index, values) / np.bincount(index)
    n = len(means)
    half = t_quantile(n - 1) * means.std(ddof=1) / n**0.5 if n > 1 else float("nan")
    return [round(float(means.mean()), 2), round(float(half), 2)]


def prediction_check(predictions: dict[str, np.ndarray], label: np.ndarray, cluster, draws=2000) -> dict:
    """中心化后的预测和标签 [起点, 分支]：相关系数、R²，95% 区间按轨迹 bootstrap。"""

    index = np.unique(cluster, return_inverse=True)[1]
    n = index.max() + 1
    per = lambda x: np.bincount(index, x.sum(1), n)
    yy = per(label**2)
    sums = {name: (per(p * label), per(p * p)) for name, p in predictions.items()}
    pick = np.random.default_rng(0).integers(0, n, (draws, n))
    pick[0] = np.arange(n)  # 第 0 份 = 原样本
    total = yy[pick].sum(1)
    out, r2 = {}, {}
    for name, (py, pp) in sums.items():
        py, pp = py[pick].sum(1), pp[pick].sum(1)
        corr = py / np.sqrt(np.maximum(pp * total, 1e-12))
        r2[name] = (2 * py - pp) / total
        out[name] = {"corr": summary(corr), "r2": summary(r2[name])}
    if {"state", "fixed"} <= set(r2):
        out["r2_state_minus_fixed"] = summary(r2["state"] - r2["fixed"])
    return out


def summary(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in (x[0], *np.quantile(x[1:], (0.025, 0.975)))]


def compare(first, second, release_beta, skip: int, cluster, seeds_of_start, products) -> dict:
    """两个策略的配对差 first − second；各序列 {名字: [种子, 起点, 天, 产品]}。先对模拟种子平均。"""

    d = {name: (first[name] - second[name]).astype(float) for name in SERIES}
    ci = lambda x: interval(x.mean(0), cluster)
    wip = d["wip"][:, :, skip:].mean(2)                                                  # [种子, 起点, 产品]
    adjust = release_covariates(d["release"]) @ release_beta
    days = d["wip"].shape[2]
    out = {"wip": ci(wip.sum(-1)), "wip_by_warm_seed": interval(wip.sum(-1).mean(0), seeds_of_start),
           "wip_release_adjusted": ci(wip.sum(-1) - adjust),
           "wip_each_sim_seed": [interval(x, cluster)[0] for x in wip.sum(-1)],
           "wip_first_quarter": ci(d["wip"][:, :, :days // 4].mean(2).sum(-1)),
           "wip_first_half": ci(d["wip"][:, :, :days // 2].mean(2).sum(-1)),
           "release_total": ci(d["release"].sum((2, 3))), "exits_total": ci(d["exits"].sum((2, 3))),
           "exits_window": ci(d["exits"][:, :, skip:].sum((2, 3))),
           "remaining_work_at_skip": ci(d["remaining"][:, :, skip - 1].sum(-1)),
           "remaining_work_end": ci(d["remaining"][:, :, -1].sum(-1))}
    for p, product in enumerate(products):
        out[product] = {"wip": ci(wip[..., p]), "release": ci(d["release"][..., p].sum(2)),
                        "exits": ci(d["exits"][..., p].sum(2))}
    return out


# ---------- 主流程 ----------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--starts", type=int, default=512)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--skip-days", type=int, default=60)
    parser.add_argument("--sim-seeds", type=int, default=6, help="策略比较最多几个模拟种子；时间不够时减少，不少于 3")
    parser.add_argument("--budget-minutes", type=float, default=52)
    parser.add_argument("--smoke", action="store_true", help="只查流程：起点、天数都很少，数字没有意义")
    args = parser.parse_args()
    if args.smoke:
        args.starts, args.envs, args.days, args.skip_days, args.sim_seeds = 10, 5, 4, 2, 2
    args.output.mkdir(parents=True, exist_ok=False)
    began = time.time()
    elapsed = lambda: (time.time() - began) / 60

    def log(*words):
        print(f"[{elapsed():5.1f} min]", *words, flush=True)

    model = load_model(device="cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(20261223)
    load = lambda path: FabotronEnv(model, path, num_envs=1, episode_days=args.days)
    train, val = load(STARTS), load(VALIDATION_STARTS)
    if args.smoke:
        val.start_steps, val.start_group = val.start_steps[::28], val.start_group[::28]
    jobs = {}
    for name, path in (("train", STARTS), ("val", VALIDATION_STARTS)):
        with np.load(path) as file:
            jobs[name] = file["job"][::28] if args.smoke and name == "val" else file["job"]
    warm = {name: np.array([job.split("_seed")[1] for job in ids]) for name, ids in jobs.items()}
    if set(jobs["train"]) & set(jobs["val"]) or set(warm["train"]) & set(warm["val"]):
        raise RuntimeError("训练和验证共用了轨迹或预热种子")
    groups, rules, products = len(train.group_ids), len(train.rules), train.layout.products
    cells = groups * rules
    score = lambda series: series["wip"][..., args.skip_days:, :].mean(-2).sum(-1).astype(float)

    def collect(env, starts, seed, label):
        """每个起点 8 个随机分支；同一批里 8 次推演的起点、位置、随机种子都相同。"""

        choice = deal(len(starts), groups, rules, rng)
        runs = []
        for b in range(BRANCHES):
            runs.append(rollout(env, starts, seed, *to_action(choice[:, b], rules), args.days))
            log(label, f"分支 {b + 1}/{BRANCHES}")
        return choice, {name: np.stack([run[name] for run in runs], 1) for name in SERIES}

    # 1. 训练采集（第 2 批只看剩余时间决定做不做，不看结果）
    chosen = pick_starts(jobs["train"], args.starts, rng)
    batches = []
    for i in range(0, len(chosen), args.envs):
        batch_start = elapsed()
        batches.append((chosen[i:i + args.envs], *collect(train, chosen[i:i + args.envs], 10_000 + i, f"训练批 {i}")))
        if elapsed() + (elapsed() - batch_start) > args.budget_minutes * 0.55 and i + args.envs < len(chosen):
            log("时间不够，不再采集更多训练起点")
            break
    starts = np.concatenate([b[0] for b in batches])
    choice = np.concatenate([b[1] for b in batches])
    series = {name: np.concatenate([b[2][name] for b in batches]) for name in SERIES}
    np.savez_compressed(args.output / "raw_train.npz", starts=starts, job=jobs["train"][starts], choice=choice, **series)

    # 2. 拟合
    scaler = Scaler(*(x[starts] for x in start_features(train)))
    state = scaler(*(x[starts] for x in start_features(train)))
    y, r = center(score(series)), center(release_covariates(series["release"]))
    fold_of_seed = {s: i % 5 for i, s in enumerate(rng.permutation(np.unique(warm["train"][starts])))}
    folds = np.array([fold_of_seed[s] for s in warm["train"][starts]])
    models, cv = {}, {}
    for name, terms in (("fixed", 1), ("state", 3)):
        x = center(design(choice, state, rules, terms))
        grid = [(a, b) for a in LAMBDAS for b in (LAMBDAS if terms > 1 else (0,))]
        lam, scores = cross_validate(x, r, y, cells, folds, grid)
        models[name] = Ridge(x.reshape(-1, x.shape[-1]), r.reshape(-1, r.shape[-1]), y.reshape(-1), cells, lam, len(starts))
        cv[name] = {"lambda": lam, "train_cv_r2": round(scores[lam], 5), "noise_sd": round(models[name].sigma2**0.5, 1),
                    "at_grid_edge": lam[0] in (LAMBDAS[0], LAMBDAS[-1]) or (terms > 1 and lam[1] in (LAMBDAS[0], LAMBDAS[-1])),
                    "all": {str(k): round(v, 5) for k, v in scores.items()}}
        log("拟合", name, {k: v for k, v in cv[name].items() if k != "all"})
    np.savez_compressed(args.output / "models.npz", **{f"{n}_{k}": getattr(m, k) for n, m in models.items()
                                                       for k in ("effect", "release", "sigma2")},
                        queue_mean=scaler.queue[0], queue_sd=scaler.queue[1], wip_mean=scaler.wip[0], wip_sd=scaler.wip[1])

    # 先定下各策略的表并存盘，之后才推演 validation
    val_state = scaler(*start_features(val))
    count = len(jobs["val"])
    predicted, tables = {}, {}
    for name, fitted in models.items():
        mean, sd = fitted.cells_at(val_state, rules)
        tables[name] = choose(mean, sd)
        used = np.take_along_axis(mean, np.maximum(tables[name] - 1, 0)[..., None], -1)[..., 0] * (tables[name] > 0)
        predicted[name] = round(float(used.sum(1).mean()), 2)
    describe = lambda row: {train.group_ids[g]: train.rules[row[g] - 1] for g in np.flatnonzero(row)}
    share = lambda t: {f"{train.group_ids[g]}:{train.rules[k]}": round(float((t[:, g] == k + 1).mean()), 2)
                       for g in range(groups) for k in range(rules) if (t[:, g] == k + 1).any()}
    chosen_tables = {"fixed": describe(tables["fixed"][0]), "state_share_of_starts": share(tables["state"]),
                     "state_distinct_tables": len(np.unique(tables["state"], axis=0)),
                     "groups_switched": {n: round(float((t > 0).sum(1).mean()), 2) for n, t in tables.items()}}
    (args.output / "tables.json").write_text(json.dumps(chosen_tables, ensure_ascii=False, indent=1), encoding="utf-8")
    log("选出的表", chosen_tables)

    # 3. 预测检查
    before = elapsed()
    val_choice, val_series = collect(val, np.arange(count), 500_000, "验证随机分支")
    per_pass = (elapsed() - before) / BRANCHES
    np.savez_compressed(args.output / "raw_val_random.npz", job=jobs["val"], choice=val_choice, **val_series)
    val_y, val_r = center(score(val_series)), center(release_covariates(val_series["release"]))
    predictions = {n: center(design(val_choice, val_state, rules, len(m.effect) // cells) @ m.effect) for n, m in models.items()}
    check = {"release_adjusted": prediction_check(predictions, val_y - val_r @ models["fixed"].release, jobs["val"]),
             "raw": prediction_check(predictions, val_y, jobs["val"])}
    log("预测检查", check)

    # 4. 实际推演；种子数只由剩余时间决定
    val.num_envs = count
    actions = {"A": fixed_table(val, {})(None), "B": fixed_table(val, TABLE_B)(None),
               **{name: to_action(table, rules) for name, table in tables.items()}}
    affordable = int((args.budget_minutes - elapsed()) / max(per_pass * len(actions), 1e-9))
    sim_seeds = min(args.sim_seeds, max(3, affordable))
    runs = {name: [] for name in actions}
    for seed in range(sim_seeds):
        for name, action in actions.items():
            runs[name].append(rollout(val, np.arange(count), 900_000 + seed, *action, args.days))
        log(f"策略比较 种子 {seed + 1}/{sim_seeds}")
        np.savez_compressed(args.output / "raw_policies.npz", job=jobs["val"], products=np.array(products),
                            **{f"{n}_{k}": np.stack([run[k] for run in rs]) for n, rs in runs.items() for k in SERIES},
                            **{f"{n}_table": t for n, t in tables.items()})
    stacked = {n: {k: np.stack([run[k] for run in rs]) for k in SERIES} for n, rs in runs.items()}
    pairs = (("B", "A"), ("fixed", "A"), ("state", "A"), ("fixed", "B"), ("state", "B"), ("state", "fixed"))
    result = {
        "smoke": args.smoke, "train_starts": len(starts), "train_trajectories": len(set(jobs["train"][starts])),
        "val_starts": count, "val_trajectories": len(set(jobs["val"])), "val_warm_seeds": len(set(warm["val"])),
        "sim_seeds": sim_seeds, "days": args.days, "skip_days": args.skip_days,
        "cv": cv, "tables": chosen_tables, "prediction_check": check, "predicted_minus_A": predicted,
        "level": {n: {"wip": round(float(s["wip"][:, :, args.skip_days:].mean(2).sum(-1).mean()), 1),
                      "release": round(float(s["release"].sum((2, 3)).mean()), 1),
                      "exits": round(float(s["exits"].sum((2, 3)).mean()), 1)} for n, s in stacked.items()},
        "differences": {f"{a} - {b}": compare(stacked[a], stacked[b], models["fixed"].release, args.skip_days,
                                              jobs["val"], warm["val"], products) for a, b in pairs},
        "minutes": round(elapsed(), 1)}
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for pair, row in result["differences"].items():
        log(pair, row)
    print("PILOT_DONE", flush=True)


if __name__ == "__main__":
    main()
