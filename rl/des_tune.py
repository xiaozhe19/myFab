"""P3. Train on 2500..2531, validate on 2532..2535, never load 2536..2555 here."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import json
import math
import subprocess
import sys

import numpy as np
import torch

from fabotron.token_view import decode_snapshot
from gym.fabotron_env import encode, load_model
from gym.reward import daily_reward, WIP_REF
from rl.des_eval import request
from rl.final_eval import S0, SPLIT, load_actor
from rl.ppo import PPO, PPOConfig
from rl.policy import Critic
from rl.train import HOLD_DAYS, V2_DECISIONS, apply_v2_objective, train_step


def reset(worker, seed, tag, schema):
    state = SPLIT / f"fifo_{2026122500 + seed}_d365.pkl"
    res = request(worker, op="reset", checkpoint=str(state), tag=tag, history_days=4)
    spec = request(worker, op="spec")["schema"]
    assert all(spec[k] == schema[k] for k in ("steps","group_ids","dispatch_rules"))
    return res["frames"][-16:]


def advance(worker, table):
    frames = []
    reward = 0.
    for day in range(HOLD_DAYS):
        res = request(worker, op="step", weights=table)
        reward += daily_reward(res["kpi"], 0.)
        if day >= HOLD_DAYS - 4:
            frames.extend(res["frames"])
    return frames, reward


def features(model, histories):
    decoded = [decode_snapshot(f, model.schema) for history in histories for f in history]
    counts, groups = (torch.tensor(np.stack(x), dtype=torch.float32).unflatten(0,(len(histories),16))
                      for x in zip(*decoded))
    return encode(model, counts, groups)


@torch.no_grad()
def rollout(pool, workers, model, ppo, ref, tag):
    training = tag is not None
    first = 0 if training else 32
    schema = model.schema
    names, rules = schema["group_ids"], schema["dispatch_rules"][1:]
    histories = list(pool.map(lambda pair: reset(pair[1], pair[0], tag, schema),
                              enumerate(workers, start=first)))
    rows = []
    drift = []
    for step in range(V2_DECISIONS):
        h = features(model, histories)
        if training:
            gate, weights, lp = ppo.actor.act(h)
            mask, _ = ppo.actor.env_action(gate, weights)
            drift.append((lp - ref.log_prob(ref(h), gate, weights)).sum(-1).mean().item())
        else:
            mask, weights = ppo.actor.best(h)
        tables = [{names[i]:dict(zip(rules,w[i].tolist())) for i in m.nonzero().flatten().tolist()}
                  for m,w in zip(mask,weights)]
        assert all(len(t)==16 for t in tables)
        histories, rewards = zip(*pool.map(advance, workers, tables))
        r = torch.tensor(rewards, dtype=torch.float32)
        rows.append((h,gate,weights,lp,r,ppo.critic(h)) if training else r)
    if not training:
        return (WIP_REF*(1-torch.stack(rows)[6:].sum(0)/60)).tolist()
    keys = ("h","gate","weights","log_prob","rewards","values")
    batch = dict(zip(keys, (torch.stack(v) for v in zip(*rows))))
    batch["values"] = torch.cat([batch["values"], torch.zeros(1,len(workers))])
    return batch, sum(drift)/len(drift)


def make_ppo():
    actor = load_actor("S0")
    actor.requires_grad_(False)
    actor.head.requires_grad_(True)
    actor.bias.requires_grad_(True)
    critic = Critic()
    critic.load_state_dict(torch.load(S0, map_location="cpu", weights_only=True)["critic"])
    config = PPOConfig(gamma=1.,lam=1.,clip=.1,target_kl=.02,actor_lr=3e-5,critic_lr=3e-4)
    return PPO(actor,critic,config)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = load_model(device="cpu")
    ref = load_actor("S0").requires_grad_(False)
    ppo = make_ppo()
    out = Path("tune")
    out.mkdir(exist_ok=True)
    done = 0
    if (out/"last.pt").exists():
        state = torch.load(out/"last.pt", map_location="cpu", weights_only=True)
        for key in ("actor","critic","actor_optimizer","critic_optimizer"):
            getattr(ppo,key).load_state_dict(state[key])
        torch.set_rng_state(state["rng"])
        done = state["iteration"]
    with ExitStack() as stack:
        workers = [stack.enter_context(subprocess.Popen([sys.argv[1],"-B","-m","gym.worker"],
                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf-8")) for _ in range(32)]
        pool = stack.enter_context(ThreadPoolExecutor(32))
        for i in range(done,17):
            if i in (0,8,16):
                scores = rollout(pool,workers[:4],model,ppo,ref,None)
                (out/f"val{i}.json").write_text(json.dumps(scores))
                print("VALID",i,scores,flush=True)
            if i==16:
                break
            waves = []
            for j in range(2):
                waves.append(rollout(pool,workers,model,ppo,ref,f"p3_{i}_{j}"))
                print("wave",i+1,j,flush=True)
            batch = {k:torch.cat([b[k] for b,_ in waves],dim=1) for k in waves[0][0]}
            apply_v2_objective(batch)
            stats = train_step(ppo,batch)
            stats["kl_from_s0_pre_update"] = sum(d for _,d in waves)/2
            assert all(math.isfinite(v) for v in stats.values())
            stats["iteration"] = i+1
            print(stats,flush=True)
            with (out/"log.jsonl").open("a") as file:
                print(json.dumps(stats),file=file)
            state = {k:getattr(ppo,k).state_dict() for k in ("actor","critic","actor_optimizer","critic_optimizer")}
            torch.save(dict(state,iteration=i+1,config=asdict(ppo.config),rng=torch.get_rng_state()),out/"pending.pt")
            (out/"pending.pt").replace(out/"last.pt")
        for worker in workers:
            worker.stdin.close()
    print("TUNE_DONE")


if __name__=="__main__":
    main()
