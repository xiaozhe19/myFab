"""Summarize paired DES runs by checkpoint using two-sided 95% Student t intervals."""
from pathlib import Path
import json
import math
import statistics as st
import sys


def kpi(days):
    rows = [v for d in days for v in d["done"].values()]
    count, ct, on_time = map(sum, zip(*rows))
    values = dict(wip=st.mean(d["wip"] for d in days), ct=ct/count, otd=100*on_time/count,
                  cqt=sum(d["cqt"] for d in days), throughput=count/len(days),
                  late=st.mean(d["late"] for d in days), releases=sum(d["released"] for d in days),
                  completions=count)
    for p in ["3", "4"]:
        values["wip"+p] = st.mean(d["wip_6h"]["Product_"+p] for d in days)
        parts = [d["done"].get("Regular_Lot_"+p, [0,0,0]) for d in days]
        n, total, good = map(sum, zip(*parts))
        values["ct"+p] = total/n
        values["otd"+p] = good/n*100
    return values


def summarize(src):
    data = {}
    for f in sorted(src.glob("*_fifo*.json")):
        x = json.loads(f.read_text(encoding="utf-8"))
        group = data.setdefault(x["checkpoint"], {})
        assert x["mode"] not in group, f"duplicate trajectory: {f}"
        group[x["mode"]] = x
    n = len(data)
    critical = {4: 3.182446, 20: 2.093024}[n]  # df = n - 1
    assert len({g["A"]["initial"] for g in data.values()}) == n
    assert {len(x["days"]) for g in data.values() for x in g.values()} == {725}
    for group in data.values():
        assert set(group) == {"V3", "A", "B"}
        assert len({x["initial"] for x in group.values()}) == 1
        for mode, x in group.items():
            assert len(x["actions"]) == math.ceil(len(x["days"])/10)
            assert all(len(a) == {"V3":16, "A":0, "B":8}[mode] for a in x["actions"])
        for daily in zip(*(x["days"] for x in group.values())):
            assert len({d["released"] for d in daily}) == 1
    horizon = min(len(x["days"]) for a in data.values() for x in a.values())
    report = {"through_day":horizon,"starts":list(data),"n":n,"windows":{}}
    for begin,end in [(60,120),(60,365),(365,725),(60,725),(665,725),(0,725)]:
        if horizon < end:
            continue
        scores = {m:[kpi(a[m]["days"][begin:end]) for a in data.values()] for m in ("A","B","V3")}
        means = {m:{k:st.mean(d[k] for d in rows) for k in rows[0]} for m,rows in scores.items()}
        comparisons = {}
        for m in ("A","B"):
            delta = {}
            for k in means[m]:
                diff = [x[k]-y[k] for x,y in zip(scores["V3"],scores[m])]
                delta[k] = dict(mean=st.mean(diff), half95=critical*st.stdev(diff)/math.sqrt(n),
                                below_zero=sum(d < 0 for d in diff), paired=diff)
            comparisons[m] = delta
        report["windows"][f"{begin}-{end}"] = dict(means=means, per_start=scores, V3_minus=comparisons)
        print(begin,end,[(m,round(s["wip"],2)) for m,s in means.items()], comparisons["B"]["wip"])
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    report = summarize(root)
    (root / "summary.json").write_text(json.dumps(report, indent=2),encoding="utf-8")
