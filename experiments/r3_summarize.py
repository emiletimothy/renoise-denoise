"""Summarize r3 robot grids (results/robotics/r3/*.jsonl) into per-arm tables.

    python3 experiments/r3_summarize.py [results/robotics/r3]
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict


def load(d, exp, env):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, f"{exp}_{env}_shard*.jsonl"))):
        rows += [json.loads(l) for l in open(p)]
    return rows


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else float("nan")


def se(x):
    x = [v for v in x if v is not None]
    if len(x) < 2:
        return float("nan")
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


def paired(rows, key, ref_arm, group):
    """Mean paired diff (arm - ref) of `key` per seed within `group`."""
    by = defaultdict(dict)
    for r in rows:
        by[(group(r), r["seed"])][r["arm"]] = r
    out = defaultdict(list)
    for (g, _), arms in by.items():
        if ref_arm not in arms:
            continue
        for a, r in arms.items():
            if r[key] is None or arms[ref_arm][key] is None:
                continue
            out[(g, a)].append(float(r[key]) - float(arms[ref_arm][key]))
    return out


def table(rows, group, extra, ref_arm):
    cells = defaultdict(list)
    for r in rows:
        cells[(group(r), r["arm"])].append(r)
    d_score = paired(rows, "score", ref_arm, group)
    d_succ = paired(rows, "success", ref_arm, group)
    hdr = (f"{'group':>8} {'arm':>15} {'n':>3} {'succ':>6} "
           f"{'score':>13} {'dscore vs ' + ref_arm:>22} {'dsucc':>13} "
           f"{'nfe/step':>8} {'jump':>7} " + " ".join(f"{e:>8}" for e in extra))
    print(hdr)
    for (g, a) in sorted(cells, key=lambda k: (str(k[0]), k[1])):
        rs = cells[(g, a)]
        nfe = mean([r["total_nfe"] / r["steps"] for r in rs])
        ds, dc = d_score.get((g, a), []), d_succ.get((g, a), [])
        ex = " ".join(f"{mean([r.get(e) for r in rs]):8.3g}" for e in extra)
        print(f"{str(g):>8} {a:>15} {len(rs):>3} "
              f"{sum(r['success'] for r in rs):>3}/{len(rs):<2} "
              f"{mean([r['score'] for r in rs]):6.3f}±{se([r['score'] for r in rs]):.3f} "
              f"{mean(ds):+11.3f}±{se(ds):.3f}    "
              f"{mean(dc):+6.2f}±{se(dc):.2f} "
              f"{nfe:8.1f} {mean([r['reaction_jump'] for r in rs]):7.3g} {ex}")


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results/robotics/r3"
    for env in ("pusht", "lift"):
        rows = load(d, "budget", env)
        if rows:
            print(f"\n=== budget {env}: {len(rows)} rows, "
                  f"{len({r['seed'] for r in rows})} seeds ===")
            van = [r for r in rows if r["arm"] == "vanilla"]
            for r in van:
                r = dict(r)
            extra = ["react_latency"] + (["t_lift"] if env == "lift" else [])
            # vanilla appears once per seed; replicate as reference per budget
            rep = []
            budgets = sorted({r["budget"] for r in rows
                              if r["budget"] is not None})
            for r in rows:
                if r["arm"] == "vanilla":
                    for b in budgets:
                        rep.append(dict(r, budget=b))
                else:
                    rep.append(r)
            table(rep, lambda r: r["budget"], extra, "replan")
    for env in ("pusht", "lift"):
        rows = load(d, "longchunk", env)
        # drop seeds where the old plan was exhausted at the reaction step:
        # rollout_longchunk then falls back to a fresh plan for every RD arm
        # (incl. s=1), so the cell carries no RD signal
        bad = {r["seed"] for r in rows if r["arm"] == "rd_s100" and any(
            u["reaction"] and u["n_steps"] != 0 for u in r["updates"])}
        if bad:
            print(f"\n[longchunk {env}] dropping {len(bad)} seeds with "
                  f"exhausted plan at reaction")
            rows = [r for r in rows if r["seed"] not in bad]
        if rows:
            print(f"\n=== longchunk {env}: {len(rows)} rows, "
                  f"{len({r['seed'] for r in rows})} seeds ===")
            extra = ["react_latency"] + (["t_lift"] if env == "lift" else [])
            table(rows, lambda r: "-", extra, "replan")


if __name__ == "__main__":
    main()
