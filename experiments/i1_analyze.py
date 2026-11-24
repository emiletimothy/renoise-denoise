"""Summary of the I1 sweep: the curve over s, where edits switch on, Algorithm 2's s*,
and the conditioning swap against RD at matched LPIPS. Averages weight every (pair, seed) clip equally.

    python -m experiments.i1_analyze --in 'results/i1*.jsonl'
"""

import argparse
import glob

import numpy as np

from experiments.v4_analyze import k_star
from rdlang.io import read_jsonl

TIERS = {1: "attribute", 2: "style", 3: "subject", 4: "scene"}


def edited(r):
    """The edit applies when CLIP prefers c' over c."""
    return float(r["clip_t_new"] > r["clip_t_old"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="glob", default="results/i1*.jsonl")
    ap.add_argument("--lam", type=float, default=1e-3, help="Algorithm 2's lambda")
    ap.add_argument("--seed", type=int, default=8, help="seed whose per-pair s* is listed")
    args = ap.parse_args()

    rows = [r for p in sorted(glob.glob(args.glob)) for r in read_jsonl(p)]
    grid = sorted({r["s"] for r in rows if r["arm"] == "rd"})
    s, K = [0.0] + grid, len(grid)
    clips = {}
    for r in rows:
        if r["arm"] in ("rd", "regen", "source"):
            clip = clips.setdefault((r["pair_id"], r["seed"]), {"tier": r["tier"]})
            clip["regen" if r["arm"] == "regen" else r["k"]] = r
    cs = list(clips.values())
    mean = lambda xs: float(np.mean(xs))
    print(f"{len({p for p, _ in clips})} pairs, {len(cs)} clips\n")

    print("| s | NFE | CLIP to c' | CLIP to c | edited | LPIPS | DINO |\n|---|---|---|---|---|---|---|")
    for key, label in [(k, f"{v:g}") for k, v in enumerate(s)] + [("regen", "1 (regen)")]:
        rs = [c[key] for c in cs]
        print(f"| {label} | {rs[0]['nfe']} | {mean([r['clip_t_new'] for r in rs]):.3f} | "
              f"{mean([r['clip_t_old'] for r in rs]):.3f} | {mean([edited(r) for r in rs]):.2f} | "
              f"{mean([r['lpips'] for r in rs]):.2f} | {abs(mean([r['dino_dist'] for r in rs])):.2f} |")

    stars = {key: k_star([c[i]["g"] for i in range(1, K + 1)], [c[i]["F_hat"] for i in range(1, K + 1)],
                         s, args.lam, K + 1)               # m = K + 1: no early stop
             for key, c in clips.items()}
    print("\n| tier | pairs | first s where the edit applies | Algorithm 2 s* | edited at s* |\n|---|---|---|---|---|")
    for t, name in TIERS.items():
        keys = [key for key, c in clips.items() if c["tier"] == t]
        first = [next((s[k] for k in range(1, K + 1) if edited(clips[key][k])), 1.0) for key in keys]
        print(f"| {name} | {len({p for p, _ in keys})} | {mean(first):.2f} | "
              f"{mean([s[stars[key]] for key in keys]):.2f} | {mean([edited(clips[key][stars[key]]) for key in keys]):.2f} |")

    print(f"\nAlgorithm 2 s* per pair (seed {args.seed}, lambda {args.lam:g}):")
    for (pid, seed), k in sorted(stars.items()):
        if seed == args.seed:
            print(f"  {pid:28s} {s[k]:g}")

    C = np.array([mean([c[k]["clip_t_new"] for c in cs]) for k in range(K + 1)])
    L = np.array([mean([c[k]["lpips"] for c in cs]) for k in range(K + 1)])
    print("\nswap minus RD in CLIP to c', at the swap's LPIPS:")
    for sw in sorted({r["sigma_swap"] for r in rows if r["arm"] == "swap"}):
        sr = [r for r in rows if r["arm"] == "swap" and r["sigma_swap"] == sw]
        lp, cl = mean([r["lpips"] for r in sr]), mean([r["clip_t_new"] for r in sr])
        print(f"  sigma {sw:g}: LPIPS {lp:.2f}, {cl - np.interp(lp, L, C):+.3f}")


if __name__ == "__main__":
    main()
