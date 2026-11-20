"""Exact evaluation count of Algorithm 2 with early stopping (offline replay).

Algorithm 2 probes grid points in ascending noise order. Probing s_k costs 2
first-pass evaluations (x-hat_1 under c' and c). With early stop after m
consecutive increases of J-hat, the selector probes points 1..L, where L is the
index at which it stops (L = K without a stop). It then executes RD at s_k*:
k* first-pass steps (grid = the distilled schedule levels <= s_k*) plus the
3-step refinement pass; k* = 0 keeps the source (no execution). Optionally the
probe's velocity under c' at s_k* is reused as the first denoising step (-1).

    python -m experiments.v4_cost --in 'results/v4_[0-9].jsonl' --tag main
"""

import argparse
import glob
import json

import numpy as np

from experiments.v4_analyze import jhat

REFINE = 3
REGEN = 7 + REFINE


def stop_and_pick(g, F, s, lam, m):
    J = jhat(g, F, s, lam)
    run, last = 0, len(J) - 1
    for k in range(1, len(J)):
        run = run + 1 if J[k] > J[k - 1] else 0
        if run >= m:
            last = k
            break
    return last, int(np.argmin(J[:last + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="glob", default="results/v4_[0-9].jsonl")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--n-lambda", type=int, default=60)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = [json.loads(l) for p in sorted(glob.glob(args.glob))
            for l in open(p) if l.strip()]
    rows = [r for r in rows if r.get("arm") == "rd"]
    grid = sorted({r["s"] for r in rows})
    K, s = len(grid), [0.0] + grid
    clips = {}
    for r in rows:
        clips.setdefault((r["pair_id"], r["seed"]), {})[r["k"]] = r
    clips = [c for c in clips.values() if all(k in c for k in range(1, K + 1))]
    g = np.array([[c[k]["g"] for k in range(1, K + 1)] for c in clips])
    F = np.array([[c[k]["F_hat"] for k in range(1, K + 1)] for c in clips])

    ratios = [g[i, k - 1] * (s[k] - s[k - 1]) /
              (F[i, k - 1] - (F[i, k - 2] if k > 1 else 0.0))
              for i in range(len(clips)) for k in range(1, K + 1)
              if F[i, k - 1] - (F[i, k - 2] if k > 1 else 0.0) > 0
              and g[i, k - 1] > 0]
    lams = np.logspace(np.log10(0.1 * min(ratios)),
                       np.log10(10 * max(ratios)), args.n_lambda)

    out = []
    for lam in lams:
        for tag, m in (("m1", 1), ("m2", 2), ("full", K + 1)):
            L, ks = zip(*[stop_and_pick(g[i], F[i], s, lam, m)
                          for i in range(len(clips))])
            L, ks = np.array(L), np.array(ks)
            probe = 2 * L
            execu = np.where(ks > 0, ks + REFINE, 0)
            reuse = np.where(ks > 0, 1, 0)
            out.append(dict(
                set=args.tag, lam=float(lam), policy=tag, n=len(clips),
                mean_points=float(L.mean()), mean_probe_nfe=float(probe.mean()),
                mean_exec_nfe=float(execu.mean()),
                mean_total_nfe=float((probe + execu).mean()),
                mean_total_nfe_reuse=float((probe + execu - reuse).mean()),
                max_total_nfe=int((probe + execu).max()),
                frac_le_regen=float(((probe + execu) <= REGEN).mean()),
                mean_s_star=float(np.mean([s[k] for k in ks])),
                k_hist={int(k): int((ks == k).sum()) for k in np.unique(ks)},
                L_hist={int(l): int((L == l).sum()) for l in np.unique(L)}))
    if args.out:
        with open(args.out, "w") as fo:
            for r in out:
                fo.write(json.dumps(r) + "\n")
    print(f"{args.tag}: {len(clips)} clips, grid {grid}, regen = {REGEN} NFE")
    print("lambda    policy  points  probe  exec  total  total(reuse)  "
          "<=regen  mean s*")
    for i in range(0, len(out), 3 * 5):
        for r in out[i:i + 3]:
            print(f"{r['lam']:.2e}  {r['policy']:>5}  {r['mean_points']:5.2f}"
                  f"  {r['mean_probe_nfe']:5.2f}  {r['mean_exec_nfe']:4.2f}"
                  f"  {r['mean_total_nfe']:5.2f}  {r['mean_total_nfe_reuse']:5.2f}"
                  f"        {r['frac_le_regen']:.2f}   {r['mean_s_star']:.3f}")


if __name__ == "__main__":
    main()
