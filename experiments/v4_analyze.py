"""V4 analysis: run Algorithm 2 offline over the logged (g_k, F-hat_k) grid.

Per clip we logged g_k, F_hat_k, F_actual_k at grid noise levels s_1..s_K plus
metrics on the rd_edit output at every s_k and on regen (s=1) / source (s=0)
references. Nothing depends on lambda at log time, so here we sweep a
log-spaced lambda grid and compute, for m in {1, 2, no-early-stop}:

  (a) per-clip policy:  per lambda, mean s*, k* histogram, mean metrics of the
      selected outputs;
  (b) global policy (Def 6): average g_k, F_hat_k over clips -> one J curve,
      one s*, mean metrics of outputs at that s*;
  (c) fixed-s reference points (each grid s, regen, source);
  (d) F_hat vs F_actual per s (mean ratio).

    python -m experiments.v4_analyze --in 'results/v4*.jsonl' \
        --out results/v4_summary --fig results/figures/v4_lambda.png
"""

import argparse
import glob
import json
import os

import numpy as np

from rdlang.io import read_jsonl

METRICS = ["clip_t_new", "clip_t_old", "lpips", "pix_mse"]


def jhat(g, F, s, lam):
    """J-hat_0..J-hat_K per Algorithm 2 (s_0=0, J_0=0, F_0=0)."""
    J = [0.0]
    for k in range(1, len(s)):
        J.append(J[-1] - g[k - 1] * (s[k] - s[k - 1])
                 + lam * (F[k - 1] - (F[k - 2] if k > 1 else 0.0)))
    return np.array(J)


def k_star(g, F, s, lam, m):
    """argmin_k J-hat_k with early stop after m consecutive increases."""
    J = jhat(g, F, s, lam)
    run, last = 0, len(J) - 1
    for k in range(1, len(J)):
        run = run + 1 if J[k] > J[k - 1] else 0
        if run >= m:
            last = k
            break
    return int(np.argmin(J[:last + 1]))


def mean_metrics(rows):
    return {m: float(np.mean([r[m] for r in rows])) for m in METRICS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="glob", default="results/v4*.jsonl")
    ap.add_argument("--out", default="results/v4_summary")
    ap.add_argument("--fig", default="results/figures/v4_lambda.png")
    ap.add_argument("--n-lambda", type=int, default=60)
    args = ap.parse_args()

    paths = sorted(p for p in glob.glob(args.glob)
                   if "checks" not in p and "summary" not in p)
    rows = [r for p in paths for r in read_jsonl(p)
            if r.get("experiment") == "v4_optimal_s"]
    print(f"{len(rows)} rows from {len(paths)} files")

    # per-clip rows keyed (pair_id, seed) -> {k: rd row, 0: source, "regen": ..}
    grid = sorted({r["s"] for r in rows if r["arm"] == "rd"})
    K = len(grid)
    s = [0.0] + grid
    clips = {}
    for r in rows:
        c = clips.setdefault((r["pair_id"], r["seed"]), {})
        if r["arm"] == "rd":
            c[r["k"]] = r
        else:
            c[0 if r["arm"] == "source" else "regen"] = r
    clips = {k: v for k, v in clips.items()
             if all(i in v for i in list(range(0, K + 1)) + ["regen"])}
    print(f"{len(clips)} clips, K={K}, grid={grid}")

    g_all = np.array([[c[k]["g"] for k in range(1, K + 1)]
                      for c in clips.values()])
    F_all = np.array([[c[k]["F_hat"] for k in range(1, K + 1)]
                      for c in clips.values()])
    A_all = np.array([[c[k]["F_actual"] for k in range(1, K + 1)]
                      for c in clips.values()])

    # lambda range: 0.1x..10x of per-step break-even ratios g_k ds_k / dF_k
    ratios = []
    for i in range(g_all.shape[0]):
        for k in range(1, K + 1):
            dF = F_all[i, k - 1] - (F_all[i, k - 2] if k > 1 else 0.0)
            ds = s[k] - s[k - 1]
            if dF > 0 and g_all[i, k - 1] > 0:
                ratios.append(g_all[i, k - 1] * ds / dF)
    lo, hi = 0.1 * min(ratios), 10 * max(ratios)
    lambdas = np.logspace(np.log10(lo), np.log10(hi), args.n_lambda)
    print(f"lambda range [{lo:.3e}, {hi:.3e}] from {len(ratios)} ratios")

    M_STOPS = [("m1", 1), ("m2", 2), ("nostop", K + 1)]

    # (a) per-clip policy
    per_clip = []
    for lam in lambdas:
        for tag, m in M_STOPS:
            ks, picked = [], []
            for i, c in enumerate(clips.values()):
                kk = k_star(g_all[i], F_all[i], s, lam, m)
                ks.append(kk)
                picked.append(c[kk])
            hist = {str(k): ks.count(k) for k in sorted(set(ks))}
            per_clip.append(dict(
                policy=f"per_clip_{tag}", lam=float(lam),
                mean_s=float(np.mean([s[k] for k in ks])), k_hist=hist,
                n=len(ks), **mean_metrics(picked)))

    # (b) global policy: averaged g, F -> one curve
    g_bar, F_bar = g_all.mean(0), F_all.mean(0)
    gpol = []
    for lam in lambdas:
        for tag, m in M_STOPS:
            kk = k_star(g_bar, F_bar, s, lam, m)
            picked = [c[kk] for c in clips.values()]
            gpol.append(dict(
                policy=f"global_{tag}", lam=float(lam), k=int(kk),
                mean_s=float(s[kk]), n=len(picked), **mean_metrics(picked)))

    # (c) fixed-s points
    fixed = []
    for k in range(0, K + 1):
        picked = [c[k] for c in clips.values()]
        fixed.append(dict(arm="source" if k == 0 else "rd", s=s[k], k=k,
                          n=len(picked), **mean_metrics(picked)))
    picked = [c["regen"] for c in clips.values()]
    fixed.append(dict(arm="regen", s=1.0, k=None, n=len(picked),
                      **mean_metrics(picked)))

    # (d) F_hat vs F_actual per s
    fcmp = [dict(k=k, s=s[k],
                 mean_F_hat=float(F_all[:, k - 1].mean()),
                 mean_F_actual=float(A_all[:, k - 1].mean()),
                 mean_ratio=float((F_all[:, k - 1] /
                                   np.maximum(A_all[:, k - 1], 1e-12)).mean()))
            for k in range(1, K + 1)]

    summary = dict(lambdas=[float(l) for l in lambdas],
                   grid=grid, n_clips=len(clips),
                   per_clip=per_clip, global_policy=gpol,
                   fixed=fixed, f_compare=fcmp)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(args.out + ".csv", "w") as f:
        cols = ["policy", "lam", "mean_s", "n"] + METRICS + ["k_hist"]
        f.write(",".join(cols) + "\n")
        for r in per_clip + gpol:
            f.write(",".join(str(r.get(c, "")) for c in cols[:-1])
                    + f",\"{json.dumps(r.get('k_hist', r.get('k', '')))}\"\n")
    print(f"wrote {args.out}.json/.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    style = {"m1": "-", "m2": "--", "nostop": ":"}
    for tag, m in M_STOPS:
        sel = [r for r in per_clip if r["policy"] == f"per_clip_{tag}"]
        ax1.plot([r["lam"] for r in sel], [r["mean_s"] for r in sel],
                 style[tag], label=f"per-clip {tag}")
        sel = [r for r in gpol if r["policy"] == f"global_{tag}"]
        ax1.plot([r["lam"] for r in sel], [r["mean_s"] for r in sel],
                 style[tag], alpha=0.4, label=f"global {tag}")
    ax1.set_xscale("log")
    ax1.set_xlabel("lambda")
    ax1.set_ylabel("mean s*")
    ax1.legend(fontsize=7)
    for tag, m in M_STOPS:
        sel = [r for r in per_clip if r["policy"] == f"per_clip_{tag}"]
        ax2.plot([r["lpips"] for r in sel], [r["clip_t_new"] for r in sel],
                 style[tag], label=f"per-clip {tag}")
        sel = [r for r in gpol if r["policy"] == f"global_{tag}"]
        ax2.plot([r["lpips"] for r in sel], [r["clip_t_new"] for r in sel],
                 style[tag], alpha=0.4, label=f"global {tag}")
    for r in fixed:
        ax2.plot(r["lpips"], r["clip_t_new"], "o",
                 label=f'{r["arm"]} s={r["s"]}')
    ax2.set_xlabel("LPIPS vs source")
    ax2.set_ylabel("CLIP-T to c_new")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.fig) or ".", exist_ok=True)
    fig.savefig(args.fig, dpi=150)
    print(f"wrote {args.fig}")

    # console tables
    print("\n(c) fixed-s points:")
    for r in fixed:
        print(f"  {r['arm']:>6} s={r['s']:<7} clip_t_new={r['clip_t_new']:.4f} "
              f"clip_t_old={r['clip_t_old']:.4f} lpips={r['lpips']:.4f} "
              f"pix_mse={r['pix_mse']:.5f}")
    print("\n(d) F_hat vs F_actual:")
    for r in fcmp:
        print(f"  k={r['k']} s={r['s']:<7} F_hat={r['mean_F_hat']:.4e} "
              f"F_actual={r['mean_F_actual']:.4e} ratio={r['mean_ratio']:.3f}")


if __name__ == "__main__":
    main()
