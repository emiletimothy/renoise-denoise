"""Paper tables/curve: V4 video metrics with NFE, and r3b robot success tables.

    python -m experiments.make_v4_r3_tables

Writes results/paper/tables/{t_video_metrics.tex, t_robot_longchunk.tex,
t_robot_budget.tex} and results/paper/figures/V4_clip_vs_lpips.{pdf,png}.
Video s = renoising strength (as logged in v4). Robot rows log preservation;
labels here use renoising strength = 1 - logged s.
"""

import collections
import glob
import json
import math
import os
import statistics as st

import yaml

ROOT = "results"
TAB = os.path.join(ROOT, "paper", "tables")
FIG = os.path.join(ROOT, "paper", "figures")
CFG = "external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml"


def load(pat):
    return [json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)
            if l.strip()]


def mse(v):
    return st.mean(v), (st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0)


# ------------------------------------------------------------------ video

def video():
    cfg = yaml.safe_load(open(CFG))
    fp, sp = cfg["first_pass"]["timesteps"], cfg["second_pass"]["timesteps"]

    def nfe(s):
        if s == 0.0:
            return None
        if s >= 1.0:
            return len(fp), len(sp)
        return len([t for t in fp if t <= s + 1e-4]), len(sp)

    R = load(os.path.join(ROOT, "v4_[0-9].jsonl"))
    key = lambda r: 0.0 if r["arm"] == "source" else \
        (1.0 if r["arm"] == "regen" else r["s"])
    g = collections.defaultdict(list)
    for r in R:
        g[key(r)].append(r)
    lab = {0.0: "0 (source)", 1.0: "1 (regen)"}
    rows, pts = [], []
    for s in sorted(g):
        v = g[s]
        n = nfe(s)
        cells = [lab.get(s, f"{s:.3f}"),
                 "--" if n is None else f"{n[0]}+{n[1]}"]
        stats = {}
        for m, f in (("clip_t_new", "{:.3f}"), ("clip_t_old", "{:.3f}"),
                     ("lpips", "{:.3f}"), ("pix_mse", "{:.4f}")):
            mu, se = mse([r[m] for r in v])
            stats[m] = mu
            cells.append("--" if (s == 0.0 and m in ("lpips", "pix_mse"))
                         else f"{f.format(mu)} \\scriptsize{{$\\pm${f.format(se)}}}")
        rows.append(" & ".join(cells) + r" \\")
        pts.append((s, stats))
    n_pairs = len({r["pair_id"] for r in R})
    n_seeds = len({r["seed"] for r in R})
    tex = (r"""% requires \usepackage{booktabs}
\begin{table}[t]\centering\small
\caption{Video renoise--denoise on LTX-Video (2B, distilled): metrics versus renoising strength $s$, mean $\pm$ s.e.\ over """
           f"{len(g[1.0])} clips ({n_pairs} edit pairs $\\times$ {n_seeds} seeds)"
           r""". NFE: denoiser calls in the first pass (at $2/3$ resolution) + refinement pass, from the distilled schedule. CLIP-T: ViT-L/14 image--text similarity averaged over 16 frames, to the new prompt $c'$ ($\uparrow$) and the original prompt $c$ ($\downarrow$). LPIPS (AlexNet) and pixel MSE against the source clip ($\downarrow$ = more faithful). $s{=}0$ is the source; $s{=}1$ is full regeneration under $c'$.}
\label{tab:video_metrics}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
$s$ & NFE & CLIP-T$\to c'$ $\uparrow$ & CLIP-T$\to c$ $\downarrow$ & LPIPS $\downarrow$ & pixel MSE $\downarrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    open(os.path.join(TAB, "t_video_metrics.tex"), "w").write(tex)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ed = [(s, d) for s, d in pts if s > 0]
    ax.plot([d["lpips"] for _, d in ed], [d["clip_t_new"] for _, d in ed],
            "o-", color="C0", label=r"RD ($0.725 \leq s < 1$)")
    s1 = [d for s, d in ed if s == 1.0][0]
    ax.plot([s1["lpips"]], [s1["clip_t_new"]], "s", color="C3", ms=8,
            label="regen ($s=1$)", zorder=5)
    src = [d for s, d in pts if s == 0.0][0]
    ax.axhline(src["clip_t_new"], color="gray", ls=":", lw=1,
               label="source ($s=0$)")
    offs = {0.725: (6, -10), 0.9094: (6, -10), 0.975: (-30, 6),
            0.9812: (6, -12), 0.9875: (-12, 7), 0.9937: (4, 6)}
    for s, d in ed:
        if s in offs:
            ax.annotate(f"{s:.3f}".rstrip("0"), (d["lpips"], d["clip_t_new"]),
                        textcoords="offset points", xytext=offs[s],
                        fontsize=7)
    ax.set_xlabel("LPIPS to source (lower = more faithful)")
    ax.set_ylabel(r"CLIP-T to new prompt $c'$")
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"V4_clip_vs_lpips.{ext}"), dpi=200)
    return pts


# ------------------------------------------------------------------ robots

ARM = [("nodist_full", "no disturbance", None),
       ("rd_s100", "keep old plan ($s{=}0$)", 0.0),
       ("rd_s80", "RD $s{=}0.2$", 0.2), ("rd_s60", "RD $s{=}0.4$", 0.4),
       ("rd_s40", "RD $s{=}0.6$", 0.6), ("rd_s20", "RD $s{=}0.8$", 0.8),
       ("replan", "replan ($s{=}1$)", 1.0), ("vanilla", "vanilla (no budget)", None)]


def react_nfe(r):
    if r["arm"] in ("replan", "vanilla", "nodist_full"):
        return 100 if r["arm"] == "replan" else None
    return {"rd_s100": 0, "rd_s80": 21, "rd_s60": 41, "rd_s40": 60,
            "rd_s20": 80}[r["arm"]]


def paired_tlift(a, b):
    """mean +- se of t_lift(a) - t_lift(b) over seeds where both lifted."""
    bb = {r["seed"]: r["t_lift"] for r in b}
    d = [r["t_lift"] - bb[r["seed"]] for r in a
         if r["t_lift"] is not None and bb.get(r["seed"]) is not None]
    return (mse(d) + (len(d),)) if len(d) > 1 else None


def robots():
    out = {}
    # long-chunk
    lines = []
    for env, name in (("pusht", "PushT"), ("lift", "Lift")):
        R = load(os.path.join(ROOT, "robotics", "r3b", f"longchunk_{env}_shard*.jsonl"))
        g = collections.defaultdict(list)
        for r in R:
            g[r["arm"]].append(r)
        lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{name}}}}} \\")
        for arm, lab, _ in ARM:
            if arm not in g:
                continue
            v = g[arm]
            k = sum(r["success"] for r in v)
            n = react_nfe(v[0])
            if env == "lift":
                lifted = [r["t_lift"] for r in v if r["t_lift"] is not None]
                tl = f"{st.mean(lifted):.1f}" if lifted else "--"
                p = paired_tlift(v, g["replan"]) if arm not in ("replan", "nodist_full") else None
                extra = tl + (f" ({p[0]:+.1f} $\\pm$ {p[1]:.1f})" if p else "")
            else:
                mu, se = mse([r["score"] for r in v])
                extra = f"{mu:.3f} $\\pm$ {se:.3f}"
            lines.append(f"{lab} & {'--' if n is None else n} & "
                         f"{k}/{len(v)} & {extra} \\\\")
            out[("longchunk", env, arm)] = (k, len(v))
        lines.append(r"\addlinespace")
    tex = (r"""% requires \usepackage{booktabs}
\begin{table}[t]\centering\small
\caption{Robotics, long open-loop chunks (50 seeds per arm; the object is relocated mid-episode and the reaction plan is issued 2 steps later). NFE: denoising steps of the reaction plan. Last column: PushT, max block coverage (mean $\pm$ s.e.); Lift, mean first step at which the cube is 4\,cm above its start, with the paired difference to replan in parentheses (seeds where both lifted). Renoising strength $s{=}0$ keeps the old plan; $s{=}1$ is a fresh plan.}
\label{tab:robot_longchunk}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccl@{}}
\toprule
Arm & NFE & Success & Coverage / time-to-lift \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    open(os.path.join(TAB, "t_robot_longchunk.tex"), "w").write(tex)

    # budget
    B = [7.0, 10.0, 20.0]
    lines = []
    for env, name in (("pusht", "PushT"), ("lift", "Lift")):
        R = load(os.path.join(ROOT, "robotics", "r3b", f"budget_{env}_shard*.jsonl"))
        g = collections.defaultdict(list)
        for r in R:
            g[(r["arm"], r["budget"])].append(r)
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{name}}}}} \\")
        for arm, lab, _ in ARM:
            if arm in ("nodist_full", "rd_s100"):
                continue
            cells = []
            for b in B:
                v = g.get((arm, None if arm == "vanilla" else b))
                if not v:
                    cells += ["", ""]
                    continue
                if arm == "vanilla" and b != B[0]:
                    cells += ["", ""]
                    continue
                k = sum(r["success"] for r in v)
                if env == "lift":
                    lifted = [r["t_lift"] for r in v if r["t_lift"] is not None]
                    second = f"{st.mean(lifted):.0f}" if lifted else "--"
                else:
                    second = f"{st.mean(r['score'] for r in v):.2f}"
                cells += [f"{k}/{len(v)}", second]
                out[("budget", env, arm, b)] = (k, len(v))
            lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    tex = (r"""% requires \usepackage{booktabs}
\begin{table*}[t]\centering\small
\caption{Robotics, fixed compute budget: each arm spends at most $B$ denoising steps per environment step (a plan costing $N$ steps is issued every $\lceil N/B\rceil$ steps; cheap RD updates cannot always use the full budget). 50 seeds per cell. Second column per budget: PushT, mean max block coverage; Lift, mean first step at which the cube is 4\,cm above its start (over episodes that reached it). Vanilla replans every 8 steps with no budget ($\approx$12.5--12.7 NFE/step).}
\label{tab:robot_budget}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{2}{c}{$B=7$} & \multicolumn{2}{c}{$B=10$} & \multicolumn{2}{c}{$B=20$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Arm & Success & Cov./$t_\text{lift}$ & Success & Cov./$t_\text{lift}$ & Success & Cov./$t_\text{lift}$ \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
    open(os.path.join(TAB, "t_robot_budget.tex"), "w").write(tex)
    return out


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    for s, d in video():
        print("video", s, {k: round(v, 4) for k, v in d.items()})
    for k, v in robots().items():
        print("robot", k, v)
