"""Paper tables/figure from the video_metrics2 outputs.

    /tmp/framesenv/bin/python -m experiments.make_video_extra

Writes results/paper/tables/{t_video_metrics2, t_video_swap, t_video_window,
t_video_stream}.tex and results/paper/figures/V4_rd_vs_swap.{pdf,png}.
Video s = renoising strength = the LTX noise level sigma the source latent is
noised to (s=0 source, s=1 regeneration). NFE = first-pass steps with
sigma <= s plus the 3-step refinement pass.
"""

import collections
import glob
import json
import math
import os
import statistics as st

ROOT = "results"
TAB = os.path.join(ROOT, "paper", "tables")
FIG = os.path.join(ROOT, "paper", "figures")
FIRST = [1.0, 0.9937, 0.9875, 0.9812, 0.975, 0.9094, 0.725]
REFINE = 3


def load(pat):
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, pat)))
            for l in open(f) if l.strip()]


def mse(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    if not v:
        return float("nan"), 0.0
    return st.mean(v), (st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0)


def f(m, d=3):
    if math.isnan(m[0]):
        return "--"
    return f"{m[0]:.{d}f}\\,{{\\scriptsize$\\pm${m[1]:.{d}f}}}"


def nfe(s):
    if s == 0:
        return "0"
    return f"{sum(x <= s + 1e-9 for x in FIRST)}+{REFINE}"


def lab(s):
    return {0.0: "0 (source)", 1.0: "1 (regen)"}.get(s, f"{s:g}")


def by_s(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["s"]].append(r)
    return g


def write(name, tex):
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, name), "w") as fo:
        fo.write(tex)
    print("wrote", name)


def metrics2(main, near):
    cols = ["clip_t_new", "clip_t_new_min", "lpips", "dino_dist",
            "dino_var", "raft_warp_err"]
    body = []
    for title, rows in (("15 main pairs $\\times$ 3 seeds", main),
                        ("9 near-field pairs $\\times$ 3 seeds", near)):
        body.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{title}}}}} \\")
        g = by_s(rows)
        for s in sorted(g):
            d = [3, 3, 3, 3, 4, 4]
            body.append(" & ".join(
                [lab(s), nfe(s)] + [f(mse([r.get(c) for r in g[s]]), k)
                                    for c, k in zip(cols, d)]) + r" \\")
        body.append(r"\midrule")
    body = body[:-1]
    write("t_video_metrics2.tex", rf"""\begin{{table*}}[t]
\centering
\small
\begin{{tabular}}{{lccccccc}}
\toprule
$s$ & NFE & CLIP-T$\to c'$ $\uparrow$ & worst-frame CLIP-T $\uparrow$ & LPIPS $\downarrow$ & DINOv2 dist.\ $\downarrow$ & DINO frame var. & warp err. \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\caption{{Extended video metrics for renoise--denoise on LTX-Video (mean $\pm$ s.e.\ over clips). CLIP-T (ViT-L/14) to the new prompt is averaged over 16 frames; worst-frame CLIP-T is the minimum over those frames. LPIPS (AlexNet) and DINOv2-base CLS distance ($1-\cos$, per frame) are measured against the source clip. Temporal consistency: DINO frame var.\ is the mean $1-\cos$ between consecutive-frame DINOv2 embeddings; warp err.\ is the mean $L_1$ error (pixels in $[0,1]$) after warping each frame onto the next with RAFT backward flow, excluding occluded pixels (forward--backward check). All metrics read the stored mp4s with the same loader, so the source row is $0$ by construction; every edited clip also passes through the VAE and the refinement pass, which accounts for part of the distance even at the lowest $s$. NFE: first-pass + refinement steps; first-pass steps run at $2/3$ resolution.}}
\label{{tab:video_metrics2}}
\end{{table*}}
""")


def swap(main, near, smain, snear):
    sig = [0.9094, 0.975, 0.9937]
    body = []
    for title, rd, sw in (("main pairs", main, smain),
                          ("near-field pairs", near, snear)):
        for seeds, tag in ((None, "all seeds"), (0, "seed 0")):
            for x in sig:
                a = [r for r in rd if r["s"] == x
                     and (seeds is None or r["seed"] == seeds)]
                b = [r for r in sw if r["sigma_swap"] == x
                     and (seeds is None or r["seed"] == seeds)]
                body.append(" & ".join(
                    [f"{title}, {tag}" if x == sig[0] else "", f"{x:g}",
                     nfe(x), f"{len(FIRST)}+{REFINE}"]
                    + [f(mse([r[c] for r in a])) for c in
                       ("clip_t_new", "lpips", "dino_dist")]
                    + [f(mse([r[c] for r in b])) for c in
                       ("clip_t_new", "lpips", "dino_dist")]) + r" \\")
            body.append(r"\midrule")
    body = body[:-1]
    write("t_video_swap.tex", rf"""\begin{{table*}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{llcccccccc}}
\toprule
 & & \multicolumn{{2}}{{c}}{{NFE}} & \multicolumn{{3}}{{c}}{{renoise--denoise}} & \multicolumn{{3}}{{c}}{{conditioning swap}} \\
\cmidrule(lr){{3-4}}\cmidrule(lr){{5-7}}\cmidrule(lr){{8-10}}
 & $\sigma$ & RD & swap & CLIP-T $\uparrow$ & LPIPS $\downarrow$ & DINO $\downarrow$ & CLIP-T $\uparrow$ & LPIPS $\downarrow$ & DINO $\downarrow$ \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\caption{{Renoise--denoise vs.\ conditioning swap at matched noise level $\sigma$ (mean $\pm$ s.e.\ over clips). RD noises the source latent to $\sigma$ and denoises the remaining schedule under the new prompt. The swap baseline generates from noise under the original prompt for the schedule steps above $\sigma$ and under the new prompt for the steps at or below $\sigma$, so it always runs the full schedule. CLIP-T is to the new prompt; LPIPS and DINOv2 distance are to the source clip. Sources were generated with seed 0, so the seed-0 swap runs share the source's initial noise (swap's most favourable case).}}
\label{{tab:video_swap}}
\end{{table*}}
""")
    return sig


def window(v3, v4w):
    cols = ["pre_lpips", "pre_dino_dist", "post_lpips", "post_dino_dist",
            "post_clip_t_new", "post_clip_t_min"]
    body = [r"\multicolumn{7}{l}{\emph{segment-localized field (frames $\ge 48$ editable), conditioning strength of the edited segment}} \\"]
    g = by_s(v3)
    for s in sorted(g, reverse=True):
        body.append(" & ".join([f"{s:g}"] + [f(mse([r[c] for r in g[s]]))
                                             for c in cols]) + r" \\")
    body.append(r"\midrule")
    body.append(r"\multicolumn{7}{l}{\emph{uniform renoise--denoise, renoising strength $s$}} \\")
    g = by_s(v4w)
    for s in sorted(g):
        body.append(" & ".join([lab(s)] + [f(mse([r[c] for r in g[s]]))
                                           for c in cols]) + r" \\")
    write("t_video_window.tex", rf"""\begin{{table*}}[t]
\centering
\small
\begin{{tabular}}{{lcccccc}}
\toprule
 & \multicolumn{{2}}{{c}}{{prefix, frames 0--47 (vs.\ source)}} & \multicolumn{{4}}{{c}}{{suffix, frames 48--96}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-7}}
 & LPIPS $\downarrow$ & DINO $\downarrow$ & LPIPS & DINO & CLIP-T$\to c'$ $\uparrow$ & worst-frame CLIP-T $\uparrow$ \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\caption{{Segment-localized editing (15 pairs, seed 0; mean $\pm$ s.e.). The field keeps frames 0--47 as a hard conditioning item and conditions frames 48--96 on the source at the given strength (higher = more preserved), using LTX-Video's native conditioning API. Uniform RD renoises every frame to $s$. The field keeps the prefix closer to the source than any uniform RD setting (its residual prefix LPIPS comes from the VAE round trip), but at no tested strength does its suffix move toward the new prompt (the source's suffix CLIP-T is 0.219).}}
\label{{tab:video_window}}
\end{{table*}}
""")


def stream(v2b):
    g = collections.defaultdict(list)
    for r in v2b:
        g[(r["arm"], r["tau"])].append(r)
    taus = sorted({t for _, t in g})
    body = []
    for t in taus:
        row = ["first prompt" if t == 0 else f"update {t}"]
        for arm in ("rd", "regen"):
            rows = g[(arm, t)]
            row += [f(mse([r.get("clip_t_new") for r in rows])),
                    f(mse([r.get("lpips") for r in rows]))]
        body.append(" & ".join(row) + r" \\")
    n = len({r["stream_id"] for r in v2b})
    write("t_video_stream.tex", rf"""\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lcccc}}
\toprule
 & \multicolumn{{2}}{{c}}{{RD, $s{{=}}0.975$ (3+3 NFE)}} & \multicolumn{{2}}{{c}}{{regen (7+3 NFE)}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
 & CLIP-T $\uparrow$ & LPIPS$\to$prev $\downarrow$ & CLIP-T $\uparrow$ & LPIPS$\to$prev $\downarrow$ \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\caption{{Sequential prompt updates on video ({n} streams, seed 0; mean $\pm$ s.e.). Each update's prompt accumulates all previous instructions. RD renoises the previous clip to $s{{=}}0.975$; regeneration samples from scratch under the accumulated prompt. CLIP-T is to the accumulated prompt; LPIPS is to the previous update's clip.}}
\label{{tab:video_stream}}
\end{{table*}}
""".replace(r"\end{table*}", r"\end{table}"))


def figure(main, near, smain, snear, sig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for ax, (title, rd, sw) in zip(axes, (("15 main pairs", main, smain),
                                          ("9 near-field pairs", near, snear))):
        g = by_s(rd)
        ss = [s for s in sorted(g) if 0 < s < 1]
        x = [mse([r["lpips"] for r in g[s]])[0] for s in ss]
        y = [mse([r["clip_t_new"] for r in g[s]])[0] for s in ss]
        ax.plot(x, y, "o-", label="renoise--denoise")
        for s, xi, yi in zip(ss, x, y):
            if s in (0.725, 0.9094, 0.975, 0.9937):
                ax.annotate(f"{s:g}", (xi, yi), fontsize=7, xytext=(-6, 6),
                            textcoords="offset points", ha="right")
        xs = [mse([r["lpips"] for r in sw if r["sigma_swap"] == s])[0]
              for s in sig]
        ys = [mse([r["clip_t_new"] for r in sw if r["sigma_swap"] == s])[0]
              for s in sig]
        ax.plot(xs, ys, "^--", c="C3", label="conditioning swap")
        for s, xi, yi in zip(sig, xs, ys):
            ax.annotate(f"{s:g}", (xi, yi), fontsize=7, c="C3",
                        xytext=(4, -8), textcoords="offset points")
        for s, mk, c, l in ((1.0, "s", "k", "regeneration"),
                            (0.0, "D", "gray", "source")):
            ax.scatter([mse([r["lpips"] for r in g[s]])[0]],
                       [mse([r["clip_t_new"] for r in g[s]])[0]],
                       marker=mk, c=c, zorder=5, label=l)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("LPIPS to source $\\downarrow$")
        ax.set_ylabel("CLIP-T to new prompt $\\uparrow$")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"V4_rd_vs_swap.{ext}"), dpi=200)


def main():
    main_ = load("v4_metrics2_shard*.jsonl")
    near = load("v4n_metrics2_shard*.jsonl")
    smain = load("v5swap_metrics2_shard*.jsonl")
    snear = load("v5swapn_metrics2_shard*.jsonl")
    metrics2(main_, near)
    sig = swap(main_, near, smain, snear)
    window(load("v3_window_metrics_shard*.jsonl"),
           load("v4_window_metrics_shard*.jsonl"))
    stream(load("v2b_metrics2_shard*.jsonl"))
    figure(main_, near, smain, snear, sig)


if __name__ == "__main__":
    main()
