"""Language paper table/figure: uniform vs confidence-ranked erasure + perplexity.

    /tmp/framesenv/bin/python -m experiments.make_lang_ablation

Inputs: results/paper/lang_metrics.jsonl (uniform, l1v), results/language/rd_sweep_confidence/l1c_metrics.jsonl
(confidence, l1c), results/language/rd_sweep_uniform/perplexity/l1v_ppl_s*.metrics.jsonl (Qwen2.5-0.5B perplexity).
Seed 0, restricted to (source, pair) present in both sweeps. Rows log
preservation s; labels use renoising strength = 1 - s.
Writes results/paper/tables/t_lang_erasure_ppl.tex,
results/paper/figures/L1_erasure_ablation.{pdf,png}, t_lang_ar.tex (single-edit
AR rewrite baseline vs RD) and t_lang_stream.tex (sequential updates: RD,
regeneration with previous text in prompt, AR rewrite).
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


def load(pat):
    return [json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)
            if l.strip()]


def mse(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    return st.mean(v), (st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0)


def f(m, d=3):
    return "--" if math.isnan(m[0]) else f"{m[0]:.{d}f}\\,{{\\scriptsize$\\pm${m[1]:.{d}f}}}"


def key(r):
    return r["source_id"], r["pair_id"]


def main():
    uni = [r for r in load(os.path.join(ROOT, "paper", "lang_metrics.jsonl"))
           if r["seed"] == 0]
    con = [r for r in load(os.path.join(ROOT, "language", "rd_sweep_confidence", "l1c_metrics.jsonl"))
           if r["seed"] == 0]
    common = set(map(key, uni)) & set(map(key, con))
    ppl = [r for r in load(os.path.join(ROOT, "language", "rd_sweep_uniform", "perplexity", "l1v_ppl_s*.metrics.jsonl"))
           if r.get("seed") == 0 and key(r) in common]

    def group(rows):
        g = collections.defaultdict(list)
        for r in rows:
            if key(r) in common:
                g[("regen", None) if r["arm"] == "regen"
                  else ("rd", round(1 - r["s"], 1))].append(r)
        return g

    gu, gc, gp = group(uni), group(con), group(ppl)
    # regen rows repeat in every file; dedupe by (source, pair)
    for g in (gu, gc, gp):
        g[("regen", None)] = list({key(r): r for r in g[("regen", None)]}
                                  .values())
    src_ppl = mse([r["m_ppl"] for r in gp[("rd", 0.0)]])

    def stat(g, k, col, sent=False):
        rows = [r for r in g.get(k, []) if not sent or "sent" in r["pair_id"]]
        return mse([r.get(col) for r in rows]) if rows else (float("nan"), 0)

    keys = [("rd", s) for s in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
                                0.9, 1.0]] + [("regen", None)]
    lines = []
    for k in keys:
        lab = "regen (src in prompt)" if k[0] == "regen" else f"{k[1]:.1f}"
        nfe_u = stat(gu, k, "nfe")[0]
        nfe_c = stat(gc, k, "nfe")[0]
        lines.append(" & ".join([
            lab, f"{nfe_u:.1f} / {nfe_c:.1f}",
            f(stat(gu, k, "f1_src")), f(stat(gc, k, "f1_src")),
            f(stat(gu, k, "p_target", True)), f(stat(gc, k, "p_target", True)),
            f(stat(gp, k, "m_ppl"), 1)]) + r" \\")
    n = len(common)
    tex = rf"""\begin{{table*}}[t]
\centering
\small
\begin{{tabular}}{{lcccccc}}
\toprule
 & NFE & \multicolumn{{2}}{{c}}{{token F1 to source $\uparrow$}} & \multicolumn{{2}}{{c}}{{$p_\text{{target}}$ (sentiment edits) $\uparrow$}} & PPL \\
\cmidrule(lr){{3-4}}\cmidrule(lr){{5-6}}
$s$ & unif.\ / conf. & uniform & confidence & uniform & confidence & uniform \\
\midrule
0 (source) & 0 & 1.000 & 1.000 & -- & -- & {src_ppl[0]:.1f}\,{{\scriptsize$\pm${src_ppl[1]:.1f}}} \\
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\caption{{Uniform vs.\ confidence-ranked erasure for LLaDA-8B renoise--denoise ($s$ = masking probability; $s{{=}}1$ masks every source token). Mean $\pm$ s.e.\ over {n} (source, edit) pairs, seed 0; $p_\text{{target}}$ is the DistilBERT SST-2 probability of the target sentiment, over sentiment edits only. PPL is Qwen2.5-0.5B perplexity of the output (uniform erasure only); the row $s{{=}}0$ is the unedited source. Regeneration denoises a fully masked canvas with the source appended to the instruction.}}
\label{{tab:lang_erasure_ppl}}
\end{{table*}}
"""
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, "t_lang_erasure_ppl.tex"), "w") as fo:
        fo.write(tex)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rd = [k for k in keys if k[0] == "rd"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for g, lab, mk in ((gu, "uniform", "o"), (gc, "confidence-ranked", "s")):
        x = [stat(g, k, "f1_src")[0] for k in rd]
        y = [stat(g, k, "p_target", True)[0] for k in rd]
        ax[0].plot(x, y, marker=mk, label=lab)
        if g is gu:
            for k, xi, yi in zip(rd, x, y):
                ax[0].annotate(f"{k[1]:.1f}", (xi, yi), fontsize=7,
                               xytext=(3, 3), textcoords="offset points")
    ax[0].scatter([stat(gu, ("regen", None), "f1_src")[0]],
                  [stat(gu, ("regen", None), "p_target", True)[0]],
                  marker="*", s=140, zorder=5, c="C2",
                  label="regen (src in prompt)")
    ax[0].set_xlabel("token F1 to source (faithfulness)")
    ax[0].set_ylabel(r"$p_\mathrm{target}$ (sentiment edits)")
    ax[0].legend(fontsize=7)
    ss = [k[1] for k in rd]
    pm = [stat(gp, k, "m_ppl") for k in rd]
    ax[1].errorbar(ss, [m for m, _ in pm], yerr=[e for _, e in pm],
                   marker="o", label="RD (uniform)")
    ax[1].axhline(stat(gp, ("regen", None), "m_ppl")[0], ls="--", c="C2",
                  label="regen")
    ax[1].axhline(src_ppl[0], ls=":", c="gray", label="source")
    ax[1].set_xlabel("renoising strength $s$")
    ax[1].set_ylabel("perplexity (Qwen2.5-0.5B)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"L1_erasure_ablation.{ext}"), dpi=200)
    print(tex)


def ar_table():
    uni = [r for r in load(os.path.join(ROOT, "paper", "lang_metrics.jsonl"))
           if r["seed"] == 0]
    ar = load(os.path.join(ROOT, "language", "ar_rewrite_single_edit", "l1_ar_metrics.jsonl"))
    common = set(map(key, ar)) & set(map(key, uni))

    def row(lab, rows, nfe):
        rows = [r for r in rows if key(r) in common]
        sent = [r for r in rows if "sent" in r["pair_id"]]
        return " & ".join([lab, nfe, f(mse([r["f1_src"] for r in rows])),
                           f(mse([r["p_target"] for r in sent]))]) + r" \\"

    lines = []
    for s in (0.2, 0.4, 0.5, 0.6, 0.8, 0.9):
        rows = [r for r in uni if r["arm"] == "rd" and round(1 - r["s"], 1) == s]
        lines.append(row(f"LLaDA RD, $s{{=}}{s:g}$", rows,
                         f"{mse([r['nfe'] for r in rows if key(r) in common])[0]:.1f}"))
    rg = list({key(r): r for r in uni if r["arm"] == "regen"}.values())
    lines.append(row("LLaDA regen (src in prompt)", rg,
                     f"{mse([r['nfe'] for r in rg if key(r) in common])[0]:.1f}"))
    lines.append(r"\midrule")
    lines.append(row("AR rewrite (Qwen2.5-7B-Instruct)", ar, "AR"))
    tex = rf"""\begin{{table}}[t]
\centering
\small
\begin{{tabular}}{{lccc}}
\toprule
Method & NFE & token F1 to source $\uparrow$ & $p_\text{{target}}$ $\uparrow$ \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\caption{{Single-edit comparison with an autoregressive rewrite baseline (greedy decoding, one pass, source in the prompt). Mean $\pm$ s.e.\ over {len(common)} (source, edit) pairs, seed 0 for LLaDA; $p_\text{{target}}$ over sentiment edits only. The AR model is a separate instruction-tuned LLM; its cost is one forward pass per generated token and is not comparable to LLaDA NFE.}}
\label{{tab:lang_ar}}
\end{{table}}
"""
    with open(os.path.join(TAB, "t_lang_ar.tex"), "w") as fo:
        fo.write(tex)
    print(tex)


def stream_table():
    import sys
    sys.path.insert(0, ".")
    from rdlang.metrics import token_f1
    rd = [r for r in load(os.path.join(ROOT, "language", "streams", "rd_s0.3_0.5_0.7", "l3b_shard*.jsonl"))
          if r["arm"] != "regen"]
    rg = load(os.path.join(ROOT, "language", "streams", "regen_fixed", "l3c_shard*.jsonl"))
    ar = load(os.path.join(ROOT, "language", "streams", "ar_rewrite", "l3_ar.jsonl"))
    first = {(r["stream_id"], r["seed"]): r["output_text"]
             for r in ar if r["tau"] == 0}
    for r in ar:
        if r["tau"] > 0:
            r["m_f1_prev"] = token_f1(r["source_text"], r["output_text"])
            r["m_f1_c0"] = token_f1(first[(r["stream_id"], r["seed"])],
                                    r["output_text"])

    def row(lab, rows, nfe=True):
        rows = [r for r in rows if r["tau"] > 0]
        return " & ".join([
            lab, f(mse([r["m_f1_prev"] for r in rows])),
            f(mse([r["m_f1_c0"] for r in rows])),
            f"{mse([len(r['output_text'].split()) for r in rows])[0]:.0f}",
            f"{mse([r['nfe'] for r in rows])[0]:.1f}" if nfe else "AR",
            str(len({(r['stream_id'], r['seed']) for r in rows}))]) + r" \\"

    lines = []
    for arm in sorted({r["arm"] for r in rd}, reverse=True):
        s = 1 - int(arm.split("_s")[1]) / 100
        lines.append(row(f"LLaDA RD, $s{{=}}{s:.1f}$",
                         [r for r in rd if r["arm"] == arm]))
    lines.append(row("LLaDA regen (prev.\\ text in prompt)", rg))
    lines.append(row("AR rewrite (Qwen2.5-7B-Instruct)", ar, nfe=False))
    tex = rf"""\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lccccc}}
\toprule
 & F1$\to$prev $\uparrow$ & F1$\to$first $\uparrow$ & words & NFE/update & streams \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\caption{{Sequential text updates (16 streams of 4--5 instructions after an initial generation). Continuity only: token F1 of each update's output to the previous output and to the stream's first output, averaged over updates (mean $\pm$ s.e.). LLaDA arms use seeds 0--1 (32 stream runs); AR uses one greedy run per stream. These metrics do not measure whether an update was carried out.}}
\label{{tab:lang_stream}}
\end{{table}}
"""
    with open(os.path.join(TAB, "t_lang_stream.tex"), "w") as fo:
        fo.write(tex)
    print(tex)


if __name__ == "__main__":
    import sys
    if "--ar" in sys.argv:
        ar_table()
        stream_table()
    else:
        main()
