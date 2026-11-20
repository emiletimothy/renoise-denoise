"""Cost of Algorithm 2 (with/without early stop) in NFE and seconds.

    /tmp/plotenv/bin/python -m experiments.make_v4_cost_table

Inputs: results/v4_cost_main.jsonl (exact offline replay, experiments.v4_cost)
and results/v4_timing_<gpu>.jsonl (experiments.v4_timing). Seconds use median
per-call times: probe (as implemented: re-encodes prompt and source per call)
and probe forward only (lower bound for a selector that encodes once), RD
edit at each grid s, and regeneration. Writes
results/paper/tables/t_video_selector_cost.tex. Adds a second pair of seconds
columns when results/v4_timing_a100.jsonl is present.
"""

import json
import os
import statistics as st

ROOT = "results"
GRID = [0.725, 0.9094, 0.975, 0.9812, 0.9875, 0.9937]
TARGETS = [0.994, 0.97, 0.92, 0.88, 0.66, 0.0]


def timing(gpu):
    f = os.path.join(ROOT, f"v4_timing_{gpu}.jsonl")
    if not os.path.exists(f):
        return None
    T = [json.loads(l) for l in open(f)]
    med = lambda op, s=None, f="wall_s": st.median(
        r[f] for r in T if r["op"] == op and (s is None or r["s"] == s))
    trd = {k + 1: med("rd", s) for k, s in enumerate(GRID)}
    trd[0] = 0.0
    return dict(name=T[0]["gpu"].replace("NVIDIA ", ""), tp=med("probe"),
                tpf=med("probe", f="fwd_s"), trd=trd, treg=med("regen"))


def main(gpus=("h200", "a100")):
    times = [t for g in gpus if (t := timing(g))]
    names = " and ".join(t["name"] for t in times)

    C = [json.loads(l) for l in open(os.path.join(ROOT, "v4_cost_main.jsonl"))]
    by = {}
    for r in C:
        by.setdefault(r["lam"], {})[r["policy"]] = r
    lams = sorted(by)
    rows = []
    for tgt in TARGETS:
        lam = min(lams, key=lambda l: (abs(by[l]["full"]["mean_s_star"] - tgt), l))
        rows.append((lam, by[lam]))

    def secs(r, t, per_probe):
        n = r["n"]
        exe = sum(v * t["trd"][int(k)] for k, v in r["k_hist"].items()) / n
        return r["mean_probe_nfe"] * per_probe + exe

    n = 2 * len(times)
    cmid = "".join(rf"\cmidrule(lr){{{6 + 2*i}-{7 + 2*i}}}"
                   for i in range(len(times)))
    gpu_head = "".join(
        rf" & \multicolumn{{2}}{{c}}{{{t['name']}: impl / fwd-only}}"
        for t in times)
    lines = []
    for lam, d in rows:
        cells = [f"{lam:.1e}", f"{d['full']['mean_s_star']:.3f}"]
        for pol in ("full", "m2", "m1"):
            cells.append(f"{d[pol]['mean_total_nfe']:.1f}")
        for t in times:
            for pol in ("full", "m1"):
                cells.append(f"{secs(d[pol], t, t['tp']):.2f} / "
                             f"{secs(d[pol], t, t['tpf']):.2f}")
        lines.append(" & ".join(cells) + r" \\")
    regen_secs = " & ".join(f"{t['treg']:.2f}" for t in times)
    rd_secs = " & ".join(f"{t['trd'][3]:.2f}" for t in times)
    caps = "; ".join(
        rf"{t['name']}: probes {t['tp']:.2f}\,s ({t['tpf']:.3f}\,s "
        rf"forward-only), RD {t['trd'][1]:.2f}--{t['trd'][6]:.2f}\,s, "
        rf"regen {t['treg']:.2f}\,s" for t in times)
    tex = rf"""\begin{{table*}}[t]
\centering
\small
\begin{{tabular}}{{l{(5 + n) * "c"}}}
\toprule
 & & \multicolumn{{3}}{{c}}{{total NFE (probes + update)}} & \multicolumn{{{n}}}{{c}}{{seconds: as implemented / forward-only}} \\
\cmidrule(lr){{3-5}}{cmid}
$\lambda$ & mean $s^*$ & full grid & $m{{=}}2$ & $m{{=}}1${gpu_head} \\
\midrule
{chr(10).join(lines)}
\midrule
\multicolumn{{2}}{{l}}{{regeneration ($s{{=}}1$)}} & \multicolumn{{3}}{{c}}{{10}} & \multicolumn{{{n}}}{{c}}{{{regen_secs}}} \\
\multicolumn{{2}}{{l}}{{RD at fixed $s{{=}}0.975$}} & \multicolumn{{3}}{{c}}{{6}} & \multicolumn{{{n}}}{{c}}{{{rd_secs}}} \\
\bottomrule
\end{{tabular}}
\caption{{Cost of selecting the renoising strength with Algorithm 2 on LTX-Video (15 pairs $\times$ 3 seeds). Probing a grid point costs two single-step evaluations ($\hat x_1$ under $c'$ and $c$); candidates are probed in increasing $s$, and early stopping halts after $m$ consecutive increases of $\hat J$. NFE counts are exact replays of the logged probes; the update then runs the schedule steps at or below $s^*$ plus the 3-step refinement pass ($s^*{{=}}0$ keeps the source at no cost). Seconds combine these counts with median per-call times measured on {names} (5 clips $\times$ 3 repeats, 97 frames at $768{{\times}}512$): probes as implemented re-encode the prompt and source per call; forward-only is a lower bound for a selector that encodes once. {caps}. First-pass evaluations run at $2/3$ resolution and are about $3\times$ cheaper than refinement evaluations, so NFE overstates the probe overhead.}}
\label{{tab:video_selector_cost}}
\end{{table*}}
"""
    os.makedirs(os.path.join(ROOT, "paper", "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "paper", "tables",
                           "t_video_selector_cost.tex"), "w") as fo:
        fo.write(tex)
    for t in times:
        print(t["name"], "probe", round(t["tp"], 2), "fwd", round(t["tpf"], 3),
              "rd", {s: round(t["trd"][i + 1], 2)
                     for i, s in enumerate(GRID)},
              "regen", round(t["treg"], 2))
    print(tex)


if __name__ == "__main__":
    main()
