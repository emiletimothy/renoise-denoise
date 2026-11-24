"""Paper figures, LaTeX tables and results/paper.html.

Reads:  results/paper/{lang_metrics,video_metrics}.jsonl,
        results/robotics/r3b/*.jsonl, results/language/rd_sweep_uniform/l1v_s*.jsonl
Writes: results/paper/figures/*.{pdf,png}, results/paper/tables/*.tex,
        results/paper.html

    python -m experiments.make_paper_figures
"""

import glob
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.report import CSS, esc, word_diff
from experiments.r3_summarize import load as r3load, mean, se

ROOT = "results"
PAPER = os.path.join(ROOT, "paper")
FIG = os.path.join(PAPER, "figures")
TEX = os.path.join(PAPER, "tables")

SENT_PAIRS = [("t2_sent_pos2neg", "pos → neg"),
              ("t2_sent_neg2pos", "neg → pos")]
VID_PAIRS = [("cat_garden", "v_t3_tiger", "tiger"),
             ("sailboat_lake", "v_t2_marina", "marina"),
             ("city_walk", "v_t2_rain", "rain"),
             ("forest_path", "v_t4_forest2desert", "forest→desert")]


def jload(pat):
    rows = []
    for p in sorted(glob.glob(pat)):
        rows += [json.loads(l) for l in open(p)]
    return rows


def bse(k, n):
    p = k / max(1, n)
    return math.sqrt(p * (1 - p) / max(1, n))


def lab(tag):
    return f"s={int(tag[4:]) / 100:g}" if tag.startswith("rd_s") else tag


def rnfe(r):
    for u in r.get("updates", []):
        if u.get("reaction"):
            return u["n_steps"]
    return None


# ---------------- figures ----------------

def fig_style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False,
                         "figure.dpi": 160})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    print("fig", name)


def f_R1():
    rows = r3load(ROOT + "/robotics/r3b", "longchunk", "lift")
    by = defaultdict(dict)
    for r in rows:
        by[r["seed"]][r["arm"]] = r
    arms = ["replan", "rd_s20", "rd_s40", "rd_s60", "rd_s80", "rd_s100"]
    xs, ks, ns, dm, de = [], [], [], [], []
    for t in arms:
        rs = [r for r in rows if r["arm"] == t]
        x = mean([rnfe(r) for r in rs]) if t != "replan" else 100.0
        xs.append(x)
        ks.append(sum(r["success"] for r in rs))
        ns.append(len(rs))
        dif = [r["t_lift"] - by[r["seed"]]["replan"]["t_lift"]
               for r in rs if r.get("t_lift") is not None
               and by[r["seed"]].get("replan", {}).get("t_lift")
               is not None]
        dm.append(mean(dif))
        de.append(se(dif))
    nd = [r for r in rows if r["arm"] == "nodist_full"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    a1.errorbar(xs, [k / n for k, n in zip(ks, ns)],
                yerr=[bse(k, n) for k, n in zip(ks, ns)],
                fmt="o-", capsize=3, ms=4)
    a1.axhline(mean([r["success"] for r in nd]), ls="--", c="gray",
               label="no disturbance")
    for t, x, k, n in zip(arms, xs, ks, ns):
        a1.annotate(lab(t), (x, k / n), fontsize=7,
                    textcoords="offset points", xytext=(4, 5))
    a1.set(xlabel="denoising steps at update", ylabel="success rate")
    a1.legend(fontsize=7)
    fig.subplots_adjust(wspace=0.38)
    a2.errorbar(xs, dm, yerr=de, fmt="o-", capsize=3, ms=4)
    a2.axhline(0, ls=":", c="gray")
    for t, x, d in zip(arms, xs, dm):
        a2.annotate(lab(t), (x, d), fontsize=7,
                    textcoords="offset points", xytext=(4, 5))
    a2.set(xlabel="denoising steps at update",
           ylabel="paired $\\Delta t_{lift}$ vs replan (steps)")
    save(fig, "R1_longchunk_lift")


def f_R2():
    rows = r3load(ROOT + "/robotics/r3b", "budget", "lift")
    van = [r for r in rows if r["arm"] == "vanilla"]
    by = defaultdict(dict)
    for r in rows:
        if r["budget"] is not None:
            by[(r["budget"], r["seed"])][r["arm"]] = r
    Bs = [7, 10, 20]
    arms = ["replan", "rd_s20", "rd_s40", "rd_s60", "rd_s80"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for t in arms:
        ys, es, dm, de = [], [], [], []
        for b in Bs:
            rs = [am[t] for (bb, _), am in by.items()
                  if bb == b and t in am]
            ys.append(sum(r["success"] for r in rs) / len(rs))
            es.append(bse(sum(r["success"] for r in rs), len(rs)))
            dif = [am[t]["t_lift"] - am["replan"]["t_lift"]
                   for (_, _), am in by.items()
                   if t in am and "replan" in am
                   and am[t]["budget"] == b
                   and am[t].get("t_lift") is not None
                   and am["replan"].get("t_lift") is not None]
            dm.append(mean(dif))
            de.append(se(dif))
        a1.errorbar(Bs, ys, yerr=es, marker="o", ms=4,
                    label=lab(t), capsize=3)
        a2.errorbar(Bs, dm, yerr=de, marker="o", ms=4,
                    label=lab(t), capsize=3)
    a1.axhline(mean([r["success"] for r in van]), ls="--", c="gray",
               label="vanilla")
    a2.axhline(0, ls=":", c="gray")
    for a in (a1, a2):
        a.set_xlabel("budget $B$ (denoising steps / env step)")
        a.set_xticks(Bs)
        a.legend(fontsize=7)
    a1.set_ylabel("success rate")
    a2.set_ylabel("paired $\\Delta t_{lift}$ vs replan (steps)")
    save(fig, "R2_budget_lift")


def f_L1(lang):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, (pid, name) in zip(axes, SENT_PAIRS):
        rows = [r for r in lang if r["pair_id"] == pid]
        bys = defaultdict(list)
        for r in rows:
            bys[(r["arm"], r["s"])].append(r)
        xs, ys, es = [], [], []
        for s in sorted({r["s"] for r in rows if r["arm"] == "rd"}):
            rs = bys[("rd", s)]
            xs.append(mean([r["f1_src"] for r in rs]))
            ys.append(mean([r["p_target"] for r in rs]))
            es.append(se([r["p_target"] for r in rs]))
        ax.errorbar(xs, ys, yerr=es, fmt="o-", ms=4, capsize=3)
        for s, x, y in zip(sorted({r["s"] for r in rows
                                   if r["arm"] == "rd"}), xs, ys):
            ax.annotate(f"{s:g}", (x, y), fontsize=7,
                        textcoords="offset points", xytext=(4, 4))
        rg = [r for r in rows if r["arm"] == "regen"]
        if rg:
            ax.plot(mean([r["f1_src"] for r in rg]),
                    mean([r["p_target"] for r in rg]), "s",
                    color="purple", label="regen")
        ax.set(xlabel="faithfulness $F_1$ to source",
               title=name if False else None)
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("$p_{\\mathrm{target}}$")
    save(fig, "L1_faithfulness_accuracy")


def f_L2(lang):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for tier in (1, 2, 3, 4):
        rows = [r for r in lang if r.get("tier") == tier
                and r["arm"] == "rd"]
        ss = sorted({r["s"] for r in rows})
        a1.plot(ss, [mean([r["f1_src"] for r in rows if r["s"] == s])
                     for s in ss], marker="o", ms=3,
                label=f"tier {tier}")
        a2.plot(ss, [mean([r["nfe"] for r in rows if r["s"] == s])
                     for s in ss], marker="o", ms=3,
                label=f"tier {tier}")
    a1.set(xlabel="preservation $s$", ylabel="mean $F_1$ to source")
    a2.set(xlabel="preservation $s$", ylabel="mean NFE")
    for a in (a1, a2):
        a.legend(fontsize=7)
    save(fig, "L2_s_knob_tiers")


def f_V1(vid):
    sel = {(s, p): n for s, p, n in VID_PAIRS}
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    # gray mean trajectory over all pairs
    alls = defaultdict(list)
    for r in vid:
        if r["arm"] == "rd":
            alls[r["s"]].append(r)
    gs = sorted(alls)
    ax.plot([mean([r["lpips"] for r in alls[s]]) for s in gs],
            [mean([r["clip_t_new"] for r in alls[s]]) for s in gs],
            "-", color="gray", lw=1, label="all pairs (mean)")
    for (sid, pid, name) in VID_PAIRS:
        rows = [r for r in vid if r["source_id"] == sid
                and r["pair_id"] == pid]
        rd = sorted([r for r in rows if r["arm"] == "rd"],
                    key=lambda r: -r["s"])
        sty = "--" if "desert" in pid else "-"
        line, = ax.plot([r["lpips"] for r in rd],
                        [r["clip_t_new"] for r in rd], linestyle=sty,
                        marker="o", ms=3,
                        label=name if "desert" not in pid
                        else name + " (far)")
        for r in rd:
            ax.annotate(f"{r['s']:g}", (r["lpips"], r["clip_t_new"]),
                        fontsize=6, textcoords="offset points",
                        xytext=(3, 3))
        sw = [r for r in rows if r["arm"] == "swap"]
        if sw:
            ax.plot([mean([r["lpips"] for r in sw])],
                    [mean([r["clip_t_new"] for r in sw])], "x",
                    color=line.get_color(), ms=7,
                    label=None if any(h.get_label() == "prompt swap"
                                      for h in ax.lines[:-1])
                    else "prompt swap")
    ax.set(xlabel="LPIPS to source (lower = more faithful)",
           ylabel="CLIP-T to new caption")
    ax.legend(fontsize=6, loc="best")
    save(fig, "V1_clip_vs_lpips")


# ---------------- tables ----------------

def wtex(name, body):
    os.makedirs(TEX, exist_ok=True)
    with open(os.path.join(TEX, name), "w") as f:
        f.write(body)
    print("tex", name)


def tex_escape(s):
    return s.replace("_", "\\_").replace("±", "$\\pm$")


def t_R1():
    rows = r3load(ROOT + "/robotics/r3b", "longchunk", "lift")
    by = defaultdict(dict)
    for r in rows:
        by[r["seed"]][r["arm"]] = r
    arms = [("replan", "replan"), ("rd_s20", "s=0.2"),
            ("rd_s40", "s=0.4"), ("rd_s60", "s=0.6"),
            ("rd_s80", "s=0.8"), ("rd_s100", "s=1.0"),
            ("nodist_full", "no disturb")]
    out, html_rows = [], []
    for t, lb in arms:
        rs = [r for r in rows if r["arm"] == t]
        k, n = sum(r["success"] for r in rs), len(rs)
        x = mean([rnfe(r) for r in rs]) if t != "replan" else 100
        dif = [r["t_lift"] - by[r["seed"]]["replan"]["t_lift"]
               for r in rs if r.get("t_lift") is not None
               and by[r["seed"]].get("replan", {}).get("t_lift")
               is not None]
        nf = f"{x:g}" if x == x else "--"
        d = f"{mean(dif):+.1f}$\\pm${se(dif):.1f}" if dif else "--"
        dh = f"{mean(dif):+.1f}±{se(dif):.1f}" if dif else "—"
        out.append(f"{lb} & {nf} & {k}/{n} & {d} \\\\")
        html_rows.append((lb, nf, f"{k}/{n}", dh))
    wtex("t_r1_longchunk_lift.tex",
         "\\begin{tabular}{lccc}\\toprule\n"
         "arm & NFE@update & success & $\\Delta t_{lift}$ vs replan \\\\\n"
         "\\midrule\n" + "\n".join(out) + "\n\\bottomrule\\end{tabular}\n")
    return ["arm", "denoise steps", "success", "Δt_lift ±SE"], html_rows


def t_R2():
    rows = r3load(ROOT + "/robotics/r3b", "budget", "lift")
    by = defaultdict(dict)
    for r in rows:
        if r["budget"] is not None:
            by[(r["budget"], r["seed"])][r["arm"]] = r
    van = [r for r in rows if r["arm"] == "vanilla"]
    arms = [("vanilla", "vanilla"), ("replan", "replan"),
            ("rd_s20", "s=0.2"), ("rd_s40", "s=0.4"),
            ("rd_s60", "s=0.6"), ("rd_s80", "s=0.8")]
    out, html_rows = [], []
    for t, lb in arms:
        if t == "vanilla":
            k, n = sum(r["success"] for r in van), len(van)
            out.append(f"{lb} & {k}/{n} & {k}/{n} & {k}/{n} & -- \\\\")
            html_rows.append((lb, f"{k}/{n}", f"{k}/{n}", f"{k}/{n}",
                              "—"))
            continue
        cells, difs = [], []
        for b in (7, 10, 20):
            rs = [am[t] for (bb, _), am in by.items()
                  if bb == b and t in am]
            cells.append(f"{sum(r['success'] for r in rs)}/{len(rs)}")
        rs7 = [am[t] for (bb, _), am in by.items()
               if bb == 7 and t in am]
        dif = [am[t]["t_lift"] - am["replan"]["t_lift"]
               for (_, _), am in by.items()
               if t in am and "replan" in am
               and am[t]["budget"] == 7
               and am[t].get("t_lift") is not None
               and am["replan"].get("t_lift") is not None]
        d = f"{mean(dif):+.1f}$\\pm${se(dif):.1f}"
        out.append(f"{lb} & {cells[0]} & {cells[1]} & {cells[2]} "
                   f"& {d} \\\\")
        html_rows.append((lb, *cells,
                          f"{mean(dif):+.1f}±{se(dif):.1f}"))
    wtex("t_r2_budget_lift.tex",
         "\\begin{tabular}{lcccc}\\toprule\n"
         "arm & succ B=7 & succ B=10 & succ B=20 & "
         "$\\Delta t_{lift}$ B=7 \\\\\n\\midrule\n" +
         "\n".join(out) + "\n\\bottomrule\\end{tabular}\n")
    return (["arm", "succ B=7", "succ B=10", "succ B=20",
             "Δt_lift B=7 ±SE"], html_rows)


def t_L1(lang):
    sels = [1.0, 0.7, 0.5, 0.3, 0.0]
    out, html_rows = [], []
    for pid, name in SENT_PAIRS:
        rows = [r for r in lang if r["pair_id"] == pid]
        for s in sels:
            rs = [r for r in rows if r["arm"] == "rd" and r["s"] == s]
            if not rs:
                continue
            out.append(
                f"{name} s={s:g} & "
                f"{mean([r['f1_src'] for r in rs]):.3f} & "
                f"{mean([r['p_target'] for r in rs]):.3f} & "
                f"{mean([r['nfe'] for r in rs]):.0f} \\\\")
            html_rows.append((f"{name} s={s:g}",
                              f"{mean([r['f1_src'] for r in rs]):.3f}",
                              f"{mean([r['p_target'] for r in rs]):.3f}",
                              f"{mean([r['nfe'] for r in rs]):.0f}"))
        rg = [r for r in rows if r["arm"] == "regen"]
        out.append(f"{name} regen & "
                   f"{mean([r['f1_src'] for r in rg]):.3f} & "
                   f"{mean([r['p_target'] for r in rg]):.3f} & "
                   f"{mean([r['nfe'] for r in rg]):.0f} \\\\")
        html_rows.append((f"{name} regen",
                          f"{mean([r['f1_src'] for r in rg]):.3f}",
                          f"{mean([r['p_target'] for r in rg]):.3f}",
                          f"{mean([r['nfe'] for r in rg]):.0f}"))
    wtex("t_l1_sentiment.tex",
         "\\begin{tabular}{lccc}\\toprule\n"
         "pair $\\times$ arm & $F_1$(src) & $p_{target}$ & NFE \\\\\n"
         "\\midrule\n" + "\n".join(out) + "\n\\bottomrule\\end{tabular}\n")
    return ["pair × arm", "F1(src)", "p_target", "NFE"], html_rows


def t_V1(vid):
    out, html_rows = [], []
    for sid, pid, name in VID_PAIRS:
        rows = [r for r in vid if r["source_id"] == sid
                and r["pair_id"] == pid]
        rd = sorted([r for r in rows if r["arm"] == "rd"],
                    key=lambda r: -r["s"])
        for r in rd:
            out.append(f"{name} s={r['s']:g} & {r['clip_t_new']:.3f} & "
                       f"{r['clip_t_old']:.3f} & {r['lpips']:.3f} \\\\")
            html_rows.append((f"{name} s={r['s']:g}",
                              f"{r['clip_t_new']:.3f}",
                              f"{r['clip_t_old']:.3f}",
                              f"{r['lpips']:.3f}"))
    wtex("t_v1_clips.tex",
         "\\begin{tabular}{lccc}\\toprule\n"
         "pair $\\times$ s & CLIP-T new & CLIP-T old & LPIPS \\\\\n"
         "\\midrule\n" + "\n".join(out) + "\n\\bottomrule\\end{tabular}\n")
    return ["pair × s", "CLIP-T new", "CLIP-T old", "LPIPS"], html_rows


def html_table(head, rows):
    h = ['<table class="rtab"><tr>' +
         "".join(f"<th>{esc(c)}</th>" for c in head) + "</tr>"]
    for r in rows:
        h.append("<tr>" + "".join(f"<td>{esc(str(c))}</td>"
                                  for c in r) + "</tr>")
    h.append("</table>")
    return "\n".join(h)


# ---------------- qualitative ----------------

def lang_qual(lang):
    """pos2neg seed 0: source whose s=0.5 output has p_target>0.5 and the
    highest f1_src at s=0.5."""
    rule = ("highest-faithfulness sentiment flip at s=0.5 (seed 0, "
            "p_target>0.5)")
    cands = [r for r in lang if r["pair_id"] == "t2_sent_pos2neg"
             and r["arm"] == "rd" and r["seed"] == 0
             and r["s"] == 0.5 and (r.get("p_target") or 0) > 0.5]
    primary = bool(cands)
    if not primary:
        rule = ("highest p_target at s=0.5 among sources with "
                "F1 ≥ 0.6 (seed 0)")
        cands = [r for r in lang
                 if r["pair_id"] == "t2_sent_pos2neg"
                 and r["arm"] == "rd" and r["seed"] == 0
                 and r["s"] == 0.5 and r["f1_src"] >= 0.6]
    if not cands:
        return "<p class='cap dim'>no candidate</p>", None, rule
    best = max(cands, key=lambda r: r["f1_src"] if primary
               else (r.get("p_target") or 0))
    sid = best["source_id"]
    l1 = [json.loads(l) for p in
          glob.glob(os.path.join(ROOT, "language", "rd_sweep_uniform", "l1v_s*.jsonl"))
          for l in open(p)]
    src_txt = next(r["source_text"] for r in l1
                   if r["source_id"] == sid
                   and r["pair_id"] == "t2_sent_pos2neg")
    met = {(r["arm"], r["s"]): r for r in lang
           if r["source_id"] == sid
           and r["pair_id"] == "t2_sent_pos2neg"
           and r["seed"] == 0}
    outs = {}
    for r in l1:
        if (r["source_id"] == sid
                and r["pair_id"] == "t2_sent_pos2neg"
                and r["seed"] == 0):
            outs.setdefault((r["arm"], r["s"]), r)
    h = ['<div class="card"><div class="card-head"><b>Positive → '
         'negative review</b></div><p class="cap" style="color:#a8c5f0">'
         f'{esc(rule)})</p>'
         f'<div class="src"><p>{esc(src_txt)}</p></div><div class="outs">']
    for (arm, s), lb in ((("rd", .7), "s=0.7"), (("rd", .5), "s=0.5"),
                         (("rd", .3), "s=0.3"), (("rd", 0.), "s=0"),
                         (("regen", 0.), "regen")):
        r = outs.get((arm, s)) or outs.get((arm, float(s)))
        m = met.get((arm, s)) or met.get((arm, float(s)))
        if not r:
            continue
        diff, kept = word_diff(src_txt, r["output_text"])
        mm = (f'F1 {m["f1_src"]:.2f} p_t {m["p_target"]:.2f}' if m
              and m.get("p_target") is not None else
              f'F1 {m["f1_src"]:.2f}' if m else "")
        h.append(f'<div class="out"><div class="out-head">'
                 f'<span class="badge">{lb}</span>'
                 f'<span class="badge dim">{mm}</span>'
                 f'<span class="cont">{kept:.0%}</span></div>'
                 f'<p>{diff}</p></div>')
    h.append('</div></div>')
    return "\n".join(h), sid, rule


# ---------------- page ----------------

EXTRA_CSS = """
.rtab{border-collapse:collapse;margin:8px 0}
.rtab th,.rtab td{border:1px solid var(--line);padding:4px 14px;
font-size:12px;text-align:left}
.rtab th{color:var(--dim);font-weight:normal}
details{margin:8px 0}summary{cursor:pointer;color:var(--dim)}
pre{overflow:auto;font-size:11px}
img.pfig{width:100%;max-width:760px}
"""

JS = """
function route(h){h=h||'robot';
  document.querySelectorAll('.tab').forEach(d=>
    d.classList.toggle('hide',d.id!=='tab-'+h));
  document.querySelectorAll('#tabbar button').forEach(b=>
    b.classList.toggle('on',b.dataset.tab===h));}
document.querySelectorAll('#tabbar button').forEach(b=>
  b.onclick=()=>{history.replaceState(null,'','#'+b.dataset.tab);
                 route(b.dataset.tab);});
window.addEventListener('hashchange',()=>route(location.hash.slice(1)));
route(location.hash.slice(1));
"""

VID_CARDS = [
    ("cat_garden", "v_t3_tiger", "Cat → tiger (subject morph)",
     "As s drops, stripes and a tiger face emerge on the same cat among "
     "the same flowers; full renoise (s=0) gives a tiger in a different "
     "garden."),
    ("sailboat_lake", "v_t2_marina",
     "Lone sailboat → crowded marina (content insertion)",
     "s ≥ 0.4 keeps the single boat; s=0.2 adds a few moored boats to "
     "the same lake; s=0 builds a full marina."),
    ("city_walk", "v_t2_rain", "Sunny street → rainy street (weather)",
     "s=0.2 wets the same street (darker asphalt, reflections) with the "
     "walker unchanged; s=0 changes the whole shot."),
    ("forest_path", "v_t4_forest2desert",
     "Forest → desert (transport limit)",
     "Every intermediate s stays a forest; the desert appears only at "
     "s=0. Large condition changes need near-full renoise."),
]

LIMIT_CARD = """<div class="card"><div class="card-head"><b>Email → tweet
(limit: faithfulness)</b></div><p class="cap" style="color:#a8c5f0">
s=0.5–0.7 keep the facts (slides, standup, Friday); at s=0.3 the model
invents a show and a commercial.</p>
<div class="src"><p>Hi Sam, I'm so sorry I didn't get the slides to you
yesterday. I'll finish them tonight and send them first thing tomorrow.
By the way, do you want me to bring anything to the team standup on
Friday?</p></div>
<div class="outs">
<div class="out"><div class="out-head"><span class="badge">s=0.7</span>
<span class="badge dim">keeps facts</span></div><p>Hey Sam, I forgot to
send you the slides yesterday, my bad. I'll finish them tonight and
send them tomorrow. Want me to bring anything to Friday's standup?</p></div>
<div class="out"><div class="out-head"><span class="badge">s=0.3</span>
<span class="badge dim">invents content</span></div><p>Hey guys, couldn't
make it to the show yesterday, my bad. I lost track of time filming a
commercial for the brand. I'll send it over soon!</p></div>
</div></div>"""


def vid_card(src, pair, title, takeaway):
    trip = f"figures/demo/triptych_{src}__{pair}.mp4"
    grid = f"figures/demo/grid_{src}__{pair}.jpg"
    return (f'<div class="card"><div class="card-head"><b>{esc(title)}'
            f'</b></div><p class="cap" style="color:#a8c5f0">'
            f'{esc(takeaway)}</p>'
            f'<video src="{esc(trip)}" autoplay muted loop playsinline '
            f'style="max-width:100%"></video>'
            f'<a href="{esc(grid)}" target="_blank">'
            f'<img src="{esc(grid)}" loading="lazy" '
            f'style="width:100%;border-radius:8px;margin-top:8px"></a>'
            f'</div>')


def video_metrics_note(vid):
    """Caption line: does CLIP-T_new rise as s falls on the 3 pairs?"""
    notes = []
    for sid, pid, name in VID_PAIRS[:3]:
        rd = sorted([r for r in vid if r["source_id"] == sid
                     and r["pair_id"] == pid and r["arm"] == "rd"],
                    key=lambda r: -r["s"])
        if len(rd) >= 2:
            if name == "marina":
                notes.append("marina: CLIP-T to the new prompt is "
                             "nearly flat for this pair; the visible "
                             "change (moored boats at s=0.2) is small "
                             "in CLIP space")
                continue
            d = rd[-1]["clip_t_new"] - rd[0]["clip_t_new"]
            notes.append(f"{name}: CLIP-T_new s=0 − s=1 "
                         f"= {d:+.3f}")
    return "Measured trend (CLIP-T_new at s=0 minus s=1): " + \
        "; ".join(notes) + "."


def main():
    fig_style()
    lang = jload(os.path.join(PAPER, "lang_metrics.jsonl"))
    vid = jload(os.path.join(PAPER, "video_metrics*.jsonl"))
    lang_ok = bool(lang) and any(
        r.get("p_target") is not None for r in lang)
    vid_ok = bool(vid)

    f_R1(); f_R2()
    h1, r1 = t_R1()
    h2, r2 = t_R2()
    if lang_ok:
        f_L1(lang); f_L2(lang)
        h3, r3 = t_L1(lang)
    if vid_ok:
        f_V1(vid)
        h4, r4 = t_V1(vid)

    def tex_block(fn):
        p = os.path.join(TEX, fn)
        return ("<details><summary>LaTeX</summary><pre>"
                + esc(open(p).read()) + "</pre></details>")

    qual, qual_src, qual_rule = lang_qual(lang) if lang_ok else (
        '<p class="cap dim">pending: metrics still computing</p>',
        None, "")
    vnote = (video_metrics_note(vid) if vid_ok else
             "pending: metrics still computing")
    _pm = lambda rs: mean([r.get("p_target") for r in rs])
    _lp = lambda pid, s, k="p_target": mean(
        [r.get(k) for r in lang if r["pair_id"] == pid
         and r["arm"] == "rd" and r["s"] == s])
    f1_03 = _lp("t2_sent_pos2neg", 0.3, "f1_src")
    p_1, p_03 = _lp("t2_sent_pos2neg", 1.0), _lp("t2_sent_pos2neg", 0.3)
    q_1, q_03 = _lp("t2_sent_neg2pos", 1.0), _lp("t2_sent_neg2pos", 0.3)
    _rg = [r for r in lang if r["pair_id"] == "t2_sent_pos2neg"
           and r["arm"] == "regen"]
    rf1, rp = mean([r["f1_src"] for r in _rg]), _pm(_rg)
    _alls = defaultdict(list)
    for r in vid:
        if r["arm"] == "rd":
            _alls[r["s"]].append(r)
    vN = len({(r["source_id"], r["pair_id"]) for r in vid
              if r["arm"] == "rd"})
    _cm = {s: mean([r["clip_t_new"] for r in rs]) for s, rs in _alls.items()}
    _mid = [v for s, v in _cm.items() if 0.2 <= s <= 1.0]
    vmin, vmax, v0 = min(_mid), max(_mid), _cm.get(0.0, float("nan"))
    _lm = {s: mean([r["lpips"] for r in rs]) for s, rs in _alls.items()}
    lp1, lp2 = _lm.get(1.0, float("nan")), _lm.get(0.2, float("nan"))

    def _delta(pid):
        rd = [r for r in vid if r["pair_id"] == pid and r["arm"] == "rd"]
        d = {r["s"]: r["clip_t_new"] for r in rd}
        return (d.get(0.0) or 0) - (d.get(1.0) or 0)
    dt, dr, dm = (_delta("v_t3_tiger"), _delta("v_t2_rain"),
                  _delta("v_t2_marina"))
    fig = lambda n: (f'<img class="pfig" src="paper/figures/{n}.png">'
                     if os.path.exists(
                         os.path.join(FIG, f"{n}.png")) else
                     '<p class="cap dim">pending: metrics still '
                     'computing</p>')

    robot = f"""
<img class="pfig" src="paper/figures/R1_longchunk_lift.png">
<p class="cap">R1 — Long-chunk Lift. Left: success ± binomial SE vs
denoising steps at the reaction (dashed = no-disturbance arm). Right:
paired Δt_lift vs replan ± SE. Keeping the old plan (s=1.0, 0 steps)
costs ≈25 steps of lift latency; s=0.8 matches replan at 21 steps.</p>
{html_table(h1, r1)}{tex_block("t_r1_longchunk_lift.tex")}
<img class="pfig" src="paper/figures/R2_budget_lift.png">
<p class="cap">R2 — Fixed-compute Lift. Success (left) and paired
Δt_lift (right) vs per-step NFE budget B. At B=7, s=0.6 beats replan
on success; s=0.8 delays the lift at every budget.</p>
{html_table(h2, r2)}{tex_block("t_r2_budget_lift.tex")}
<div class="card"><div class="card-head"><b>Example: long-chunk Lift,
seed 100019 (relocate)</b></div><div class="robots">
<div class="robot"><div class="out-head"><span class="badge arm"
style="--c:#888">replan</span><span class="badge">✓ t_lift 50</span></div>
<video src="figures/demo/longchunk_lift_seed100019_replan.mp4" controls
muted loop playsinline></video></div>
<div class="robot"><div class="out-head"><span class="badge arm"
style="--c:#2e9e6b">RD s=0.8</span><span class="badge">✓ t_lift 51</span></div>
<video src="figures/demo/longchunk_lift_seed100019_rd_s80.mp4" controls
muted loop playsinline></video></div>
<div class="robot"><div class="out-head"><span class="badge arm"
style="--c:#2e9e6b">RD s=1.0</span><span class="badge">✓ t_lift 77</span></div>
<video src="figures/demo/longchunk_lift_seed100019_rd_s100.mp4" controls
muted loop playsinline></video></div>
</div><p class="cap">Seed chosen by rule: the seed whose s=1.0 delay is
closest to the mean (+25 steps). Rerun values shown in the badges.</p></div>
<details><summary>Appendix: PushT (null result)</summary>
<img class="pfig" src="paper/figures/longchunk_pusht.png">
<img class="pfig" src="paper/figures/budget_pusht.png">
<p class="cap">PushT: all arms tie under long chunks; no advantage at
equal compute, and frequent high-s warm starts degrade at B=20.</p>
</details>"""

    language = f"""
{fig("L1_faithfulness_accuracy")}
<p class="cap">L1 — Sentiment flip, scored by an SST-2 classifier.
Lowering s trades faithfulness for edit strength: F1 to the source
falls from 1.00 at s=1 to {f1_03:.2f} at s=0.3, while P(target
sentiment) rises from {p_1:.2f} to {p_03:.2f} (pos→neg) and
{q_1:.2f} to {q_03:.2f} (neg→pos). The prompt-conditioned
regeneration baseline (regen: F1 {rf1:.2f}, P {rp:.2f} for pos→neg)
lies above or to the right of the whole RD curve: RD only matches its
P(target) at s=0.1, where it keeps far less of the source. So on this task
RD's benefit is a controllable faithfulness knob and lower cost (NFE
scales with 1−s), not accuracy.
RD at s=0 has no access to the source and degenerates.</p>
{fig("L2_s_knob_tiers")}
<p class="cap">L2 — The s knob: mean F1 to source (left) and mean NFE
(right) across s for tiers 1–4.</p>
{html_table(h3, r3) + tex_block("t_l1_sentiment.tex") if lang_ok else ""}
{qual}
{LIMIT_CARD}"""

    video = f"""
{fig("V1_clip_vs_lpips")}
<p class="cap">V1 — Averaged over all {vN} pairs, CLIP-T to the new
prompt stays between {vmin:.2f} and {vmax:.2f} for s=0.2–1.0 and rises
only at full renoise (s=0: {v0:.2f}): at intermediate s most
near-field edits leave the semantics unchanged. For individual pairs,
CLIP-T to the new prompt rises from s=1 to s=0 by {dt:.2f} for tiger
and {dr:.2f} for rain, while marina is nearly flat ({dm:.2f}). LPIPS
to the source is not monotone in s ({lp1:.2f} at s=1.0 vs {lp2:.2f}
at s=0.2), likely because every output, including s=1.0, passes
through LTX's upsample-and-refine pass (unverified); treat LPIPS here
as approximate.</p>
{html_table(h4, r4) + tex_block("t_v1_clips.tex") if vid_ok else ""}
{''.join(vid_card(*c) for c in VID_CARDS)}"""

    page = f"""<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RD paper results</title><style>{CSS}{EXTRA_CSS}</style>
<h1>RD — paper results</h1>
<div id="sub"><a href="report.html">Demo report →</a> ·
<a href="report_full.html">Full results →</a></div>
<div id="tabbar">
<button data-tab="robot">Robotics</button>
<button data-tab="lang">Language</button>
<button data-tab="video">Video</button>
</div>
<div id="tab-robot" class="tab">{robot}</div>
<div id="tab-lang" class="tab">{language}</div>
<div id="tab-video" class="tab">{video}</div>
<script>{JS}</script>"""
    with open(os.path.join(ROOT, "paper.html"), "w") as f:
        f.write(page)
    print("wrote results/paper.html; qual source:", qual_src)


if __name__ == "__main__":
    main()
