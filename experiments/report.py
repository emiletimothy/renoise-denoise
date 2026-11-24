"""Render a self-contained HTML report over experiment JSONL results.

Language rows (output_text) get source-vs-output cards with word-level diff
highlighting; video rows (video_path) get inline players grouped with their
source clip.

    python -m experiments.report --results results --out results/report_full.html
    open results/report_full.html     # or: python -m http.server and browse
"""

import argparse
import difflib
import glob
import html
import json
import math
import os

ARM_ORDER = {"regen": 0, "rd": 1, "swap": 2, "field": 3, "keepall": 4,
             "ar": 5, "base": 6}
ARM_COLOR = {"regen": "#7c6cf0", "rd": "#2e9e6b", "swap": "#d0683a",
             "field": "#2e7f9e", "keepall": "#888", "ar": "#9e2e5f",
             "base": "#888"}


def esc(t):
    return html.escape(t or "", quote=True)


def word_diff(src, out):
    """Align out to src at word level -> (out_html, stats)."""
    sw, ow = (src or "").split(), (out or "").split()
    sm = difflib.SequenceMatcher(a=sw, b=ow, autojunk=False)
    parts, kept = [], 0
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        seg_o = " ".join(ow[b0:b1])
        if op == "equal":
            kept += b1 - b0
            parts.append(esc(seg_o))
        elif op == "insert":
            parts.append(f'<ins>{esc(seg_o)}</ins>')
        elif op == "delete":
            parts.append(f'<del>{" ".join(sw[a0:a1])}</del>')
        else:  # replace
            parts.append(f'<del>{" ".join(sw[a0:a1])}</del>'
                         f'<ins>{esc(seg_o)}</ins>')
    return " ".join(parts), (kept / max(1, len(sw)))


def badges(row):
    b = [f'<span class="badge arm" style="--c:{ARM_COLOR.get(row.get("arm"), "#888")}">'
         f'{esc(row.get("arm", "?"))}</span>']
    if row.get("s") is not None:
        b.append(f'<span class="badge">s={row["s"]}</span>')
    if row.get("sigma_swap") is not None:
        b.append(f'<span class="badge">σ_swap={row["sigma_swap"]}</span>')
    if row.get("swap_at") is not None:
        b.append(f'<span class="badge">k={row["swap_at"]}</span>')
    if row.get("tau") is not None:
        b.append(f'<span class="badge">τ={row["tau"]}</span>')
    if row.get("boundary") is not None:
        b.append(f'<span class="badge">cut={row["boundary"]}</span>')
    if row.get("seed") is not None:
        b.append(f'<span class="badge dim">seed {row["seed"]}</span>')
    for k, lab in (("nfe", "nfe"), ("wall_s", "s"), ("steps", "steps"),
                   ("n_masked", "masked"), ("kept_source_tokens", "kept")):
        if row.get(k) is not None:
            b.append(f'<span class="badge dim">{lab} {row[k]}</span>')
    return "".join(b)


def render_lang_group(rows):
    rows = sorted(rows, key=lambda r: (ARM_ORDER.get(r.get("arm"), 9),
                                       r.get("s") if r.get("s") is not None else -1,
                                       r.get("tau") if r.get("tau") is not None else -1,
                                       r.get("seed", 0)))
    src = rows[0].get("source_text", "")
    instr = rows[0].get("instruction", "")
    exps = ",".join(sorted({r.get("experiment", "") for r in rows}))
    arms = " ".join(sorted({r.get("arm", "") for r in rows}))
    tier = rows[0].get("tier", "")
    h = [f'<div class="card" data-exp="{esc(exps)}" data-arms="{esc(arms)}" '
         f'data-tier="{tier}">'
         f'<div class="card-head"><span class="src-label">SOURCE</span>'
         f'<span class="pair">{esc(instr)}'
         f'{" <em>tier " + str(tier) + "</em>" if tier != "" else ""}</span></div>'
         f'<div class="cols"><div class="src"><p>{esc(src)}</p></div>'
         f'<div class="outs">']
    for r in rows:
        diff, kept = word_diff(src, r.get("output_text", ""))
        h.append(f'<div class="out" data-arm="{esc(r.get("arm",""))}" '
                 f'data-s="{r.get("s")}">'
                 f'<div class="out-head">{badges(r)}'
                 f'<span class="cont" title="word-level continuity">'
                 f'{kept:.0%}</span></div>'
                 f'<p>{diff}</p></div>')
    h.append('</div></div></div>')
    return "\n".join(h)


def render_video_group(rows, root, source_map, report_dir):
    rows = sorted(rows, key=lambda r: (ARM_ORDER.get(r.get("arm"), 9),
                                       r.get("s") if r.get("s") is not None else -1,
                                       r.get("tau") if r.get("tau") is not None else -1,
                                       r.get("seed", 0)))
    src_path = (rows[0].get("source_path")
                or source_map.get(rows[0].get("source_id"), ""))
    if not src_path:
        # sequential groups: the tau=0 generation IS the chain's source
        base = next((r for r in rows if r.get("tau") == 0), None)
        if base:
            src_path = base.get("video_path", "")
    c0 = rows[0].get("c0", "")
    exps = ",".join(sorted({r.get("experiment", "") for r in rows}))
    arms = " ".join(sorted({r.get("arm", "") for r in rows}))
    tier = rows[0].get("tier", "")
    h = [f'<div class="card" data-exp="{esc(exps)}" data-arms="{esc(arms)}" '
         f'data-tier="{tier}">'
         f'<div class="card-head"><span class="src-label">SOURCE</span>'
         f'<span class="pair">{esc(c0)}'
         f'{" <em>tier " + str(tier) + "</em>" if tier != "" else ""}</span></div>'
         f'<div class="cols"><div class="src">']
    if src_path:
        rel = os.path.relpath(os.path.join(root, src_path), report_dir)
        h.append(f'<video src="{esc(rel)}" controls '
                 f'muted loop preload="metadata"></video>')
        h.append(f'<p class="cap">{esc(os.path.basename(src_path))}</p>')
    else:
        h.append('<p class="cap dim">(fresh generation)</p>')
    h.append('</div><div class="outs vids">')
    for r in rows:
        vp = r.get("video_path", "")
        h.append(f'<div class="out vid" data-arm="{esc(r.get("arm",""))}" '
                 f'data-s="{r.get("s")}"><div class="out-head">{badges(r)}'
                 f'</div>'
                 f'<video src="{esc(os.path.relpath(os.path.join(root, vp), report_dir))}" '
                 f'controls muted loop preload="metadata"></video>'
                 f'<p class="cap">{esc(r.get("instruction",""))}</p></div>')
    h.append('</div></div></div>')
    return "\n".join(h)


def _dist(a, b):
    try:
        return math.dist(a, b)
    except TypeError:
        return abs(b - a)


def jerk_stats(actions, update_step, window=8):
    """||a_t - a_{t-1}|| summary: overall mean vs max near the update."""
    d = [_dist(a, b) for a, b in zip(actions, actions[1:])]
    if not d:
        return None
    i = max(0, update_step - 1)
    near = d[max(0, i - window):i + window]
    return dict(mean=sum(d) / len(d),
                near=max(near) if near else 0.0,
                overall_max=max(d))


def render_robot_cards(root, report_dir):
    """Each results/robotics/{r1,r2}/r*_* dir -> card with players + jerk.
    r2 (post-fix protocol) cards first; r1 dirs are legacy pre-fix runs."""
    cards = []
    dirs = sorted(glob.glob(os.path.join(root, "robotics", "r2", "r2_*"))) + \
        sorted(glob.glob(os.path.join(root, "robotics", "r1", "r1_*")))
    for d in dirs:
        if not os.path.isdir(d):
            continue
        legacy = os.path.basename(d).startswith("r1_")
        vids, stats, meta = {}, {}, {}
        for jf in sorted(glob.glob(os.path.join(d, "*.json"))):
            arm_tag = os.path.splitext(os.path.basename(jf))[0]
            mp = os.path.join(d, f"{arm_tag}.mp4")
            if os.path.exists(mp):
                vids[arm_tag] = os.path.relpath(mp, report_dir)
            data = json.load(open(jf))
            meta = data
            st = jerk_stats(data.get("actions", []),
                            data.get("update_step", 0))
            if st:
                stats[arm_tag] = st
        if not vids:
            continue
        s = meta.get("s", "?")
        us = meta.get("update_step", "?")
        head = (f'<div class="card"><div class="card-head">'
                f'<span class="src-label">{esc(os.path.basename(d))}</span>'
                f'<span class="pair">disturbance @step {us} · '
                f'RD s-sweep</span>')
        if legacy:
            head += ('<span class="badge dim">legacy (pre-fix: '
                     'stale-obs/asymmetric-timing bug, not valid for '
                     'comparison)</span>')
        h = [head + '</div><div class="robots">']
        for arm_tag in sorted(vids, key=lambda a: (a != "replan", a)):
            h.append(f'<div class="robot"><div class="out-head">'
                     f'<span class="badge arm" style="--c:'
                     f'{ARM_COLOR.get(arm_tag.split("_")[0], "#888")}">'
                     f'{esc(arm_tag.replace("_", " "))}</span>')
            if arm_tag in stats:
                st = stats[arm_tag]
                h.append(f'<span class="badge dim">mean ‖Δa‖ {st["mean"]:.3f}</span>'
                         f'<span class="badge dim">max near-update '
                         f'{st["near"]:.3f}</span>')
            h.append(f'</div><video src="{esc(vids[arm_tag])}" controls muted '
                     f'loop preload="metadata"></video></div>')
        h.append('</div></div>')
        cards.append("\n".join(h))
    if not cards:
        cards.append('<p class="cap dim" style="padding:12px">'
                     'No robotics results yet — r1_pusht_demo jobs write '
                     'r2_* dirs with replan.mp4 / rd_sXX.mp4 + action logs '
                     'here when they land.</p>')
    return cards


CSS = """
:root{--bg:#14161a;--card:#1d2127;--ink:#dfe3e8;--dim:#8a919c;--line:#2a2f38}
*{box-sizing:border-box}body{background:var(--bg);color:var(--ink);
font:14px/1.5 -apple-system,"SF Mono",Menlo,monospace;margin:0;padding:24px}
h1{font-size:18px;margin:0 0 4px}#sub{color:var(--dim);margin-bottom:16px}
#filters{position:sticky;top:0;background:var(--bg);padding:10px 0;z-index:5;
display:flex;gap:12px;flex-wrap:wrap;border-bottom:1px solid var(--line)}
select,input[type=range]{background:var(--card);color:var(--ink);
border:1px solid var(--line);border-radius:6px;padding:4px 8px;font:inherit}
label{color:var(--dim);display:flex;align-items:center;gap:6px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
margin:14px 0;padding:14px}
.card-head{display:flex;gap:12px;align-items:baseline;margin-bottom:10px}
.src-label{color:var(--dim);font-size:11px;letter-spacing:1px}
.pair{color:#a8c5f0;font-size:12px}.pair em{color:var(--dim)}
.cols{display:grid;grid-template-columns:minmax(200px,320px) 1fr;gap:14px}
.src p{background:#171a1f;border:1px dashed var(--line);border-radius:8px;
padding:10px;margin:0}
.outs{display:flex;flex-direction:column;gap:8px}
.out{border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.out-head{display:flex;gap:6px;align-items:center;flex-wrap:wrap;
margin-bottom:4px}
.badge{font-size:11px;border:1px solid var(--line);border-radius:10px;
padding:1px 8px;color:var(--dim)}
.badge.arm{color:#fff;background:var(--c);border-color:var(--c)}
.badge.dim{opacity:.7}
.cont{margin-left:auto;color:var(--dim);font-size:11px}
.out p{margin:2px 0}
del{color:#e07a7a;text-decoration:line-through;opacity:.75}
ins{color:#7ac79b;text-decoration:none;background:rgba(122,199,155,.12);
border-radius:3px;padding:0 2px}
video{width:100%;max-width:420px;border-radius:8px;background:#000;
display:block}
.vids{flex-direction:row;flex-wrap:wrap}
.vid{width:300px}.vid video{max-width:100%}
.cap{font-size:11px;color:var(--dim);margin:4px 0 0;word-break:break-all}
.hide{display:none}
#tabbar{position:sticky;top:0;background:var(--bg);z-index:6;display:flex;
gap:8px;padding:10px 0;border-bottom:1px solid var(--line)}
#tabbar button{background:var(--card);color:var(--dim);font:inherit;
border:1px solid var(--line);border-radius:8px;padding:6px 18px;
cursor:pointer}
#tabbar button.on{color:#fff;background:#22314a;border-color:#5a7fb0}
#tabbar .cnt{font-size:11px;opacity:.7}
.robots{display:flex;gap:16px;flex-wrap:wrap}
.robot{flex:1;min-width:280px}
"""

JS = """
function showTab(t){
  document.querySelectorAll('.tab').forEach(d=>
    d.classList.toggle('hide', d.id!=='tab-'+t));
  document.querySelectorAll('#tabbar button').forEach(b=>
    b.classList.toggle('on', b.dataset.tab===t));
  history.replaceState(null,'','#'+t);
}
function filt(){
  const exp=document.getElementById('fexp').value,
        arm=document.getElementById('farm').value,
        smin=parseFloat(document.getElementById('fsmin').value),
        smax=parseFloat(document.getElementById('fsmax').value);
  document.querySelectorAll('.card').forEach(c=>{
    const cexp=(c.dataset.exp||'').split(',');
    let show = exp===''||cexp.includes(exp);
    let anyOut=false;
    c.querySelectorAll('.out').forEach(o=>{
      const s=parseFloat(o.dataset.s);
      const sok=isNaN(s)||(s>=smin&&s<=smax);
      const ok=(arm===''||o.dataset.arm===arm)&&sok;
      o.classList.toggle('hide',!ok); anyOut=anyOut||ok;
    });
    if(arm!==''||!isNaN(smin)) show=show&&anyOut;
    c.classList.toggle('hide',!show);
  });
  document.getElementById('slab').textContent=`s ∈ [${smin}, ${smax}]`;
}
window.addEventListener('hashchange',()=>showTab(location.hash.slice(1)));
showTab(location.hash ? location.hash.slice(1) : 'DEFAULT_TAB');
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default="RD experiment results")
    ap.add_argument("--max-lang", type=int, default=200,
                    help="cap language cards (uniform sample over groups); "
                         "0 = all")
    args = ap.parse_args()
    root = os.path.abspath(args.results)
    out_html = args.out or os.path.join(args.results, "report_full.html")

    # map source_id -> clip path for video groups
    source_map = {}
    smap_file = os.path.join(root, "video", "sources", "sources.jsonl")
    if os.path.exists(smap_file):
        for line in open(smap_file):
            r = json.loads(line)
            source_map[r["source_id"]] = r["path"]

    files = sorted(glob.glob(os.path.join(root, "**", "*.jsonl"),
                            recursive=True))
    lang_groups, vid_groups = {}, {}
    for fp in files:
        for line in open(fp):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("experiment") is None:
                continue
            # dedupe: repeated identical jobs append the same row
            g = vid_groups if r.get("video_path") else lang_groups
            bucket = g.setdefault(
                (r.get("experiment"), r.get("source_id"),
                 r.get("pair_id") or r.get("stream_id")), [])
            sig = tuple(r.get(k) for k in
                        ("arm", "s", "seed", "tau", "sigma_swap", "swap_at",
                         "boundary", "output_text", "video_path"))
            if not any(tuple(x.get(k) for k in
                             ("arm", "s", "seed", "tau", "sigma_swap",
                              "swap_at", "boundary", "output_text",
                              "video_path")) == sig for x in bucket):
                bucket.append(r)

    exps = sorted({k[0] for k in list(lang_groups) + list(vid_groups)})
    report_dir = os.path.dirname(os.path.abspath(out_html))
    vid_cards = [render_video_group(vid_groups[k], os.path.abspath("."),
                                    source_map, report_dir)
                 for k in sorted(vid_groups, key=str)]
    lang_keys = sorted(lang_groups, key=str)
    if args.max_lang and len(lang_keys) > args.max_lang:
        step = len(lang_keys) / args.max_lang
        lang_keys = [lang_keys[int(i * step)] for i in range(args.max_lang)]
    lang_cards = [render_lang_group(lang_groups[k]) for k in lang_keys]
    robot_cards = render_robot_cards(root, report_dir)

    # source video library (clips with no edits yet)
    if source_map:
        vid_cards.append(
            '<h2 style="color:#8a919c;font-size:14px;margin-top:28px">'
            'SOURCE VIDEO LIBRARY</h2>')
        for sid, p in sorted(source_map.items()):
            rel = os.path.relpath(
                os.path.join(os.path.abspath("."), p), report_dir)
            c0 = ""
            for line in open(smap_file):
                r = json.loads(line)
                if r["source_id"] == sid:
                    c0 = r.get("c0", "")
            vid_cards.append(
                f'<div class="card"><div class="card-head">'
                f'<span class="src-label">{esc(sid)}</span>'
                f'<span class="pair">{esc(c0)}</span></div>'
                f'<video src="{esc(rel)}" controls muted loop '
                f'preload="metadata"></video></div>')

    # tradeoff figures: s-grid frame strips + synced triptychs
    fig_dir = os.path.join(root, "figures")
    if os.path.isdir(fig_dir):
        order = ["v_t3_tiger", "v_t4_forest2desert", "v_t2_snow", "v_t2_noir",
                 "v_t4_cat2space"]
        grids = sorted(glob.glob(os.path.join(fig_dir, "grid_*.png")),
                       key=lambda p: next(
                           (i for i, k in enumerate(order) if k in p), 99))
        vid_cards.insert(0,
            '<h2 style="color:#8a919c;font-size:14px">'
            'RD TRADEOFF — rows: frames over time · '
            'cols: source | s=.8 .6 .4 .2 | regen | swap</h2>')
        for g in grids:
            rel = os.path.relpath(g, report_dir)
            tri = g.replace("grid_", "triptych_").replace(".png", ".mp4")
            tri_h = (f'<video src="{esc(os.path.relpath(tri, report_dir))}" '
                     f'controls muted loop preload="metadata" '
                     f'style="width:100%"></video>') \
                if os.path.exists(tri) else ""
            vid_cards.insert(1, f'<div class="card">'
                f'<a href="{esc(rel)}"><img loading="lazy" src="{esc(rel)}" '
                f'style="width:100%"></a>{tri_h}</div>')
        vid_cards.insert(1 + len(grids),
            '<h2 style="color:#8a919c;font-size:14px;margin-top:28px">'
            'EXPERIMENT CARDS</h2>')

    exp_opts = '<option value="">all experiments</option>' + "".join(
        f'<option>{e}</option>' for e in exps)
    default_tab = "video" if vid_cards else "lang"
    doc = f"""<!doctype html><meta charset=utf-8>
<title>{esc(args.title)}</title><style>{CSS}</style>
<h1>{esc(args.title)}</h1>
<div id="sub">{len(lang_groups)} language groups ({len(lang_cards)} shown) · {len(vid_groups)} video groups · from {os.path.basename(root)}</div>
<div id="tabbar">
<button data-tab="video" onclick="showTab('video')">Video
<span class="cnt">{len(vid_groups)}</span></button>
<button data-tab="lang" onclick="showTab('lang')">Language
<span class="cnt">{len(lang_groups)}</span></button>
<button data-tab="robot" onclick="showTab('robot')">Robotics</button>
</div>
<div id="tab-lang" class="tab">
<div id="filters">
<label>experiment <select id="fexp" onchange="filt()">{exp_opts}</select></label>
<label>arm <select id="farm" onchange="filt()">
<option value="">all</option><option>regen</option><option>rd</option>
<option>swap</option><option>field</option><option>keepall</option>
<option>ar</option></select></label>
<label>s <input type=range id=fsmin min=0 max=1 step=0.05 value=0 oninput="filt()">
<input type=range id=fsmax min=0 max=1 step=0.05 value=1 oninput="filt()">
<span id=slab>s ∈ [0.0, 1.0]</span></label>
</div>
{''.join(lang_cards)}
</div>
<div id="tab-video" class="tab">
{''.join(vid_cards)}
</div>
<div id="tab-robot" class="tab">
{''.join(robot_cards)}
</div>
<script>{JS.replace("DEFAULT_TAB", default_tab)}</script>"""
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    with open(out_html, "w") as f:
        f.write(doc)
    print(f"wrote {out_html} ({len(vid_cards)} video / {len(lang_cards)} lang /"
          f" {len(robot_cards)} robot cards)")


if __name__ == "__main__":
    main()
