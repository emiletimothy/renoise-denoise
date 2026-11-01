"""Curated demo report for talks -> results/report.html.

A distilled view of the full sweep (experiments.report -> report_full.html):
a handful of video/language/robotics examples, each with a takeaway.

Media is built separately by experiments/make_demo_media.py (needs
numpy/PIL/imageio-ffmpeg); this script is stdlib-only.

    python -m experiments.demo_report --results results
"""

import argparse
import glob
import json
import math
import os
import re

from experiments.report import CSS, esc, word_diff

INTRO = ("RD takes an existing sample, partially re-corrupts it to level s, "
         "and denoises it under the NEW condition. s=1 keeps the sample "
         "unchanged; s=0 fully re-corrupts it. Lower s = more change and "
         "less continuity. Each example shows the same source edited at "
         "several s.")

VIDEO_CARDS = [
    ("cat_garden", "v_t3_tiger", "Cat → tiger (subject morph)",
     "As s drops, stripes and a tiger face emerge on the same cat among "
     "the same flowers; full renoise (s=0) gives a tiger in a different "
     "garden."),
    ("sailboat_lake", "v_t2_marina",
     "Lone sailboat → crowded marina (content insertion)",
     "s ≥ 0.4 keeps the single boat; s=0.2 adds a few moored boats to the "
     "same lake; s=0 builds a full marina."),
    ("city_walk", "v_t2_rain", "Sunny street → rainy street (weather)",
     "s=0.2 wets the same street (darker asphalt, reflections) with the "
     "walker unchanged; s=0 changes the whole shot."),
    ("forest_path", "v_t4_forest2desert", "Forest → desert (limit: far edits)",
     "Every intermediate s stays a forest; the desert appears only at "
     "s=0. Large condition changes need near-full renoise."),
    ("city_walk", "v_t3_dance", "Walking → dancing (limit: motion)",
     "No intermediate s makes her dance; only s=0 changes the motion. "
     "Motion lives in the coarse structure that RD preserves."),
]

L1_CARDS = [
    ("rev_pos_01", "t2_sent_pos2neg", "Positive → negative review",
     "s=0.9/0.7 leave the review positive (edit doesn't land); s=0.5 "
     "flips the sentiment while keeping the sentence structure; s=0.3 "
     "rewrites more and starts to lose content."),
    ("email_inf_01", "t3_email2tweet",
     "Email → tweet (faithfulness cost of low s)",
     "s=0.5–0.7 keep the facts (slides, standup, Friday); at s=0.3 the "
     "model invents a show and a commercial."),
    ("doc_01", "t4_doc2poem", "Document → poem (limit: format change)",
     "No RD level produces a poem — the token layout of the prose is "
     "preserved; only regeneration writes verse."),
]
L1_S_ROWS = [0.9, 0.7, 0.5, 0.3]

ROBOT_DESCR = {
    "pusht": "Push the T-block onto the green target. At step 60 the "
             "block is either kicked (velocity impulse) or teleported "
             "(relocate); both arms react at step 61 with the "
             "post-disturbance observation.",
    "blockpush": "Push two blocks into two targets. At step 60 a block "
                 "is kicked or one target is moved 3–15 cm (a goal "
                 "change); both arms react at step 61.",
    "lift": "Pick up the cube with a 7-DoF arm. At step 30 (before the "
            "grasp) the cube is kicked or moved 2–8 cm; both arms react "
            "at step 31.",
}
ROBOT_TAKEAWAY = ("RD updates cost 20–80% fewer denoising steps than a fresh "
                  "replan. With 12 seeds, no s is reliably better or worse "
                  "than replan on success; s=1.0 (keep the old plan, no "
                  "update) shows what doing nothing costs.")
ROBOT_ARMS = [("replan", "replan"), ("rd_s20", "s=0.2"), ("rd_s40", "s=0.4"),
              ("rd_s60", "s=0.6"), ("rd_s80", "s=0.8"), ("rd_s100", "s=1.0")]
ENVS = ["pusht", "blockpush", "lift"]


def load_jsonl(pattern):
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            line = line.strip()
            if line:
                yield json.loads(line)


def card_head(title, takeaway):
    return (f'<div class="card-head"><b>{esc(title)}</b></div>'
            f'<p class="cap" style="font-size:12px;color:#a8c5f0">'
            f'{esc(takeaway)}</p>')


def video_card(root, src, pair, title, takeaway):
    trip = f"figures/demo/triptych_{src}__{pair}.mp4"
    grid = f"figures/demo/grid_{src}__{pair}.jpg"
    h = ['<div class="card">', card_head(title, takeaway)]
    if os.path.exists(os.path.join(root, trip)):
        h.append(f'<video src="{esc(trip)}" autoplay muted loop '
                 f'playsinline style="max-width:100%"></video>')
    else:
        h.append(f'<p class="cap dim">missing {esc(trip)}</p>')
    if os.path.exists(os.path.join(root, grid)):
        h.append(f'<a href="{esc(grid)}" target="_blank">'
                 f'<img src="{esc(grid)}" loading="lazy" '
                 f'style="width:100%;border-radius:8px;margin-top:8px">'
                 f'</a>')
    else:
        h.append(f'<p class="cap dim">missing {esc(grid)}</p>')
    h.append('</div>')
    return "\n".join(h)


def lang_cards(results):
    want = {(s, p): (t, k) for s, p, t, k in L1_CARDS}
    rows = {}
    for r in load_jsonl(os.path.join(results, "l1_s*.jsonl")):
        if r.get("experiment") != "l1_rd_curve" or r.get("seed") != 0:
            continue
        key = (r.get("source_id"), r.get("pair_id"))
        if key not in want:
            continue
        slot = (key, r.get("arm"), r.get("s"))
        rows.setdefault(slot, r)  # first occurrence wins
    out = []
    for src_id, pair_id, title, takeaway in L1_CARDS:
        key = (src_id, pair_id)
        any_r = next((r for (k, a, s), r in rows.items() if k == key), None)
        if any_r is None:
            out.append(f'<div class="card">{card_head(title, takeaway)}'
                       f'<p class="cap dim">no data</p></div>')
            continue
        src_txt, instr = any_r["source_text"], any_r["instruction"]
        h = [f'<div class="card">{card_head(title, takeaway)}'
             f'<div class="card-head"><span class="src-label">SOURCE'
             f'</span><span class="pair">{esc(instr)}</span></div>'
             f'<div class="src"><p>{esc(src_txt)}</p></div>'
             f'<div class="outs" style="margin-top:8px">']
        for s in L1_S_ROWS:
            r = rows.get((key, "rd", s))
            if r is None:
                continue
            diff, kept = word_diff(src_txt, r.get("output_text", ""))
            h.append(f'<div class="out"><div class="out-head">'
                     f'<span class="badge arm" style="--c:#2e9e6b">rd'
                     f'</span><span class="badge">s={s}</span>'
                     f'<span class="cont">{kept:.0%} source words kept'
                     f'</span></div><p>{diff}</p></div>')
        regen = rows.get((key, "regen", 0.0)) or \
            next((r for (k, a, s), r in rows.items()
                  if k == key and a == "regen"), None)
        if regen is not None:
            diff, kept = word_diff(src_txt, regen.get("output_text", ""))
            h.append(f'<div class="out"><div class="out-head">'
                     f'<span class="badge arm" style="--c:#7c6cf0">regen'
                     f'</span><span class="badge">regen (fresh generation,'
                     f' source given in the prompt)</span>'
                     f'<span class="cont">{kept:.0%} source words kept'
                     f'</span></div><p>{diff}</p></div>')
        h.append('</div></div>')
        out.append("\n".join(h))
    return out


def l3_card(results):
    rows = [r for r in load_jsonl(os.path.join(results, "l3_shard*.jsonl"))
            if r.get("experiment") == "l3_sequential"
            and r.get("stream_id") == "stream_review_01"
            and r.get("s") == 0.5 and r.get("seed") == 0]
    rows.sort(key=lambda r: r.get("tau", 0))
    title = "Sequential updates (stream of 5 instructions, s=0.5)"
    takeaway = ("Tone edits partly land, but inserted content ('battery "
                "lasts for months', a Bluetooth caveat) never appears — "
                "uniform remasking at s=0.5 rarely opens the right "
                "positions.")
    if not rows:
        return (f'<div class="card">{card_head(title, takeaway)}'
                f'<p class="cap dim">no data</p></div>')
    h = [f'<div class="card">{card_head(title, takeaway)}'
         f'<div class="outs">']
    prev = None
    for r in rows:
        diff, kept = word_diff(prev or "", r.get("output_text", ""))
        kept_html = (f'<span class="cont">{kept:.0%} prev words kept</span>'
                     if prev is not None else "")
        h.append(f'<div class="out"><div class="out-head">'
                 f'<span class="badge">τ={r.get("tau")}</span>'
                 f'<span class="pair">{esc(r.get("instruction",""))}</span>'
                 f'{kept_html}</div><p>{diff}</p></div>')
        prev = r.get("output_text", "")
    h.append('</div></div>')
    return "\n".join(h)


# ------------------------------------------------------------- robotics

R2_RE = re.compile(r"r2_(\w+)_(kick|relocate)_seed(\d+)__imp([\d.eE+-]+)$")


def dist(a, b, dims=None):
    try:
        va, vb = (a[:dims] if dims else a), (b[:dims] if dims else b)
        return math.dist(va, vb)
    except (TypeError, ValueError):
        return abs(b - a)


def reaction_steps(data):
    for u in data.get("updates", []):
        if u.get("reaction"):
            return u.get("n_steps")
    return None


def load_cells(results, env, mode):
    cells = []
    for d in sorted(glob.glob(os.path.join(
            results, f"r2_{env}_{mode}_seed*__imp*"))):
        m = R2_RE.match(os.path.basename(d))
        if not m or not os.path.isdir(d):
            continue
        _, _, seed, imp = m.groups()
        arms = {}
        for tag, _ in ROBOT_ARMS:
            jf = os.path.join(d, f"{tag}.json")
            mp = os.path.join(d, f"{tag}.mp4")
            if os.path.exists(jf):
                try:
                    data = json.load(open(jf))
                except Exception:
                    continue
                arms[tag] = dict(
                    data=data,
                    mp4=os.path.relpath(mp, results)
                    if os.path.exists(mp) else None,
                    mp4_bytes=os.path.getsize(mp)
                    if os.path.exists(mp) else 0)
        if arms:
            cells.append(dict(seed=int(seed), imp=float(imp),
                              dir=os.path.relpath(d, results), arms=arms))
    cells.sort(key=lambda c: (c["imp"], c["seed"]))
    return cells


def robot_table(env, kick_cells, reloc_cells):
    jump_dims = 3 if env == "lift" else None
    scale, unit = (1.0, "px") if env == "pusht" else (1000.0, "mm")
    rows = []
    for tag, label in ROBOT_ARMS:
        steps_at = None
        for c in reloc_cells + kick_cells:
            if tag in c["arms"]:
                steps_at = reaction_steps(c["arms"][tag]["data"])
                break
        def succ(cells):
            n = [c["arms"][tag]["data"].get("success")
                 for c in cells if tag in c["arms"]]
            return f"{sum(1 for x in n if x)}/{len(n)}"
        jumps = []
        for c in reloc_cells:
            if tag not in c["arms"]:
                continue
            d = c["arms"][tag]["data"]
            acts, rs = d.get("actions", []), d.get("react_step")
            if rs and 0 < rs < len(acts):
                jumps.append(dist(acts[rs - 1], acts[rs], jump_dims)
                             * scale)
        jump = f"{sum(jumps) / len(jumps):.1f} {unit}" if jumps else "—"
        rows.append((label,
                     steps_at if steps_at is not None else "—",
                     succ(kick_cells), succ(reloc_cells), jump))
    h = ['<table class="rtab"><tr><th>arm</th>'
         '<th>denoising steps at update</th><th>success (kick)</th>'
         '<th>success (relocate)</th>'
         '<th>action jump at reaction (relocate)</th></tr>']
    for label, st, sk, sr, j in rows:
        h.append(f'<tr><td>{esc(label)}</td><td>{st}</td>'
                 f'<td>{sk}</td><td>{sr}</td><td>{j}</td></tr>')
    h.append('</table>')
    seeds = {c["seed"] for c in reloc_cells or kick_cells}
    imps = {c["imp"] for c in reloc_cells or kick_cells}
    h.append(f'<p class="cap">{len(seeds)} seeds × {len(imps)} magnitudes '
             f'per disturbance ({len(kick_cells)} kick / '
             f'{len(reloc_cells)} relocate cells)</p>')
    return "\n".join(h)


def pick_example(reloc_cells):
    """Relocate cell at the second-smallest magnitude; first seed (asc)
    where replan and rd_s40 both succeed; else first where either does;
    else the first seed."""
    if not reloc_cells:
        return None, "no relocate cells"
    imps = sorted({c["imp"] for c in reloc_cells})
    mag = imps[1] if len(imps) > 1 else imps[0]
    cands = [c for c in reloc_cells if c["imp"] == mag]
    cands.sort(key=lambda c: c["seed"])

    def ok(c, tag):
        a = c["arms"].get(tag)
        return a is not None and a["data"].get("success")
    for c in cands:
        if ok(c, "replan") and ok(c, "rd_s40"):
            return c, "(first seed where replan and s=0.4 both succeed)"
    for c in cands:
        if ok(c, "replan") or ok(c, "rd_s40"):
            return c, "(first seed where replan or s=0.4 succeeds)"
    return cands[0], "(first seed — no success at this magnitude)"


def robot_example(reloc_cells):
    cell, rule = pick_example(reloc_cells)
    if cell is None:
        return '<p class="cap dim">no relocate data</p>', None
    h = [f'<div class="card-head" style="margin-top:14px">'
         f'<span class="src-label">EXAMPLE</span>'
         f'<span class="pair">relocate · seed {cell["seed"]}, '
         f'magnitude {cell["imp"]:g} {esc(rule)}</span></div>'
         f'<div class="robots">']
    note = []
    for tag, label in (("replan", "replan"), ("rd_s40", "RD s=0.4"),
                       ("rd_s100", "RD s=1.0")):
        a = cell["arms"].get(tag)
        if a is None:
            continue
        d = a["data"]
        suc = "✓" if d.get("success") else "✗"
        st = reaction_steps(d)
        h.append(f'<div class="robot"><div class="out-head">'
                 f'<span class="badge arm" style="--c:'
                 f'{"#2e9e6b" if tag.startswith("rd") else "#888"}">'
                 f'{esc(label)}</span>'
                 f'<span class="badge">success {suc}</span>'
                 f'<span class="badge dim">steps {d.get("steps")}</span>'
                 f'<span class="badge dim">{st} denoising steps @update'
                 f'</span></div>')
        if a["mp4"] and a["mp4_bytes"] > 10 * 1024:
            h.append(f'<video src="{esc(a["mp4"])}" controls muted loop '
                     f'playsinline preload="metadata"></video>')
        else:
            h.append('<p class="cap dim">video missing/empty</p>')
            note.append(tag)
        h.append('</div>')
    h.append('</div>')
    if note:
        h.append(f'<p class="cap dim">empty/missing mp4: '
                 f'{", ".join(note)}</p>')
    return "\n".join(h), cell


def robot_sections(results):
    out = {}
    for env in ENVS:
        kick = load_cells(results, env, "kick")
        reloc = load_cells(results, env, "relocate")
        h = [f'<div class="card"><p>{esc(ROBOT_DESCR[env])}</p>',
             robot_table(env, kick, reloc),
             f'<p class="cap" style="color:#a8c5f0">'
             f'{esc(ROBOT_TAKEAWAY)}</p>',
             robot_example(reloc)[0], '</div>']
        out[env] = "\n".join(h)
    return out


EXTRA_CSS = """
.rtab{border-collapse:collapse;margin:8px 0}
.rtab th,.rtab td{border:1px solid var(--line);padding:4px 14px;
font-size:12px;text-align:left}
.rtab th{color:var(--dim);font-weight:normal}
.subtab{display:flex;gap:8px;margin:10px 0}
.subtab button{background:var(--card);color:var(--dim);font:inherit;
border:1px solid var(--line);border-radius:8px;padding:4px 14px;
cursor:pointer}
.subtab button.on{color:#fff;background:#22314a;border-color:#5a7fb0}
h2{font-size:14px;margin:18px 0 4px}
a{color:#a8c5f0}
"""

JS = """
function route(h){
  h = h || 'video';
  const top = h.startsWith('robot') ? 'robot' : h;
  document.querySelectorAll('.tab').forEach(d=>
    d.classList.toggle('hide', d.id!=='tab-'+top));
  document.querySelectorAll('#tabbar button').forEach(b=>
    b.classList.toggle('on', b.dataset.tab===top));
  const sub = h.split('-')[1] || (top==='robot' ? 'pusht' : null);
  if (sub) {
    document.querySelectorAll('.robot-sub').forEach(d=>
      d.classList.toggle('hide', d.id!=='robot-'+sub));
    document.querySelectorAll('.subtab button').forEach(b=>
      b.classList.toggle('on', b.dataset.sub===sub));
  }
}
document.querySelectorAll('#tabbar button').forEach(b=>
  b.onclick=()=>{history.replaceState(null,'','#'+b.dataset.tab);
                 route(b.dataset.tab);});
document.querySelectorAll('.subtab button').forEach(b=>
  b.onclick=()=>{history.replaceState(null,'','#robot-'+b.dataset.sub);
                 route('robot-'+b.dataset.sub);});
window.addEventListener('hashchange',()=>route(location.hash.slice(1)));
route(location.hash.slice(1));
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results = os.path.abspath(args.results)
    out_html = args.out or os.path.join(results, "report.html")

    vid = "\n".join(video_card(results, *c) for c in VIDEO_CARDS)
    lang = "\n".join(lang_cards(results)) + "\n" + l3_card(results)
    robots = robot_sections(results)

    page = f"""<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RD demo</title><style>{CSS}{EXTRA_CSS}</style>
<h1>Renoise–Denoise (RD): steering a generated sample to a new
condition</h1>
<div id="sub">{esc(INTRO)}<br>
<a href="report_full.html">Full results →</a></div>
<div id="tabbar">
<button data-tab="video">Video</button>
<button data-tab="lang">Language</button>
<button data-tab="robot">Robotics</button>
</div>
<div id="tab-video" class="tab">{vid}</div>
<div id="tab-lang" class="tab">{lang}</div>
<div id="tab-robot" class="tab">
<div class="subtab">
<button data-sub="pusht">PushT</button>
<button data-sub="blockpush">BlockPush</button>
<button data-sub="lift">Lift</button>
</div>
<div id="robot-pusht" class="robot-sub">{robots["pusht"]}</div>
<div id="robot-blockpush" class="robot-sub">{robots["blockpush"]}</div>
<div id="robot-lift" class="robot-sub">{robots["lift"]}</div>
</div>
<script>{JS}</script>"""
    with open(out_html, "w") as f:
        f.write(page)
    print(f"wrote {out_html}")


if __name__ == "__main__":
    main()
