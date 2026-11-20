"""Static frame contact-sheet page: results/frames/*.jpg +
results/video_frames.html.

    /tmp/framesenv/bin/python -m experiments.make_frame_sheets
"""

import glob
import json
import os

import numpy as np
from PIL import Image
import imageio.v2 as imageio

ROOT = "results"
OUT = os.path.join(ROOT, "frames")
N_FRAMES, H, GAP, Q = 6, 160, 4, 85

missing = []
written = []


def strip(mp4, name):
    """6 evenly spaced frames, h=160, white 4px gaps -> jpg path."""
    p = os.path.join(OUT, f"{name}.jpg")
    if not os.path.exists(mp4):
        missing.append(mp4)
        return None
    rdr = imageio.get_reader(mp4)
    try:
        n = rdr.count_frames()
        idx = set(np.rint(np.linspace(0, n - 1, N_FRAMES)).astype(int))
        imgs = []
        for i, fr in enumerate(rdr):
            if i in idx:
                im = Image.fromarray(fr)
                w = round(im.width * H / im.height)
                imgs.append(im.resize((w, H)))
        if not imgs:
            missing.append(mp4 + " (no frames)")
            return None
        gap = Image.new("RGB", (GAP, H), (255, 255, 255))
        parts = []
        for i, im in enumerate(imgs):
            if i:
                parts.append(gap)
            parts.append(im)
        W = sum(p.width for p in parts)
        out = Image.new("RGB", (W, H), (255, 255, 255))
        x = 0
        for p_ in parts:
            out.paste(p_, (x, 0))
            x += p_.width
        out.save(p, quality=Q)
        written.append(p)
        return os.path.relpath(p, ROOT).replace(os.sep, "/")
    finally:
        rdr.close()


CSS = """
body{font-family:system-ui;margin:24px;background:#fff;color:#222}
h2{margin:28px 0 6px}
.card{border:1px solid #ddd;border-radius:8px;padding:10px 14px;
  margin:14px 0;max-width:1200px}
h3{font-size:14px;margin:0 0 4px}
.prompt{color:#555;font-size:12.5px;margin:0 0 8px}
.row{display:flex;align-items:center;gap:10px;margin:4px 0}
.lab{width:130px;flex:0 0 130px;font-size:12px;color:#444;
  text-align:right}
.strip{overflow-x:auto}
img{display:block;max-width:100%}
a{color:#36c}
"""


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def row(label, jpg):
    if jpg is None:
        return (f'<div class="row"><div class="lab">{esc(label)}</div>'
                f'<div class="strip"><em>missing</em></div></div>')
    return (f'<div class="row"><div class="lab">{esc(label)}</div>'
            f'<div class="strip"><img loading="lazy" src="{esc(jpg)}">'
            f'</div></div>')


def main():
    os.makedirs(OUT, exist_ok=True)

    # ------------------------------------------------ Section A
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "v1_s*.jsonl"))) + \
            sorted(glob.glob(os.path.join(ROOT, "v1n_*.jsonl"))):
        rows += [json.loads(l) for l in open(p)]
    pairs = {}
    for r in rows:
        pairs.setdefault((r["source_id"], r["pair_id"]), []).append(r)

    def clip(rows_, arm, s=None, sig=None):
        for r in rows_:
            if r["arm"] != arm:
                continue
            if s is not None and abs(r.get("s", -1) - s) > 1e-9:
                continue
            if sig is not None and \
                    abs(r.get("sigma_swap", -1) - sig) > 1e-9:
                continue
            return r
        return None

    A = []
    for (sid, pid), rs in sorted(
            pairs.items(),
            key=lambda kv: (kv[1][0]["tier"], kv[0][0], kv[0][1])):
        tier = rs[0]["tier"]
        c0, ins = rs[0]["c0"], rs[0]["instruction"]
        cards = []
        spec = [("source (s=0)", None,
                 os.path.join(ROOT, "video", "sources", f"{sid}.mp4")),
                ("s=0.2", clip(rs, "rd", 0.8), None),
                ("s=0.4", clip(rs, "rd", 0.6), None),
                ("s=0.6", clip(rs, "rd", 0.4), None),
                ("s=0.8", clip(rs, "rd", 0.2), None),
                ("regen (s=1)", clip(rs, "rd", 0.0), None),
                ("swap @0.5", clip(rs, "swap", sig=0.5), None),
                ("swap @0.75", clip(rs, "swap", sig=0.75), None)]
        body = []
        for label, r, src in spec:
            mp4 = src if r is None else os.path.join(
                os.path.dirname(ROOT), r["video_path"])
            base = f"{sid}__{pid}__" + label.replace(
                " ", "").replace("=", "").replace("(", "").replace(
                ")", "").replace("@", "at")
            jpg = strip(mp4, base)
            body.append(row(label, jpg))
        A.append(
            f'<div class="card" id="p_{sid}_{pid}">'
            f'<h3>Tier {tier} · {esc(sid)} · {esc(pid)}</h3>'
            f'<p class="prompt">c: {esc(c0)}<br>c′: {esc(ins)}</p>'
            + "".join(body) + "</div>")

    # ------------------------------------------------ Section B
    v2 = [json.loads(l) for l in open(os.path.join(ROOT, "v2.jsonl"))]
    streams = {r["id"]: r["prompts"] for r in
               (json.loads(l) for l in open("data/video_streams.jsonl"))}
    B = []
    for smid, prompts in sorted(streams.items()):
        srows = [r for r in v2 if r["stream_id"] == smid]
        body = []
        for tau in sorted({r["tau"] for r in srows}):
            txt = prompts[tau] if tau < len(prompts) else f"tau{tau}"
            body.append(f'<p class="prompt">τ{tau}: {esc(txt)}</p>')
            for arm, label in (("rd", "RD (s=0.5)"),
                               ("regen", "regen (s=1)")):
                rr = [r for r in srows if r["arm"] == arm
                      and r["tau"] == tau]
                seen = []
                for r in rr:
                    if r["video_path"] not in seen:
                        seen.append(r["video_path"])
                for j, vp in enumerate(seen):
                    lab = label if j == 0 else f"{label} ({os.path.basename(vp)})"
                    jpg = strip(vp,
                                f"{smid}__{arm}__tau{tau}" +
                                (f"_{j}" if j else ""))
                    body.append(row(lab, jpg))
        B.append(f'<div class="card" id="s_{smid}"><h3>{esc(smid)}'
                 f'</h3>' + "".join(body) + "</div>")

    # ------------------------------------------------ page
    toc = ["<h2><a href='#secA'>Edit pairs (V1/V1n)</a> · "
           "<a href='#secB'>Sequential streams (V2)</a></h2><p>"]
    toc += " · ".join(
        f"<a href='#p_{sid}_{pid}'>{esc(pid)}</a>"
        for sid, pid in sorted(pairs))
    toc += "</p><p>" + " · ".join(
        f"<a href='#s_{s}'>{esc(s)}</a>" for s in sorted(streams)) + "</p>"

    page = f"""<!doctype html><meta charset="utf-8">
<title>Video frame sheets</title><style>{CSS}</style>
<h1>Video experiment frame sheets</h1>
<p><em>s = renoising strength (s = 1 − logged preservation); frames at
6 evenly spaced times.</em></p>
{''.join(toc)}
<h2 id="secA">Edit pairs (V1/V1n) — {len(A)} pairs</h2>
{''.join(A)}
<h2 id="secB">Sequential streams (V2)</h2>
{''.join(B)}"""
    with open(os.path.join(ROOT, "video_frames.html"), "w") as f:
        f.write(page)
    print(f"strips written: {len(written)}")
    print(f"missing: {len(missing)}")
    for m in missing:
        print("  MISSING", m)


# ---------------- paper mode: aligned 6x6 grids ----------------

PGRID_H, P_GAP, P_RGAP, P_MARG = 256, 4, 8, 150
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"


def frames_of(mp4, n=N_FRAMES):
    """6 evenly spaced PIL frames + fps (0 if unknown)."""
    if not os.path.exists(mp4):
        missing.append(mp4)
        return [], 0
    rdr = imageio.get_reader(mp4)
    try:
        fps = rdr.get_meta_data().get("fps", 0) or 0
        N = rdr.count_frames()
        idx = set(np.rint(np.linspace(0, N - 1, n)).astype(int))
        out = [Image.fromarray(fr) for i, fr in enumerate(rdr)
               if i in idx]
        return out, fps
    finally:
        rdr.close()


def grid(rows, fps, path):
    """rows: [(label, [PIL images], right_annotation_or_None)] -> saved."""
    from PIL import ImageFont, ImageDraw
    font = ImageFont.truetype(FONT, 26)
    w0 = rows[0][1][0].width / rows[0][1][0].height
    Wf = round(PGRID_H * w0)
    scaled = [[im.resize((Wf, PGRID_H)) for im in ims]
              for _, ims, *_ in rows]
    head = 0
    marg = max(font.getbbox(lab)[2] for lab, *_ in rows) + 24
    notes = [r[2] for r in rows if len(r) > 2 and r[2]]
    rmarg = max((font.getbbox(n)[2] for n in notes), default=0) + 24
    W = marg + len(scaled[0]) * Wf + (len(scaled[0]) - 1) * P_GAP + rmarg
    Ht = head + len(rows) * PGRID_H + (len(rows) - 1) * P_RGAP
    canvas = Image.new("RGB", (W, Ht), "white")
    d = ImageDraw.Draw(canvas)
    for ri, (row, ims2) in enumerate(zip(rows, scaled)):
        lab = row[0]
        note = row[2] if len(row) > 2 else None
        y = head + ri * (PGRID_H + P_RGAP)
        for j, im in enumerate(ims2):
            canvas.paste(im, (marg + j * (Wf + P_GAP), y))
        tb = d.textbbox((0, 0), lab, font=font)
        d.text((marg - 12 - tb[2], y + (PGRID_H - (tb[3] + tb[1])) // 2),
               lab, fill="black", font=font)
        if note:
            nb = d.textbbox((0, 0), note, font=font)
            d.text((W - rmarg + 8, y + (PGRID_H - (nb[3] + nb[1])) // 2),
                   note, fill="black", font=font)
    canvas.save(path, quality=92)
    written.append(path)
    return path


def paper():
    outd = os.path.join(ROOT, "paper", "figures", "video_frames")
    os.makedirs(outd, exist_ok=True)
    caps = []
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "v1_s*.jsonl"))) + \
            sorted(glob.glob(os.path.join(ROOT, "v1n_*.jsonl"))):
        rows += [json.loads(l) for l in open(p)]
    pairs = {}
    for r in rows:
        pairs.setdefault((r["source_id"], r["pair_id"]), []).append(r)

    def clip(rs, arm, s):
        for r in rs:
            if r["arm"] == arm and abs(r.get("s", -1) - s) < 1e-9:
                return r
        return None

    def cap_prompt(t):
        return (t.replace("\\", r"\textbackslash{}")
                 .replace("&", r"\&").replace("%", r"\%")
                 .replace("$", r"\$").replace("#", r"\#")
                 .replace("_", r"\_").replace("{", r"\{")
                 .replace("}", r"\}").replace("~", r"\textasciitilde{}")
                 .replace("^", r"\textasciicircum{}"))

    for (sid, pid), rs in sorted(
            pairs.items(),
            key=lambda kv: (kv[1][0]["tier"], kv[0][0], kv[0][1])):
        tier = rs[0]["tier"]
        c0, ins = rs[0]["c0"], rs[0]["instruction"]
        short = pid[5:] if pid.startswith("v_t") and \
            len(pid) > 5 and pid[4] == "_" else pid
        stem = f"tier{tier}_{sid}_{short}"
        spec = [("source", os.path.join(
                    ROOT, "video", "sources", f"{sid}.mp4"))]
        for s in (0.8, 0.6, 0.4, 0.2):
            r = clip(rs, "rd", s)
            spec.append((f"s = {1 - s:g}",
                         r["video_path"] if r else "MISSING"))
        r = clip(rs, "rd", 0.0)
        spec.append(("regen (s = 1)", r["video_path"] if r else "MISSING"))
        gridrows, fps = [], 0
        for lab, vp in spec:
            ims, fps = frames_of(vp)
            gridrows.append((lab, ims))
        if any(len(g) < N_FRAMES for _, g in gridrows):
            continue
        grid(gridrows, fps, os.path.join(outd, stem + ".jpg"))
        caps.append(
            f"### `{stem}.jpg`\n- tier {tier}\n- c: {c0}\n- c': {ins}\n"
            f"```latex\n\\begin{{figure*}}[t]\\centering\n"
            f"\\includegraphics[width=\\textwidth]"
            f"{{figures/video_frames/{stem}.jpg}}\n"
            f"\\caption{{{cap_prompt(c0)} $\\rightarrow$ "
            f"{cap_prompt(ins)}. Rows: source, renoise--denoise at "
            f"increasing renoising strength $s$, and full regeneration "
            f"($s{{=}}1$). Columns: 6 evenly spaced frames.}}\n"
            f"\\label{{fig:vid_{stem.replace('-', '_')}}}\n"
            f"\\end{{figure*}}\n```\n")

    v2 = [json.loads(l) for l in open(os.path.join(ROOT, "v2.jsonl"))]
    streams = {r["id"]: r["prompts"] for r in
               (json.loads(l) for l in open("data/video_streams.jsonl"))}
    for smid, prompts in sorted(streams.items()):
        srows = [r for r in v2 if r["stream_id"] == smid]
        name = smid.replace("vstream_", "")
        gridrows, fps = [], 0
        for arm, lab in (("rd", "RD"), ("regen", "regen")):
            for tau in sorted({r["tau"] for r in srows}):
                seen = {r["video_path"] for r in srows
                        if r["arm"] == arm and r["tau"] == tau}
                vp = sorted(seen)[0]
                ims, fps = frames_of(vp)
                gridrows.append((f"{lab} · c{tau}", ims))
        if any(len(g) < N_FRAMES for _, g in gridrows):
            continue
        stem = f"stream_{name}"
        grid(gridrows, fps, os.path.join(outd, stem + ".jpg"))
        pr = " \\\\ ".join(f"$c_{i}$: {cap_prompt(p)}"
                          for i, p in enumerate(prompts))
        caps.append(
            f"### `{stem}.jpg`\n- stream {name}\n" +
            "\n".join(f"- c{i}: {p}" for i, p in enumerate(prompts)) +
            f"\n```latex\n\\begin{{figure*}}[t]\\centering\n"
            f"\\includegraphics[width=\\textwidth]"
            f"{{figures/video_frames/{stem}.jpg}}\n"
            f"\\caption{{Sequential stream: {pr}. Rows: RD at $s{{=}}0.5$"
            f" (top half) and independent regeneration $s{{=}}1$ "
            f"(bottom half). Columns: 6 evenly spaced frames.}}\n"
            f"\\label{{fig:vid_{stem}}}\n\\end{{figure*}}\n```\n")

    with open(os.path.join(outd, "captions.md"), "w") as f:
        f.write("# video_frames figure captions\n\n" + "\n".join(caps))
    print(f"paper grids: {len(written)} pngs; missing {len(missing)}")
    for m in missing:
        print("  MISSING", m)


def cap_prompt(t):
    return (t.replace("\\", r"\textbackslash{}")
             .replace("&", r"\&").replace("%", r"\%")
             .replace("$", r"\$").replace("#", r"\#")
             .replace("_", r"\_").replace("{", r"\{")
             .replace("}", r"\}").replace("~", r"\textasciitilde{}")
             .replace("^", r"\textasciicircum{}"))


V4_S = [(0.725, "s = 0.725"), (0.9094, "s = 0.909"), (0.975, "s = 0.975"),
        (0.9812, "s = 0.981"), (0.9875, "s = 0.988"), (0.9937, "s = 0.994")]


def v4(prefix="v4", outname="video_frames_v4"):
    outd = os.path.join(ROOT, "paper", "figures", outname)
    outd12 = os.path.join(outd, "seeds12")
    os.makedirs(outd12, exist_ok=True)
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, f"{prefix}_[0-9].jsonl"))):
        rows += [json.loads(l) for l in open(p)]
    cells = {}
    for r in rows:
        cells.setdefault((r["pair_id"], r["seed"]), []).append(r)

    def clip(rs, arm, s=None):
        for r in rs:
            if r["arm"] == arm and (s is None or abs(r["s"] - s) < 1e-4):
                return r
        return None

    caps, summ = [], ["file,pair,seed,s,clip_t_new,lpips"]
    for (pid, seed), rs in sorted(
            cells.items(), key=lambda kv: (kv[1][0]["tier"], kv[0])):
        tier = rs[0]["tier"]
        sid = rs[0]["source_id"]
        c0, cn = rs[0]["c0"], rs[0]["c_new"]
        short = pid[5:] if pid.startswith("v_t") and \
            len(pid) > 5 and pid[4] == "_" else pid
        stem = f"tier{tier}_{sid}_{short}_seed{seed}"
        spec = []
        r0 = clip(rs, "source")
        spec.append(("source", r0["video_path"],
                     f"CLIP-T {r0['clip_t_new']:.3f} | LPIPS -"))
        for sv, lab in V4_S:
            r = clip(rs, "rd", sv)
            spec.append((lab, r["video_path"],
                         f"CLIP-T {r['clip_t_new']:.3f} | "
                         f"LPIPS {r['lpips']:.2f}"))
            summ.append(f"{stem}.jpg,{pid},{seed},{r['s']},"
                        f"{r['clip_t_new']},{r['lpips']}")
        r = clip(rs, "regen")
        spec.append(("regen (s = 1)", r["video_path"],
                     f"CLIP-T {r['clip_t_new']:.3f} | LPIPS {r['lpips']:.2f}"))
        summ.append(f"{stem}.jpg,{pid},{seed},{r['s']},"
                    f"{r['clip_t_new']},{r['lpips']}")
        gridrows = []
        for lab, vp, note in spec:
            ims, fps = frames_of(vp)
            gridrows.append((lab, ims, note))
        if any(len(g) < N_FRAMES for _, g, _ in gridrows):
            continue
        out = os.path.join(outd12 if seed else outd, stem + ".jpg")
        grid(gridrows, fps, out)
        if seed == 0:
            caps.append(
                f"### `{stem}.jpg`\n- tier {tier}\n- c: {c0}\n"
                f"- c': {cn}\n"
                f"```latex\n\\begin{{figure*}}[t]\\centering\n"
                f"\\includegraphics[width=\\textwidth]"
                f"{{figures/{outname}/{stem}.jpg}}\n"
                f"\\caption{{{cap_prompt(c0)} $\\rightarrow$ "
                f"{cap_prompt(cn)}. Rows: source, renoise--denoise at "
                f"renoising strength $s$ (the distilled model's schedule "
                f"levels), and full regeneration ($s{{=}}1$). Right: "
                f"CLIP-T to the new prompt and LPIPS to the source. "
                f"Columns: 6 evenly spaced frames.}}\n"
                f"\\label{{fig:vid_{stem.replace('-', '_')}}}\n"
                f"\\end{{figure*}}\n```\n")

    with open(os.path.join(outd, "captions.md"), "w") as f:
        f.write("# V4 frame grids\n\n" + "\n".join(caps))
    with open(os.path.join(outd, "summary.csv"), "w") as f:
        f.write("\n".join(summ) + "\n")


if __name__ == "__main__":
    import sys
    if "--paper" in sys.argv:
        paper()
    elif "--v4n" in sys.argv:
        v4("v4n", "video_frames_v4n")
        print(f"{len(written)} grids -> results/paper/figures/video_frames_v4n")
        for m in missing:
            print("  MISSING", m)
    elif "--v4" in sys.argv:
        v4()
        print(f"{len(written)} grids -> results/paper/figures/video_frames_v4")
        for m in missing:
            print("  MISSING", m)
    else:
        main()
