"""Paper figure tables for the language RD experiments.

Rows per example: source | s=0.2/0.4/0.6/0.8 | regen, where the
DISPLAYED s is renoising strength = 1 - logged s (logged s = fraction
kept). "regen" = arm regen (source in prompt); rd at logged s=0 is NOT
used (degenerate, no source access). Seed 0 only.

Outputs per pair_id:
  results/paper/figures/lang_examples/<pair_id>.tex
  results/paper/figures/lang_examples/<pair_id>.png
  results/paper/figures/lang_examples/README.md

    /tmp/framesenv/bin/python -m experiments.make_lang_examples
"""

import difflib
import glob
import json
import os
import re
import statistics

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = "results"
OUTD = os.path.join(ROOT, "paper", "figures", "lang_examples")
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"

PAIRS = ["t1_sent_pos_soft", "t2_sent_pos2neg", "t2_sent_neg2pos",
         "t3_rev2docs", "t4_review2recipe", "t3_email2tweet"]

ROWS = [("source", None), ("s = 0.2", ("rd", 0.8)),
        ("s = 0.4", ("rd", 0.6)), ("s = 0.6", ("rd", 0.4)),
        ("s = 0.8", ("rd", 0.2)), ("regen", ("regen", 0.0))]

SPECIAL = re.compile(r"([\\&%$#_{}~^])")
ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
       "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
       "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc(t):
    t = t.encode("ascii", "ignore").decode()  # pdflatex: drop emoji etc.
    return SPECIAL.sub(lambda m: ESC[m.group(1)], t)


def diff_spans(src_words, out_words):
    """Indices of out_words that are inserted/replaced vs source."""
    sm = difflib.SequenceMatcher(
        None, [w.lower() for w in src_words],
        [w.lower() for w in out_words], autojunk=False)
    red = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("insert", "replace"):
            red.update(range(j1, j2))
    return red


def red_tex(text, src_words):
    words = " ".join(text.split()).split()
    red = diff_spans(src_words, words)
    parts, open_run = [], False
    for i, w in enumerate(words):
        e = esc(w)
        if i in red and not open_run:
            e = r"\textcolor{red}{" + e
            open_run = True
        if i not in red and open_run:
            parts[-1] += "}"
            open_run = False
        parts.append(e)
    if open_run:
        parts[-1] += "}"
    return " ".join(parts)


def wrap_draw(text, draw, font, max_w):
    """Wrap text to pixel width -> list of lines."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def render_png(rows_spec, fname, pair, inst):
    font = ImageFont.truetype(FONT, 22)
    labf = ImageFont.truetype(FONT, 24)
    tmp = Image.new("RGB", (10, 10))
    d = ImageDraw.Draw(tmp)
    LAB_W, TXT_W, NUM_W, PAD = 190, 1600, 260, 14
    sent = "sent" in pair
    W = LAB_W + TXT_W + NUM_W + 3 * PAD
    # measure heights
    wrapped = []
    for lab, text, f1, pt in rows_spec:
        src_words = getattr(render_png, "src_words", [])
        red = diff_spans(src_words, text.split()) if text else set()
        wl = wrap_draw(text, d, font, TXT_W)
        wrapped.append((lab, wl, f1, pt, red, text.split()))
    LH = 30
    H = 60 + sum(max(1, len(wl)) * LH + 16
                 for lab, wl, *_ in wrapped) + 20
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    y = 10
    d.text((LAB_W + PAD, y), "Text", fill="#555", font=labf)
    hx = LAB_W + PAD + TXT_W + PAD
    d.text((hx, y), "F1_src" + ("  p_target" if sent else ""),
           fill="#555", font=labf)
    y += 42
    for (lab, wl, f1, pt, red, words) in wrapped:
        d.text((LAB_W - d.textlength(lab, font=labf), y + 2), lab,
               fill="black", font=labf)
        render_png._wi = 0
        for line in wl:
            xx = LAB_W + PAD
            for w in line.split():
                gi = _next_index(words, w, render_png)
                col = "#d33" if gi in red else "black"
                d.text((xx, y), w + " ", fill=col, font=font)
                xx += d.textlength(w + " ", font=font)
            y += LH
        mm = f"{f1:.2f}" if f1 is not None else "--"
        if sent:
            mm += "   " + (f"{pt:.2f}" if pt is not None else "--")
        d.text((hx, y - len(wl) * LH if wl else y), mm,
               fill="#444", font=font)
        y += 6
        d.line((PAD, y + 4, W - PAD, y + 4), fill="#ddd", width=1)
        y += 10
    im.save(fname)


def _next_index(words, w, holder):
    i = getattr(holder, "_wi", 0)
    while i < len(words) and words[i] != w:
        i += 1
    holder._wi = i + 1
    return i


def main():
    os.makedirs(OUTD, exist_ok=True)
    l1 = [json.loads(l) for p in
          sorted(glob.glob(os.path.join(ROOT, "language", "rd_sweep_uniform", "l1v_s*.jsonl")))
          for l in open(p)]
    met = {}
    for l in open(os.path.join(ROOT, "paper", "lang_metrics.jsonl")):
        r = json.loads(l)
        met[(r["arm"], r["source_id"], r["pair_id"], r["s"],
             r["seed"])] = r

    readme = ["# Language example tables\n",
              "Required preamble: "
              "`\\usepackage{booktabs,tabularx,xcolor,amsmath}`\n"]
    for pid in PAIRS:
        rows = [r for r in l1 if r["pair_id"] == pid and r["seed"] == 0]
        inst = next(r["instruction"] for r in rows)
        by_src = {}
        for r in rows:
            by_src.setdefault(r["source_id"], {})[
                (r["arm"], r["s"])] = r
        cands = []
        for sid, m in by_src.items():
            if all((a, s) in m for a, s in
                   [x[1] for x in ROWS if x[1]]):
                f1s = [met.get(("rd", sid, pid, s, 0), {})
                       .get("f1_src") for s in (0.8, 0.6, 0.4, 0.2)]
                cands.append((sid, m, f1s))
        mono = [c for c in cands
                if all((c[2][i] or 0) >= (c[2][i + 1] or 0)
                       for i in range(len(c[2]) - 1))]
        pool = mono or cands
        if not mono:
            print(f"[{pid}] no monotonic source; relaxed rule")
        if pid == "t2_sent_pos2neg" and any(
                c[0] == "yelp_positive_0014" for c in pool):
            sid, m, f1s = next(c for c in pool
                               if c[0] == "yelp_positive_0014")
        else:
            lens = [len(c[1][("rd", 0.8)]["source_text"].split())
                    for c in pool]
            med = statistics.median(lens)
            best = min(pool, key=lambda c: (
                abs(len(c[1][("rd", 0.8)]["source_text"].split())
                    - med), c[0]))
            sid, m, f1s = best
        src = m[("rd", 0.8)]["source_text"]
        src_words = src.split()
        render_png.src_words = src_words

        sent = "sent" in pid
        cols = "l X r" + (" r" if sent else "")
        tex = ["\\begin{table*}[t]\\centering\\small",
               "\\caption{Instruction: " + esc(inst) +
               ". Rows: source, renoise--denoise at increasing "
               "renoising strength $s$, and regeneration with the "
               "source in the prompt. Words not in the source are in "
               "\\textcolor{red}{red}.}",
               f"\\label{{tab:lang_{pid}}}",
               "\\begin{tabularx}{\\textwidth}{@{}" + cols + "@{}}",
               " & Text & F1$_{\\text{src}}$" +
               (" & $p_{\\text{target}}$" if sent else "") +
               " \\\\ \\toprule"]
        png_rows = []
        over = []
        for lab, key in ROWS:
            if key is None:
                text, f1, pt = src, None, None
            else:
                a, s = key
                r = m[(a, s)]
                text = r["output_text"]
                mm = met.get((a, sid, pid, s, 0), {})
                f1, pt = mm.get("f1_src"), mm.get("p_target")
            if len(text.split()) > 120:
                over.append((pid, lab, len(text.split())))
            png_rows.append((lab, text, f1, pt))
            body = esc(" ".join(src.split())) if key is None \
                else red_tex(text, src_words)
            nums = (f"{f1:.2f}" if f1 is not None else "--")
            if sent:
                nums += (" & " +
                         (f"{pt:.2f}" if pt is not None else "--"))
            tex.append(f"{lab} & {body} & {nums} \\\\")
        tex.append("\\bottomrule\\end{tabularx}\\end{table*}")
        path = os.path.join(OUTD, pid + ".tex")
        open(path, "w").write("\n".join(tex) + "\n")

        render_png._wi = 0
        render_png(png_rows, os.path.join(OUTD, pid + ".png"),
                   pid, inst)
        readme.append(
            f"\n## {pid} — {sid}\n- instruction: {inst}\n"
            f"- `\\input{{figures/lang_examples/{pid}.tex}}`")
        print(f"\n=== {pid} / {sid} ===")
        print("instruction:", inst)
        for lab, text, f1, pt in png_rows:
            print(f"--- {lab} (F1={f1 if f1 is not None else '--'}"
                  + (f" p={pt:.2f}" if (sent and pt is not None)
                     else "") + ") ---")
            print(text)
        for o in over:
            print("LONG CELL", o)

    open(os.path.join(OUTD, "README.md"), "w").write("\n".join(readme))
    print("\nwrote", OUTD)


if __name__ == "__main__":
    main()
