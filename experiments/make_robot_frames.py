"""Paper frame-grid figures for the robotics r3b experiments.

Rows = arms (s = renoising strength = 1 - logged preservation),
columns = env steps relative to the disturbance step d
(= update_step_eff). One video frame per env step (frame k = state
after action k+1; disturb() runs before action index d, so frame d is
the first post-disturbance frame; the reaction plan is issued at
d + react_delay).

    python -m experiments.make_robot_frames
"""

import glob
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio

ROOT = "results"
OUTD = os.path.join(ROOT, "paper", "figures", "robot_frames")
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
H, GAP, RGAP, HEAD = 256, 4, 8, 34
DELAYS = (-3, "react", 10, 25, 50, 100)

missing = []


def load_rows(exp, env):
    rows = []
    for p in sorted(glob.glob(
            os.path.join(ROOT, "robotics", "r3b", f"{exp}_{env}_shard*.jsonl"))) + \
            sorted(glob.glob(
                os.path.join(ROOT, "robotics", "r3b_vid",
                             f"{exp}_{env}_shard*.jsonl"))):
        rows += [json.loads(l) for l in open(p)]
    return rows


def frame_at(mp4, idx):
    rdr = imageio.get_reader(mp4)
    try:
        n = rdr.count_frames()
        i = max(0, min(idx, n - 1))
        return iio.mimread(rdr, i)[0] if False else \
            Image.fromarray(list(rdr)[i] if i < 40 else
                            next(fr for j, fr in enumerate(rdr)
                                 if j == i)), n
    finally:
        rdr.close()


def read_frame(rdr, i):
    for j, fr in enumerate(rdr):
        if j == i:
            return Image.fromarray(fr)


def outcome(r, env):
    if r is None:
        return "n/a"
    if env == "lift":
        tl = r.get("t_lift")
        return (f"lift@{tl}" if r.get("success") and tl is not None
                else ("done, no lift" if not r.get("success")
                      else "ok"))
    cov = r.get("score")
    return (f"step {r['steps']}" if r.get("success")
            else f"fail cov {cov:.2f}")


def lab_of(arm):
    m = {"rd_s100": "keep old plan (s = 0)", "rd_s80": "s = 0.2",
         "rd_s60": "s = 0.4", "rd_s40": "s = 0.6",
         "rd_s20": "s = 0.8", "replan": "replan (s = 1)",
         "nodist_full": "no disturbance",
         "vanilla": "vanilla (unconstrained)"}
    return m.get(arm, arm)


def build(fig_name, exp, env, seed, arms, rows_by, delay):
    rows = []
    cols = None
    for arm in arms:
        r = rows_by.get(arm)
        if r is None:
            continue
        d = r["update_step_eff"]
        if exp == "longchunk":
            vid = (f"figures/demo/longchunk_{env}_seed{seed}_{arm}.mp4"
                   if seed == 100019 else
                   f"robotics/r3b/media/longchunk_{env}_seed{seed}_{arm}.mp4")
        else:
            b = int(r["budget"]) if r["budget"] else None
            vid = (f"robotics/r3b/media/budget_{env}_seed{seed}_b{b}_{arm}.mp4"
                   if arm != "vanilla" else
                   f"robotics/r3b/media/budget_{env}_seed{seed}_vanilla.mp4")
        vp = os.path.join(ROOT, vid)
        if not os.path.exists(vp):
            missing.append(vp)
            continue
        if cols is None:
            cols = [d - 3, d + delay, d + 10, d + 25, d + 50, d + 100]
        rdr = imageio.get_reader(vp)
        n = rdr.count_frames()
        frames = []
        for c in cols:
            i = max(0, min(c - 1, n - 1))  # frame c-1 = after step c
            fr = read_frame(rdr, i)
            done_at = r["steps"] < c
            frames.append((fr, i, done_at))
        rdr.close()
        rows.append((lab_of(arm), frames, r))
    if not rows:
        return None
    return rows, cols


def render(rows, cols, delay, env, path):
    font = ImageFont.truetype(FONT, 26)
    small = ImageFont.truetype(FONT, 18)
    w0 = rows[0][1][0][0].width / rows[0][1][0][0].height
    Wf = round(H * w0)
    marg = max(font.getbbox(l)[2] for l, _, _ in rows) + 24
    amarg = 230
    W = marg + len(cols) * (Wf + GAP) + amarg
    Ht = HEAD + len(rows) * (H + RGAP)
    cv = Image.new("RGB", (W, Ht), "white")
    dr = ImageDraw.Draw(cv)
    for j, c in enumerate(cols):
        lab = f"t = {c}" + (" (react)" if j == 1 else "")
        dr.text((marg + j * (Wf + GAP), 4), lab, fill="black",
                font=small)
    for ri, (lab, frames, r) in enumerate(rows):
        y = HEAD + ri * (H + RGAP)
        for j, (fr, i, done_at) in enumerate(frames):
            im = fr.resize((Wf, H))
            if done_at:
                im = Image.blend(im, Image.new("RGB", im.size,
                                               "white"), 0.5)
            x = marg + j * (Wf + GAP)
            cv.paste(im, (x, y))
            if j == 1:
                dr.rectangle([x, y, x + Wf - 1, y + H - 1],
                             outline=(220, 30, 30), width=4)
            if done_at:
                dr.rectangle([x + 4, y + 4, x + 4 +
                              small.getbbox(
                                  f"done @ {r['steps']}")[2] + 8,
                              y + 28], fill=(255, 255, 255))
                dr.text((x + 8, y + 6), f"done @ {r['steps']}",
                        fill=(180, 0, 0), font=small)
        dr.text((marg - 12 - font.getbbox(lab)[2],
                 y + (H - 30) // 2), lab, fill="black", font=font)
        oc = outcome(r, env)
        dr.text((marg + len(cols) * (Wf + GAP) + 10,
                 y + (H - 30) // 2), oc, fill="#333", font=font)
    cv.save(path, quality=92)
    return path


def main():
    os.makedirs(OUTD, exist_ok=True)
    figs = []
    r3b_lc = {(r["exp"], r["env"], r["seed"], r["arm"]): r
              for env in ("lift", "pusht")
              for r in load_rows("longchunk", env)}
    r3b_bu = {(r["env"], r["seed"], r.get("budget"), r["arm"]): r
              for env in ("lift", "pusht")
              for r in load_rows("budget", env)}

    delay = 2
    # A) longchunk lift seed 100019 (demo videos)
    spec = [("longchunk_lift_seed100019", "longchunk", "lift", 100019,
             ["replan", "rd_s80", "rd_s100"]),
            ("longchunk_lift_seed100000", "longchunk", "lift", 100000,
             ["nodist_full", "rd_s100", "rd_s80", "rd_s60", "rd_s40",
              "rd_s20", "replan"]),
            ("longchunk_pusht_seed100000", "longchunk", "pusht",
             100000,
             ["nodist_full", "rd_s100", "rd_s80", "rd_s60", "rd_s40",
              "rd_s20", "replan"])]
    for name, exp, env, seed, arms in spec:
        rb = {arm: r3b_lc.get((exp, env, seed, arm)) for arm in arms}
        built = build(name, exp, env, seed, arms, rb, delay)
        if not built:
            print("skip", name, missing[-1:] or "")
            continue
        rows, cols = built
        render(rows, cols, delay, env, os.path.join(OUTD, name + ".jpg"))
        figs.append((name, exp, env, seed, None, rows, cols))
        print(f"{name}: d={rows[0][2]['update_step_eff']} cols={cols} "
              f"frames={[f[1] for f in rows[0][1]]}")
        for lab, _, r in rows:
            print("   ", lab, "->", outcome(r, env))

    # D) budget figures
    for env in ("lift", "pusht"):
        for b in (7, 10, 20):
            arms = ["vanilla", "replan", "rd_s20", "rd_s40", "rd_s60",
                    "rd_s80"]
            rb = {a: r3b_bu.get((env, 100000,
                                 float(b) if a != "vanilla" else None,
                                 a)) or
                    r3b_bu.get((env, 100000, float(b), a))
                  for a in arms}
            name = f"budget_{env}_seed100000_b{b}"
            built = build(name, "budget", env, 100000, arms, rb, delay)
            if not built:
                print("skip", name)
                continue
            rows, cols = built
            render(rows, cols, delay, env,
                   os.path.join(OUTD, name + ".jpg"))
            figs.append((name, "budget", env, 100000, b, rows, cols))
            print(f"{name}: d={rows[0][2]['update_step_eff']} "
                  f"cols={cols}")
            for lab, _, r in rows:
                print("   ", lab, "->", outcome(r, env))

    PHRASE = {"lift": "the cube is teleported a few cm during the "
                      "approach",
              "pusht": "the T-block is teleported 100 px"}
    caps = ["# robot_frames figure captions\n"]
    for name, exp, env, seed, b, rows, cols in figs:
        oc = "; ".join(f"{l}: {outcome(r, env)}" for l, _, r in rows)
        caps.append(f"### `{name}.jpg`\n- setting: {exp} {env}, "
                    f"seed {seed}"
                    + (f", budget B={b}" if b else "") +
                    f", d={rows[0][2]['update_step_eff']}\n"
                    f"- outcomes: {oc}\n```latex\n"
                    "\\begin{figure*}[t]\\centering\n"
                    f"\\includegraphics[width=\\textwidth]"
                    f"{{figures/robot_frames/{name}.jpg}}\n"
                    f"\\caption{{Lift/PushT robot task; at step "
                    f"$d$ {PHRASE[env]} (a goal change). Rows: arm "
                    f"behaviours at renoising strength $s$ "
                    f"($s{{=}}1$ is a fresh replan). Columns: env "
                    f"steps relative to the change; the red box marks "
                    f"the first post-change replan/update"
                    + ("; all arms use the same per-step compute budget "
                       f"$B={b}$" if b else "") + ".}}\n"
                    f"\\label{{fig:{name.lower()}}}\n"
                    "\\end{figure*}\n```\n")
    open(os.path.join(OUTD, "captions.md"), "w").write("\n".join(caps))
    print("missing:", missing)


if __name__ == "__main__":
    main()
