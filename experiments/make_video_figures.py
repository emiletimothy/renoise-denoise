"""Build legible RD figures from video/v1.

For each chosen (source, pair):
  1. s-grid PNG: columns [source | s=.8 .6 .4 .2 | s=0 (regen) | swap0.5],
     rows = frames {5%, 50%, 95%} — the continuum visualized.
  2. triptych MP4: [source | rd s=0.5 | regen s=0] hstacked, synced.

    /tmp/figenv/bin/python -m experiments.make_video_figures \
        --results results --out results/figures
"""

import argparse
import glob
import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

PAIRS = [
    ("sailboat_lake", "v_t3_submarine"),
    ("meadow_hiker", "v_t3_hiker2sprint"),
    ("forest_path", "v_t4_forest2desert"),
    ("drone_sky", "v_t3_drone2bird"),
    ("dog_beach", "v_t2_robotdog"),
    # graded style/weather edits interpolate best
    ("meadow_hiker", "v_t2_snow"),
    ("forest_path", "v_t2_watercolor"),
    ("city_walk", "v_t2_noir"),
    ("cat_garden", "v_t3_tiger"),
    ("cat_garden", "v_t4_cat2space"),  # failure-mode example at high s
    # near-field / mid-field / steering batch (data/video_pairs_near.jsonl)
    ("meadow_hiker", "v_t1_autumn"),
    ("city_walk", "v_t1_sunset"),
    ("cat_garden", "v_t1_blackcat"),
    ("sailboat_lake", "v_t2_fog"),
    ("city_walk", "v_t2_rain"),
    ("sailboat_lake", "v_t2_marina"),
    ("sailboat_lake", "v_t3_reverse"),
    ("meadow_hiker", "v_t3_approach"),
    ("city_walk", "v_t3_dance"),
]
COLS = [("source", None), ("s=0.8", "0.8"), ("s=0.6", "0.6"),
        ("s=0.4", "0.4"), ("s=0.2", "0.2"), ("s=0.0 (regen)", "0.0"),
        ("swap 0.5", "swap0.5")]
FRAC = (0.05, 0.5, 0.95)


def clip_path(clips_dir, src, pair, suffix):
    return os.path.join(clips_dir, f"{src}__{pair}__s{suffix}__0.mp4") \
        if suffix not in ("swap0.5", "swap0.75") \
        else os.path.join(clips_dir, f"{src}__{pair}__{suffix}__0.mp4")


def read_frames(path, fracs):
    try:
        rdr = imageio.get_reader(path)
        n = rdr.count_frames()
        idxs = [min(int(f * n), n - 1) for f in fracs]
        return [Image.fromarray(rdr.get_data(i)) for i in idxs], n
    except Exception:
        return None, 0


def make_grid(clips_dir, src_dir, src, pair, out_path):
    rows, cell_w, cell_h = [], None, None
    for label, suf in COLS:
        path = os.path.join(src_dir, f"{src}.mp4") if suf is None \
            else clip_path(clips_dir, src, pair, suf)
        fr, _ = read_frames(path, FRAC)
        if fr is None:
            return None
        cell_w = cell_w or fr[0].width
        cell_h = cell_h or fr[0].height
        rows.append(fr)
    pad, lab_h = 4, 22
    W = len(COLS) * (cell_w + pad) + pad
    H = lab_h + len(FRAC) * (cell_h + pad) + pad
    grid = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(grid)
    for c, (label, _) in enumerate(COLS):
        dr.text((pad + c * (cell_w + pad) + 4, 4), label, fill="black")
        for r in range(len(FRAC)):
            grid.paste(rows[c][r],
                       (pad + c * (cell_w + pad), lab_h + r * (cell_h + pad)))
    grid.save(out_path)
    return out_path


def make_triptych(clips_dir, src_dir, src, pair, out_path, rd_s="0.4"):
    paths = [os.path.join(src_dir, f"{src}.mp4"),
             clip_path(clips_dir, src, pair, rd_s),
             clip_path(clips_dir, src, pair, "0.0")]
    readers = []
    for p in paths:
        try:
            readers.append(imageio.get_reader(p))
        except Exception:
            return None
    n = min(r.count_frames() for r in readers)
    w = imageio.get_writer(out_path, fps=20, quality=7)
    sep = 6
    for i in range(n):
        parts = [r.get_data(i) for r in readers]
        h = parts[0].shape[0]
        parts = [np.asarray(p) for p in parts]
        bar = np.full((h, sep, 3), 30, np.uint8)
        w.append_data(np.concatenate(
            [parts[0], bar, parts[1], bar, parts[2]], axis=1))
    w.close()
    for r in readers:
        r.close()
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    clips = os.path.join(args.results, "video", "v1")
    src_dir = os.path.join(args.results, "video", "sources")
    os.makedirs(args.out, exist_ok=True)
    for src, pair in PAIRS:
        g = make_grid(clips, src_dir, src, pair,
                      os.path.join(args.out, f"grid_{src}__{pair}.png"))
        t = make_triptych(clips, src_dir, src, pair,
                          os.path.join(args.out, f"triptych_{src}__{pair}.mp4"))
        print(src, pair, "grid:", bool(g), "triptych:", bool(t), flush=True)


if __name__ == "__main__":
    main()
