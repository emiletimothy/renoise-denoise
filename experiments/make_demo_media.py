"""Build demo media for experiments/demo_report.py under results/figures/demo.

For each curated (source, pair):
  1. s-grid JPG: columns [source | s=0.8 | s=0.6 | s=0.4 | s=0.2
     | s=0 (full renoise) | swap 0.5 (fresh generation)],
     rows = frames {5%, 50%, 95%}, 1600 px wide, quality ~82.
  2. triptych MP4: [source | RD s=0.2 | s=0 (full renoise)] hstacked,
     synced, label strip above each panel, libx264/yuv420p, <=1500 px wide.

Needs numpy + PIL + imageio-ffmpeg:

    /private/tmp/figenv/bin/python -m experiments.make_demo_media
"""

import os

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAIRS = [
    ("cat_garden", "v_t3_tiger"),
    ("sailboat_lake", "v_t2_marina"),
    ("city_walk", "v_t2_rain"),
    ("forest_path", "v_t4_forest2desert"),
    ("city_walk", "v_t3_dance"),
]
COLS = [("source", None), ("s=0.8", "0.8"), ("s=0.6", "0.6"),
        ("s=0.4", "0.4"), ("s=0.2", "0.2"), ("s=0 (full renoise)", "0.0"),
        ("swap 0.5 (fresh generation)", "swap0.5")]
TRIP = [("source", None), ("RD s=0.2", "0.2"),
        ("s=0 (full renoise)", "0.0")]
FRAC = (0.05, 0.5, 0.95)
GRID_W = 1600
TRIP_W = 1500


def clip_path(clips_dir, src, pair, suffix):
    return os.path.join(clips_dir, f"{src}__{pair}__s{suffix}__0.mp4") \
        if suffix not in ("swap0.5", "swap0.75") \
        else os.path.join(clips_dir, f"{src}__{pair}__{suffix}__0.mp4")


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        for p in ("/System/Library/Fonts/Helvetica.ttc",
                  "/System/Library/Fonts/SFNSText.ttf"):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def read_frames(path, fracs):
    try:
        rdr = imageio.get_reader(path)
        n = rdr.count_frames()
        idxs = [min(int(f * n), n - 1) for f in fracs]
        return [Image.fromarray(rdr.get_data(i)) for i in idxs]
    except Exception:
        return None
    finally:
        try:
            rdr.close()
        except Exception:
            pass


def make_grid(clips_dir, src_dir, src, pair, out_path):
    cell_w = (GRID_W - 4 * (len(COLS) + 1)) // len(COLS)
    cols, cell_h = [], None
    for label, suf in COLS:
        path = os.path.join(src_dir, f"{src}.mp4") if suf is None \
            else clip_path(clips_dir, src, pair, suf)
        fr = read_frames(path, FRAC)
        if fr is None:
            print(f"  !! missing {path}")
            return None
        cell_h = cell_h or round(fr[0].height * cell_w / fr[0].width)
        cols.append([f.resize((cell_w, cell_h), Image.LANCZOS)
                     for f in fr])
    pad, lab_h = 4, 30
    W = len(COLS) * (cell_w + pad) + pad
    H = lab_h + len(FRAC) * (cell_h + pad) + pad
    grid = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(grid)
    fnt = font(20)
    for c, (label, _) in enumerate(COLS):
        dr.text((pad + c * (cell_w + pad) + 2, 4), label,
                fill="black", font=fnt)
        for r in range(len(FRAC)):
            grid.paste(cols[c][r],
                       (pad + c * (cell_w + pad), lab_h + r * (cell_h + pad)))
    grid.save(out_path, quality=82)
    return out_path


def make_triptych(clips_dir, src_dir, src, pair, out_path):
    sep, lab_h = 4, 28
    paths = [os.path.join(src_dir, f"{src}.mp4") if suf is None
             else clip_path(clips_dir, src, pair, suf)
             for _, suf in TRIP]
    readers = []
    try:
        readers = [imageio.get_reader(p) for p in paths]
        n = min(r.count_frames() for r in readers)
        probe = np.asarray(readers[0].get_data(0))
        h0, w0 = probe.shape[:2]
        w = 2 * ((TRIP_W - (len(TRIP) - 1) * sep) // len(TRIP) // 2)
        h = 2 * round(h0 * w / w0 / 2)
        fnt = font(20)
        strip = Image.new("RGB",
                          (len(TRIP) * w + (len(TRIP) - 1) * sep, lab_h),
                          (20, 22, 26))
        dr = ImageDraw.Draw(strip)
        for c, (label, _) in enumerate(TRIP):
            dr.text((c * (w + sep) + 6, 3), label,
                    fill=(220, 224, 230), font=fnt)
        strip_a = np.asarray(strip)
        bar = np.full((h, sep, 3), 30, np.uint8)
        wr = imageio.get_writer(
            out_path, fps=20, codec="libx264", quality=7,
            pixelformat="yuv420p",
            ffmpeg_log_level="error",
            macro_block_size=None)
        for i in range(n):
            parts = []
            for r in readers:
                f = Image.fromarray(np.asarray(r.get_data(i)))
                parts.append(np.asarray(
                    f.resize((w, h), Image.BILINEAR)))
            row = np.concatenate(
                [parts[0], bar, parts[1], bar, parts[2]], axis=1)
            wr.append_data(np.concatenate([strip_a, row], axis=0))
        wr.close()
        return out_path
    except Exception as e:
        print(f"  !! triptych {out_path}: {e!r}")
        return None
    finally:
        for r in readers:
            try:
                r.close()
            except Exception:
                pass


def main():
    root = os.path.join(os.path.dirname(__file__), "..", "results")
    root = os.path.abspath(root)
    clips_dir = os.path.join(root, "video", "v1")
    src_dir = os.path.join(root, "video", "sources")
    out_dir = os.path.join(root, "figures", "demo")
    os.makedirs(out_dir, exist_ok=True)
    print("ffmpeg:", imageio_ffmpeg.get_ffmpeg_exe())
    for src, pair in PAIRS:
        print(f"{src} / {pair}")
        g = make_grid(clips_dir, src_dir, src, pair,
                      os.path.join(out_dir, f"grid_{src}__{pair}.jpg"))
        print("  grid:", g)
        t = make_triptych(clips_dir, src_dir, src, pair,
                          os.path.join(out_dir,
                                       f"triptych_{src}__{pair}.mp4"))
        print("  triptych:", t)


if __name__ == "__main__":
    main()
