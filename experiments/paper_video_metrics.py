"""Paper metrics for video RD rows -> results/paper/video_metrics.jsonl.

One output row per input row in results/v1_s*.jsonl / results/v1n_*.jsonl
that has a video_path on disk. Metrics: CLIP-T to c_new (instruction),
CLIP-T to c0, LPIPS and pixel MSE vs the source video — computed with the
same loaders/helpers as experiments/v4_optimal_s.

    python -m experiments.paper_video_metrics --device cuda
"""

import argparse
import glob
import json
import os

import torch
import torch.nn.functional as F

from ltx_video.inference import load_media_file
from experiments.v4_optimal_s import _load_metrics, video_metrics

H, W, NF = 512, 768, 97  # v1_rd_curve defaults
KEEP = ("experiment", "arm", "source_id", "pair_id", "tier", "s",
        "sigma_swap", "seed", "c0", "instruction", "video_path")


def load_clip(path, H, W):
    """mp4 -> (1,3,f,H,W) float in [0,1]."""
    import imageio.v2 as imageio
    rdr = imageio.get_reader(path)
    frames = [torch.from_numpy(f) for f in rdr]
    rdr.close()
    t = torch.stack(frames).permute(3, 0, 1, 2)[None].float() / 255.
    if t.shape[-2:] != (H, W):
        t = F.interpolate(t.reshape(-1, 3, *t.shape[-2:]),
                          size=(H, W), mode="bilinear",
                          align_corners=False).reshape(
            1, 3, -1, H, W)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(8)

    root = os.path.abspath(args.results)
    clip, proc, lp = _load_metrics(args.device)
    sources = {r["source_id"]: r for r in
               (json.loads(l) for l in open(
                   os.path.join(root, "video", "sources",
                                "sources.jsonl")))}
    media_cache = {}

    def media(src_id):
        if src_id not in media_cache:
            media_cache[src_id] = load_media_file(
                media_path=os.path.join(
                    os.path.dirname(root),
                    sources[src_id]["path"]),
                height=H, width=W, max_frames=NF, padding=(0, 0, 0, 0))
        return media_cache[src_id]

    out_path = os.path.join(
        root, "paper", f"video_metrics_shard{args.shard}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = 0
    rows = []
    for fp in sorted(glob.glob(os.path.join(root, "v1_s*.jsonl"))) + \
            sorted(glob.glob(os.path.join(root, "v1n_*.jsonl"))):
        for line in open(fp):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows = rows[args.shard::args.num_shards]
    print(f"shard {args.shard}/{args.num_shards}: {len(rows)} rows",
          flush=True)
    with open(out_path, "w") as fo:
        for r in rows:
            vp = r.get("video_path")
            if not vp:
                continue
            p = os.path.join(os.path.dirname(root), vp)
            if not os.path.exists(p):
                continue
            try:
                out = load_clip(p, H, W).to(args.device)
                m = video_metrics(clip, proc, lp, out,
                                  media(r["source_id"]),
                                  r.get("instruction", ""),
                                  r.get("c0", ""), args.device)
            except Exception as e:
                print(f"skip {vp}: {e!r}", flush=True)
                continue
            row = {k: r.get(k) for k in KEEP}
            row.update(m)
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            n += 1
            if args.limit and n >= args.limit:
                break
            if n % 20 == 0:
                print(f"{n} clips", flush=True)
    print(f"wrote {out_path} ({n} clips)")


if __name__ == "__main__":
    main()
