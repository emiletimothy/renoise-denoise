"""V3: per-segment noise field — mid-clip condition change localized to a
temporal window.

Source clip is split at frame b. The committed prefix [0:b] is conditioned at
strength ~s_keep (near 1.0) as a frame-0 item (lerp'd into init latents —
hard constraint); the editable suffix [b:] is conditioned at strength s as a
frame-b conditioning item (soft, partially-preserved). Denoising then applies
the new prompt everywhere.

This is the Diffusion-Forcing-style per-frame noise schedule, expressed with
the model's native conditioning API.

    python -m experiments.v3_field --config configs/ltxv-2b-0.9.8-distilled.yaml \
        --boundary 48 --s-list 0.3,0.5,0.8 --out results/v3.jsonl \
        --video-dir results/video/v3
"""

import argparse
import os
import re

import torch

from rdlang.io import read_jsonl, append_jsonl, data_path, set_seed, now
from rdvideo.ltx_rd import load_pipeline, field_edit
from experiments.v0_gen_sources import save_video
from ltx_video.inference import load_media_file
from ltx_video.pipelines.pipeline_ltx_video import ConditioningItem


def _segment(media, start, end):
    seg = media[:, :, start:end].clone()
    # conditioning items need n_frames % 8 == 1
    n = seg.shape[2]
    seg = seg[:, :, : n - ((n - 1) % 8)]
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pairs", default="video_pairs.jsonl")
    ap.add_argument("--sources", default="results/video/sources/sources.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--video-dir", default="results/video/v3")
    ap.add_argument("--boundary", type=int, default=48,
                    help="frame index where the edit starts")
    ap.add_argument("--s-keep", type=float, default=1.0,
                    help="conditioning strength on the committed prefix")
    ap.add_argument("--s-list", default="0.3,0.5,0.8")
    ap.add_argument("--n-seeds", type=int, default=1)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--num-frames", type=int, default=97)
    ap.add_argument("--frame-rate", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    set_seed(args.seed)
    pipeline, cfg = load_pipeline(args.config, args.device)
    s_list = [float(v) for v in re.split(r"[,;]", args.s_list) if v]
    pairs = read_jsonl(data_path(args.pairs))
    sources = {r["source_id"]: r for r in read_jsonl(args.sources)}
    jobs = [p for p in pairs if p["source_id"] in sources]
    jobs = jobs[args.shard::args.num_shards]
    if args.limit:
        jobs = jobs[:args.limit]

    b_lat = args.boundary // 8 * 8  # media_frame_number must be %8==0
    for p in jobs:
        media = load_media_file(
            media_path=sources[p["source_id"]]["path"], height=args.height,
            width=args.width, max_frames=args.num_frames,
            padding=(0, 0, 0, 0))
        for s in s_list:
            for seed in range(args.seed, args.seed + args.n_seeds):
                items = [
                    ConditioningItem(
                        media_item=_segment(media, 0, b_lat),
                        media_frame_number=0,
                        conditioning_strength=args.s_keep),
                    ConditioningItem(
                        media_item=_segment(media, b_lat, media.shape[2]),
                        media_frame_number=b_lat,
                        conditioning_strength=s),
                ]
                out = field_edit(pipeline, cfg, items, p["c_new"], seed,
                                 args.device, args.height, args.width,
                                 args.num_frames, args.frame_rate)
                vpath = os.path.join(
                    args.video_dir,
                    f"{p['source_id']}__{p['id']}__b{args.boundary}__s{s}__{seed}.mp4")
                save_video(out, vpath, args.frame_rate)
                append_jsonl(args.out, dict(
                    experiment="v3_field", arm="field",
                    source_id=p["source_id"], pair_id=p["id"], tier=p["tier"],
                    c0=p["c0"], instruction=p["c_new"], s=s,
                    s_keep=args.s_keep, boundary=args.boundary, seed=seed,
                    video_path=vpath))
                print(f"  {p['source_id']} x {p['id']} s={s} done")
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
