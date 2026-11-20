"""V1: the video RD tradeoff curve.

For each (source video, prompt-update) pair, sweep preservation s and save
edited clips. Arms: rd / regen (s=0) / naive mid-trajectory swap.

    python -m experiments.v1_rd_curve --config configs/ltxv-2b-0.9.8-distilled.yaml \
        --s-list 0,0.025,0.0906,0.275 --out results/v1.jsonl --video-dir results/video/v1
"""

import argparse
import os
import re

import torch

from rdlang.io import read_jsonl, append_jsonl, data_path, set_seed, now
from rdvideo.ltx_rd import load_pipeline, rd_edit, swap_edit
from experiments.v0_gen_sources import save_video
from ltx_video.inference import load_media_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pairs", default="video_pairs.jsonl")
    ap.add_argument("--sources", default="results/video/sources/sources.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--video-dir", default="results/video/v1")
    ap.add_argument("--s-list",
                    default="0,0.0063,0.0125,0.0188,0.025,0.0906,0.275",
                    help="preservation s; 1-s must be a first-pass schedule "
                         "step (or s=0 for regen)")
    ap.add_argument("--swap-at", default="0.9937,0.975,0.9094",
                    help="sigma_swap values for the naive-swap arm; each must "
                         "be a first-pass schedule step below 1.0")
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
    split = lambda v: [x for x in re.split(r"[,;]", v) if x]
    s_list = [float(v) for v in split(args.s_list)]
    swap_list = [float(v) for v in split(args.swap_at)]
    pairs = read_jsonl(data_path(args.pairs))
    sources = {r["source_id"]: r for r in read_jsonl(args.sources)}

    jobs = [p for p in pairs if p["source_id"] in sources]
    jobs = jobs[args.shard::args.num_shards]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[{now()}] {len(jobs)} video edit jobs")

    for p in jobs:
        media = load_media_file(
            media_path=sources[p["source_id"]]["path"],
            height=args.height, width=args.width,
            max_frames=args.num_frames, padding=(0, 0, 0, 0))
        for seed in range(args.seed, args.seed + args.n_seeds):
            for s in s_list:
                out = rd_edit(pipeline, cfg, media, p["c_new"], s,
                              seed, args.device, args.height, args.width,
                              args.num_frames, args.frame_rate)
                vpath = os.path.join(
                    args.video_dir, f"{p['source_id']}__{p['id']}__s{s}__{seed}.mp4")
                save_video(out, vpath, args.frame_rate)
                append_jsonl(args.out, dict(
                    experiment="v1_rd_curve", arm="rd",
                    source_id=p["source_id"], pair_id=p["id"], tier=p["tier"],
                    c0=p["c0"], instruction=p["c_new"], s=s,
                    sigma=round(1 - s, 4), seed=seed, video_path=vpath))
                print(f"  {p['source_id']} x {p['id']} s={s} -> {vpath}")

            for sig in swap_list:
                out = swap_edit(pipeline, cfg, p["c0"], p["c_new"], sig,
                                seed, args.device, args.height, args.width,
                                args.num_frames, args.frame_rate)
                vpath = os.path.join(
                    args.video_dir,
                    f"{p['source_id']}__{p['id']}__swap{sig}__{seed}.mp4")
                save_video(out, vpath, args.frame_rate)
                append_jsonl(args.out, dict(
                    experiment="v1_rd_curve", arm="swap",
                    source_id=p["source_id"], pair_id=p["id"], tier=p["tier"],
                    c0=p["c0"], instruction=p["c_new"], s=None,
                    sigma_swap=sig, seed=seed, video_path=vpath))
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
