"""V2: sequential video condition tracking.

Prompt stream c0->cT applied to an evolving clip. Arms: rd (renoise previous
output to s), regen (fresh gen per update). Logs clips + per-update rows.

    python -m experiments.v2_sequential --config configs/ltxv-2b-0.9.8-distilled.yaml \
        --rd-s 0.5 --out results/v2.jsonl --video-dir results/v2_clips
"""

import argparse
import os

from rdlang.io import read_jsonl, append_jsonl, data_path, set_seed, now
from rdvideo.ltx_rd import load_pipeline, rd_edit, generate
from experiments.v0_gen_sources import save_video
from ltx_video.inference import load_media_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--streams", default="video_streams.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--video-dir", default="results/v2_clips")
    ap.add_argument("--rd-s", type=float, default=0.5)
    ap.add_argument("--arms", default="rd,regen")
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--num-frames", type=int, default=97)
    ap.add_argument("--frame-rate", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    pipeline, cfg = load_pipeline(args.config, args.device)
    streams = read_jsonl(data_path(args.streams))
    if args.limit:
        streams = streams[:args.limit]
    arms = args.arms.split(",")

    for st in streams:
        for arm in arms:
            s = args.rd_s if arm == "rd" else 0.0
            prev_path = None
            for tau, prompt in enumerate(st["prompts"]):
                if prev_path is None:
                    imgs = generate(pipeline, cfg, prompt, args.seed + tau,
                                    args.device, args.height, args.width,
                                    args.num_frames, args.frame_rate)
                else:
                    media = load_media_file(
                        media_path=prev_path, height=args.height,
                        width=args.width, max_frames=args.num_frames,
                        padding=(0, 0, 0, 0))
                    imgs = rd_edit(pipeline, cfg, media, prompt, s,
                                   args.seed + tau, args.device, args.height,
                                   args.width, args.num_frames, args.frame_rate)
                vpath = os.path.join(
                    args.video_dir,
                    f"{st['id']}__{arm}__tau{tau}__{args.seed}.mp4")
                save_video(imgs, vpath, args.frame_rate)
                append_jsonl(args.out, dict(
                    experiment="v2_sequential", arm=arm, stream_id=st["id"],
                    tau=tau, s=s, seed=args.seed, instruction=prompt,
                    source_path=prev_path, video_path=vpath))
                prev_path = vpath
            print(f"  {st['id']} arm={arm} done")
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
