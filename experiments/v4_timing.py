"""Wall-clock + call counts for Algorithm 2's probes vs RD edits vs regen.

For each (pair, seed 0) and repeat, times on one GPU (cuda-synchronized):
  probe   probe_x1 at every grid s under c' and c (one first-pass step each)
  rd      rd_edit at every grid s (first pass + upsample + refine + decode)
  regen   full multiscale generation under c'
and, per call, the number of transformer forwards and the time spent inside
them (the probe total also includes text encoding and the VAE encode of the
source, which a real selector would compute once and share).

    python -m experiments.v4_timing --config external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml \
        --out results/v4_timing.jsonl --limit 5 --repeats 3
"""

import argparse
import contextlib
import time

import torch

from rdlang.io import read_jsonl, append_jsonl, data_path, set_seed, now
from rdvideo.ltx_rd import load_pipeline, rd_edit, probe_x1, inner
from experiments.v4_optimal_s import GRID
from ltx_video.inference import load_media_file


@contextlib.contextmanager
def count_transformer(pipeline, acc):
    tr = inner(pipeline).transformer
    orig = tr.forward

    def fwd(*a, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = orig(*a, **kw)
        torch.cuda.synchronize()
        acc["n"] += 1
        acc["t"] += time.perf_counter() - t0
        return out

    tr.forward = fwd
    try:
        yield
    finally:
        tr.forward = orig


def timed(pipeline, fn):
    acc = dict(n=0, t=0.0)
    with count_transformer(pipeline, acc), torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    return dict(wall_s=wall, n_fwd=acc["n"], fwd_s=acc["t"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pairs", default="video_pairs.jsonl")
    ap.add_argument("--sources", default="results/video/sources/sources.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--num-frames", type=int, default=97)
    ap.add_argument("--frame-rate", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    set_seed(0)
    pipeline, cfg = load_pipeline(args.config, args.device)
    gpu = torch.cuda.get_device_name(0)
    sources = {r["source_id"]: r for r in read_jsonl(args.sources)}
    pairs = [p for p in read_jsonl(data_path(args.pairs))
             if p["source_id"] in sources]
    # spread over sources
    seen, jobs = set(), []
    for p in pairs:
        if p["source_id"] not in seen:
            seen.add(p["source_id"])
            jobs.append(p)
    jobs = jobs[:args.limit]
    dims = (args.height, args.width, args.num_frames, args.frame_rate)
    print(f"[{now()}] {gpu}: {len(jobs)} pairs x {args.repeats} repeats")

    def load(p):
        return load_media_file(media_path=sources[p["source_id"]]["path"],
                               height=args.height, width=args.width,
                               max_frames=args.num_frames,
                               padding=(0, 0, 0, 0))

    # warm-up (kernels, allocator, text encoder)
    m0 = load(jobs[0])
    timed(pipeline, lambda: rd_edit(pipeline, cfg, m0, jobs[0]["c_new"], 0.0,
                                    0, args.device, *dims))
    timed(pipeline, lambda: probe_x1(pipeline, cfg, m0, jobs[0]["c_new"],
                                     GRID[0], 0, args.device, *dims))

    for rep in range(args.repeats):
        for p in jobs:
            media = load(p)
            base = dict(experiment="v4_timing", gpu=gpu, rep=rep,
                        source_id=p["source_id"], pair_id=p["id"], seed=0)
            for s in GRID:
                for tag, prompt in (("new", p["c_new"]), ("old", p["c0"])):
                    r = timed(pipeline, lambda: probe_x1(
                        pipeline, cfg, media, prompt, s, 0, args.device,
                        *dims))
                    append_jsonl(args.out, dict(base, op="probe", s=s,
                                                prompt=tag, **r))
                r = timed(pipeline, lambda: rd_edit(
                    pipeline, cfg, media, p["c_new"], 1 - s, 0,
                    args.device, *dims))
                append_jsonl(args.out, dict(base, op="rd", s=s, **r))
            r = timed(pipeline, lambda: rd_edit(
                pipeline, cfg, media, p["c_new"], 0.0, 0, args.device, *dims))
            append_jsonl(args.out, dict(base, op="regen", s=1.0, **r))
            print(f"  rep {rep} {p['source_id']} x {p['id']} done", flush=True)
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
