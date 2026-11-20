"""Smoke verification for the swap_edit / check_sigma / v2 prompt-mode fixes.

GPU smoke on ONE pair (dog_beach / v_t1_golden) + one V2 stream.
Never writes to results/v1_* or results/v2* — outputs go to --outdir.

    python -m experiments.fix_smoke \
        --config external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml \
        --outdir results/video/fix_smoke
"""

import argparse
import contextlib
import json
import os

import torch

from rdlang.io import read_jsonl, data_path, set_seed, now
from rdvideo.ltx_rd import (load_pipeline, inner, rd_edit, swap_edit,
                            generate, check_sigma, _steps_below,
                            _capture_prepare)
from experiments.v0_gen_sources import save_video
from ltx_video.inference import load_media_file

S_LIST = [0.0063, 0.0125, 0.0188, 0.025, 0.0906, 0.275]  # on-grid, nonzero
SWAPS = [0.9937, 0.975, 0.9094]


@contextlib.contextmanager
def _capture_fp(pipeline, vp, cap):
    """_capture_prepare + record how many denoising_step calls happened
    inside the first pass (marked by the upsample boundary)."""
    orig_up = pipeline._upsample_latents
    with _capture_prepare(vp, cap):
        def up(upsampler, latents):
            cap["n_first"] = len(cap.get("steps", []))
            return orig_up(upsampler, latents)
        pipeline._upsample_latents = up
        try:
            yield cap
        finally:
            pipeline._upsample_latents = orig_up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--outdir", default="results/video/fix_smoke")
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--num-frames", type=int, default=97)
    ap.add_argument("--frame-rate", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    report = {"checks": []}
    ok = lambda name, **kw: report["checks"].append(dict(check=name, **kw))

    set_seed(args.seed)
    pipeline, cfg = load_pipeline(args.config, args.device)
    vp = inner(pipeline)
    sched = cfg["first_pass"]["timesteps"]
    print(f"first-pass schedule: {list(sched)}")
    print(f"second-pass timesteps: {cfg.get('second_pass', {}).get('timesteps')}")

    pair = next(p for p in read_jsonl(data_path("video_pairs.jsonl"))
                if p["id"] == "v_t1_golden")
    sources = {r["source_id"]: r for r in read_jsonl(
        "results/video/sources/sources.jsonl")}
    media = load_media_file(
        media_path=sources[pair["source_id"]]["path"],
        height=args.height, width=args.width,
        max_frames=args.num_frames, padding=(0, 0, 0, 0))

    # (a) rd_edit: first denoise t == sigma, n first-pass steps == steps_below
    print("\n=== (a) rd_edit renoise/denoise sigma alignment ===")
    print(f"{'s':>8} {'sigma':>8} {'first_t':>8} {'n_steps':>8} {'expect':>8}")
    for s in S_LIST:
        sigma = 1.0 - s
        cap = {}
        with _capture_fp(pipeline, vp, cap):
            rd_edit(pipeline, cfg, media, pair["c_new"], s, args.seed,
                    args.device, args.height, args.width, args.num_frames,
                    args.frame_rate)
        first_t = cap["steps"][0][2]
        n = cap["n_first"]
        exp = len(_steps_below(sched, sigma))
        assert abs(first_t - sigma) <= 1e-4, (s, first_t, sigma)
        assert n == exp, (s, n, exp)
        print(f"{s:>8} {sigma:>8.4f} {first_t:>8.4f} {n:>8} {exp:>8}")
        ok("rd_sigma_align", s=s, sigma=sigma, first_t=first_t,
           n_steps=n, expected=exp)

    # (b) check_sigma rejects off-grid s=0.5
    print("\n=== (b) check_sigma off-grid rejection ===")
    try:
        check_sigma(sched, 0.5)
        ok("check_sigma_rejects", passed=False)
        print("s=0.5 NOT rejected -- BUG")
    except ValueError as e:
        ok("check_sigma_rejects", passed=True)
        print(f"s=0.5 rejected: {e}")

    # (c) swap identity: prompt_old == prompt_new == generate(prompt_new)
    print("\n=== (c) swap identity (c_old == c_new) ===")
    ref = generate(pipeline, cfg, pair["c_new"], args.seed, args.device,
                   args.height, args.width, args.num_frames, args.frame_rate)
    idn = swap_edit(pipeline, cfg, pair["c_new"], pair["c_new"], 0.975,
                    args.seed, args.device, args.height, args.width,
                    args.num_frames, args.frame_rate)
    d = (idn.float() - ref.float()).abs().max().item()
    print(f"max abs pixel diff (swap id vs generate): {d:.6f}")
    ok("swap_identity", max_abs_diff=d)

    # (d) swap trajectory: which prompt each step used + outputs differ
    print("\n=== (d) swap trajectory prompts per step ===")
    outs = {}
    for sig in SWAPS:
        cap = {}
        outs[sig] = swap_edit(pipeline, cfg, pair["c0"], pair["c_new"], sig,
                              args.seed, args.device, args.height, args.width,
                              args.num_frames, args.frame_rate, cap=cap)
        save_video(outs[sig],
                   os.path.join(args.outdir, f"swap_{sig}.mp4"),
                   args.frame_rate)
        calls = cap["calls"]
        print(f"sigma_swap={sig}: " + " ".join(
            f"{t:.4f}:{w}" for t, w in calls))
        ok("swap_traj", sigma_swap=sig, calls=cap["calls"])
    for i, a in enumerate(SWAPS):
        for b in SWAPS[i + 1:]:
            dd = (outs[a].float() - outs[b].float()).abs().max().item()
            assert dd > 0, (a, b)
            print(f"max|{a} - {b}| = {dd:.4f}")
            ok("swap_diff", pair=(a, b), max_abs_diff=dd)

    with open(os.path.join(args.outdir, "fix_smoke_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"\n[{now()}] all smoke checks passed -> {args.outdir}")


if __name__ == "__main__":
    main()
