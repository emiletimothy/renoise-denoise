"""V4: backtracking choice of renoise strength s* (Algorithm 2).

Per (pair, seed), on the shared-noise grid s_1..s_K (noise levels, ascending):
  probe x-hat_1(y_k, c') and x-hat_1(y_k, c) via one Euler step to t=0 and log
      g_k = (1-s_k)/s_k^3 * ||x1' - x1||^2,   F-hat_k = ||x1' - x||^2
  then run the real rd_edit (multiscale) at sigma=s_k and log
      F_actual_k = ||X'_firstpass - x||^2
plus video metrics (CLIP-T to c_new/c0, LPIPS vs source, pixel MSE) on every
output. References: regen (s=1) and source (s=0). The lambda sweep of
Algorithm 2 runs offline in v4_analyze.py — nothing logged depends on it.

Latent quantities live in the FIRST-PASS latent space (media resized to
first-pass dims). Invariant checks (shared eps, probe y == rd_edit y,
x-hat_1 hook residual) go to <out>.checks.jsonl.

    python -m experiments.v4_optimal_s --config external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml \
        --out results/v4.jsonl --video-dir results/video/v4 --n-seeds 3
"""

import argparse
import os
import re

import torch

from rdlang.io import read_jsonl, append_jsonl, data_path, set_seed, now
from rdvideo.ltx_rd import (load_pipeline, rd_edit, probe_x1, inner,
                            _capture_first_pass)
from experiments.v0_gen_sources import save_video
from ltx_video.inference import load_media_file

GRID = [0.725, 0.9094, 0.975, 0.9812, 0.9875, 0.9937]  # noise levels, k=1..K


# ------------------------------------------------------------- metrics

def _load_metrics(device):
    from transformers import CLIPModel, CLIPProcessor
    import lpips
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    lp = lpips.LPIPS(net="alex").to(device)
    return clip, proc, lp


@torch.no_grad()
def _clip_t(clip, proc, frames_u8, prompt, device, n=16):
    """Mean cosine similarity between ``prompt`` and n uniform frames."""
    idx = torch.linspace(0, len(frames_u8) - 1, n).round().long()
    imgs = [frames_u8[i] for i in idx]
    ti = proc(text=[prompt], return_tensors="pt", padding=True).to(device)
    ii = proc(images=imgs, return_tensors="pt").to(device)
    t = clip.get_text_features(**ti)
    v = clip.get_image_features(**ii)
    t = t / t.norm(dim=-1, keepdim=True)
    v = v / v.norm(dim=-1, keepdim=True)
    return float((v @ t.T).mean())


@torch.no_grad()
def video_metrics(clip, proc, lp, out, media, c_new, c0, device):
    """out: (1,3,f,H,W) in [0,1]; media: (1,3,f,H,W) in [-1,1]."""
    out_f = out[0].permute(1, 0, 2, 3).float()          # (f,3,H,W)
    src_f = ((media[0].permute(1, 0, 2, 3).float() + 1) / 2
             ).clamp(0, 1).to(out_f.device)
    frames_u8 = (out_f * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    lp_vals = []
    for i in range(0, len(out_f), 16):
        a = (out_f[i:i + 16] * 2 - 1).to(device)
        b = (src_f[i:i + 16] * 2 - 1).to(device)
        lp_vals.append(lp(a, b).view(-1).cpu())
    return dict(
        clip_t_new=_clip_t(clip, proc, frames_u8, c_new, device),
        clip_t_old=_clip_t(clip, proc, frames_u8, c0, device),
        lpips=float(torch.cat(lp_vals).mean()),
        pix_mse=float(((out_f - src_f) ** 2).mean()),
    )


# ------------------------------------------------------------- driver

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pairs", default="video_pairs.jsonl")
    ap.add_argument("--sources", default="results/video/sources/sources.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--video-dir", default="results/video/v4")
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
    clip, proc, lp = _load_metrics(args.device)
    pairs = read_jsonl(data_path(args.pairs))
    sources = {r["source_id"]: r for r in read_jsonl(args.sources)}
    checks_path = re.sub(r"\.jsonl$", "", args.out) + "_checks.jsonl"

    jobs = [p for p in pairs if p["source_id"] in sources]
    jobs = jobs[args.shard::args.num_shards]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[{now()}] {len(jobs)} jobs x {len(GRID)} grid x {args.n_seeds} seeds")

    for p in jobs:
        media = load_media_file(
            media_path=sources[p["source_id"]]["path"],
            height=args.height, width=args.width,
            max_frames=args.num_frames, padding=(0, 0, 0, 0))
        for seed in range(args.seed, args.seed + args.n_seeds):
            checks, epss, probes = {}, [], {}
            for k, s in enumerate(GRID, start=1):
                probes[k] = {}
                for tag, prompt in (("new", p["c_new"]), ("old", p["c0"])):
                    r = probe_x1(pipeline, cfg, media, prompt, s, seed,
                                 args.device, args.height, args.width,
                                 args.num_frames, args.frame_rate)
                    probes[k][tag] = r
                    epss.append(r["eps"])
                    # hook check: patchified x1 == sample - t * v
                    sample, v, t = r["steps"][-1]
                    tok, _ = inner(pipeline).patchifier.patchify(r["x1"])
                    resid = (tok - (sample - t * v)).abs().max().item()
                    scale = (sample - t * v).abs().max().item()
                    checks.setdefault("x1_hook_max", []).append(
                        dict(k=k, tag=tag, abs=resid, rel=resid / max(scale, 1e-12)))
                    # y == (1-s)x + s*eps
                    yres = (r["y"] - ((1 - s) * r["x"] + s * r["eps"])).abs()
                    checks.setdefault("y_mix", []).append(
                        dict(k=k, tag=tag, abs=yres.max().item()))
            eps_dev = max(
                (e - epss[0]).abs().max().item() for e in epss[1:])
            x_dev = max(
                (probes[k][tag]["x"] - probes[1]["new"]["x"]).abs().max().item()
                for k in range(1, len(GRID) + 1) for tag in ("new", "old"))
            append_jsonl(checks_path, dict(
                experiment="v4_optimal_s", type="invariants",
                source_id=p["source_id"], pair_id=p["id"], seed=seed,
                eps_max_dev=eps_dev, x_max_dev=x_dev,
                y_mix_max=max(c["abs"] for c in checks["y_mix"]),
                x1_hook_max_abs=max(c["abs"] for c in checks["x1_hook_max"]),
                x1_hook_max_rel=max(c["rel"] for c in checks["x1_hook_max"])))
            print(f"  checks {p['source_id']}x{p['id']} s{seed}: "
                  f"eps_dev={eps_dev:.2e} x_dev={x_dev:.2e} "
                  f"ymix={max(c['abs'] for c in checks['y_mix']):.2e} "
                  f"x1hook_rel={max(c['rel'] for c in checks['x1_hook_max']):.2e}")

            for k, s in enumerate(GRID, start=1):
                pn, po = probes[k]["new"], probes[k]["old"]
                dx1 = pn["x1"] - po["x1"]
                g = ((1 - s) / s ** 3 * (dx1 ** 2).sum()).item()
                f_hat = ((pn["x1"] - pn["x"]) ** 2).sum().item()
                cap = {}
                with _capture_first_pass(pipeline, inner(pipeline), cap):
                    out = rd_edit(pipeline, cfg, media, p["c_new"], 1 - s,
                                  seed, args.device, args.height, args.width,
                                  args.num_frames, args.frame_rate)
                f_act = ((cap["x1_first"] - pn["x"]) ** 2).sum().item()
                y_dev = (cap["y"] - pn["y"]).abs().max().item()
                vpath = os.path.join(
                    args.video_dir,
                    f"{p['source_id']}__{p['id']}__s{s}__{seed}.mp4")
                save_video(out, vpath, args.frame_rate)
                m = video_metrics(clip, proc, lp, out, media,
                                  p["c_new"], p["c0"], args.device)
                append_jsonl(args.out, dict(
                    experiment="v4_optimal_s", arm="rd",
                    source_id=p["source_id"], pair_id=p["id"], tier=p["tier"],
                    c0=p["c0"], c_new=p["c_new"], seed=seed, s=s, k=k,
                    g=g, F_hat=f_hat, F_actual=f_act,
                    dx1_sq=float((dx1 ** 2).sum()), numel=pn["x"].numel(),
                    y_dev=y_dev, video_path=vpath, **m))
                print(f"  {p['source_id']}x{p['id']} k={k} s={s} "
                      f"g={g:.3e} Fhat={f_hat:.3e} Factual={f_act:.3e} "
                      f"y_dev={y_dev:.2e}")

            out = rd_edit(pipeline, cfg, media, p["c_new"], 0.0,
                          seed, args.device, args.height, args.width,
                          args.num_frames, args.frame_rate)
            vpath = os.path.join(
                args.video_dir,
                f"{p['source_id']}__{p['id']}__regen__{seed}.mp4")
            save_video(out, vpath, args.frame_rate)
            m = video_metrics(clip, proc, lp, out, media,
                              p["c_new"], p["c0"], args.device)
            append_jsonl(args.out, dict(
                experiment="v4_optimal_s", arm="regen",
                source_id=p["source_id"], pair_id=p["id"], tier=p["tier"],
                c0=p["c0"], c_new=p["c_new"], seed=seed, s=1.0, k=None,
                video_path=vpath, **m))
            src_out = ((media + 1) / 2).clamp(0, 1)
            src_m = video_metrics(clip, proc, lp, src_out, media,
                                  p["c_new"], p["c0"], args.device)
            append_jsonl(args.out, dict(
                experiment="v4_optimal_s", arm="source",
                source_id=p["source_id"], pair_id=p["id"], tier=p["tier"],
                c0=p["c0"], c_new=p["c_new"], seed=seed, s=0.0, k=0,
                video_path=sources[p["source_id"]]["path"], **src_m))
        print(f"  {p['source_id']} x {p['id']} done")
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
