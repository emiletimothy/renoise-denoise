"""I1: image renoise-denoise sweep on FLUX.1-dev.

For every (pair, seed), one renoising noise eps is shared across the grid of s:
  rd      Y = (1-s) X + s eps, denoised from s under c'
  regen   s = 1 from the same eps
  source  the source itself (s = 0)
and per pair the naive conditioning swap (the source's own trajectory under c down
to sigma, then c'). Sources are generated under c, so X ~ p_c with no VAE round trip.
rd rows also log Algorithm 2's probes g and F_hat (one extra NFE under c), which
experiments/i1_analyze.py turns into s*.

    python -m experiments.i1_rd_curve --out results/i1.jsonl --image-dir results/i1_images
"""

import argparse
import os
import time

import torch

from rdlang.io import append_jsonl, data_path, read_jsonl
from rdimage.flux_rd import FluxRD, check_equivalence
from rdimage.metrics import ImageMetrics

S_GRID = "0.3,0.5,0.6,0.7,0.75,0.8,0.85,0.88,0.9,0.92,0.94,0.96,0.98,0.99"


def sq(a, b):
    return float(((a.float() - b.float()) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=data_path("image_pairs.jsonl"))
    ap.add_argument("--sources", default=data_path("image_sources.jsonl"))
    ap.add_argument("--out", default="results/i1.jsonl")
    ap.add_argument("--image-dir", default="results/i1_images")
    ap.add_argument("--s-list", default=S_GRID)
    ap.add_argument("--swap-at", default="1,0.9,0.75,0.5")
    ap.add_argument("--seeds", default="8,16,67", help="renoising seeds")
    ap.add_argument("--source-seed", type=int, default=8)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="cap pairs (smoke runs)")
    args = ap.parse_args()

    grid = [float(v) for v in args.s_list.split(",")]
    swaps = [float(v) for v in args.swap_at.split(",")]
    seeds = [int(v) for v in args.seeds.split(",")]
    sources = {r["source_id"]: r["prompt"] for r in read_jsonl(args.sources)}
    pairs = read_jsonl(args.pairs)
    src_ids = sorted({p["source_id"] for p in pairs})[args.shard::args.num_shards]   # shard by source
    pairs = [p for p in pairs if p["source_id"] in src_ids]
    assert all(p["c0"] == sources[p["source_id"]] for p in pairs), "c0 must be the source's prompt"
    if args.limit:
        pairs = pairs[:args.limit]
        src_ids = sorted({p["source_id"] for p in pairs})
    for d in ("src", "out", "swap"):
        os.makedirs(os.path.join(args.image_dir, d), exist_ok=True)

    rd = FluxRD(size=args.size, steps=args.steps, guidance=args.guidance)
    rd.encode_prompts(sorted({sources[s] for s in src_ids} | {p["c_new"] for p in pairs}))
    rd.drop_text_encoders()
    print(f"[check] sampler vs FluxPipeline max|diff| = "
          f"{check_equivalence(rd, sources[src_ids[0]], args.source_seed):.3e}", flush=True)
    met = ImageMetrics(rd.device)

    src = {}
    for sid in src_ids:
        x, _, traj = rd.generate(sources[sid], args.source_seed, record=True)
        img = rd.decode(x)
        img.save(os.path.join(args.image_dir, "src", f"{sid}.png"))
        src[sid] = dict(x=x, traj=traj, img=img, f=met.feats(img))

    def save(img, rel):
        img.save(os.path.join(args.image_dir, rel))
        return rel

    for p in pairs:
        S, c0, c1 = src[p["source_id"]], p["c0"], p["c_new"]
        base = dict(experiment="i1_rd", source_id=p["source_id"], pair_id=p["id"], tier=p["tier"],
                    c0=c0, c_new=c1, size=args.size, steps=args.steps, guidance=args.guidance)
        for sw in swaps:
            t1 = time.time()
            out, sg, nfe = rd.swap_edit(S["traj"], c1, sw)
            img = rd.decode(out)
            append_jsonl(args.out, dict(base, arm="swap", seed=None, sigma_swap=sw, sigma_swap_actual=sg,
                                        nfe=nfe, F_actual=sq(out, S["x"]),
                                        out_path=save(img, f"swap/{p['id']}__swap{sw}.png"),
                                        wall_s=time.time() - t1, **met(img, S["f"], c1, c0)))
        for seed in seeds:
            eps = rd.renoise_eps(seed)
            for k, s in enumerate(grid, start=1):
                t1 = time.time()
                out, y, v_new, nfe = rd.rd_edit(S["x"], c1, s, eps)
                v_old = rd.velocity(y, torch.tensor(s, device=rd.device), c0)
                x1_new, x1_old = rd.x1_hat(y, s, v_new), rd.x1_hat(y, s, v_old)
                img = rd.decode(out)
                append_jsonl(args.out, dict(
                    base, arm="rd", seed=seed, s=s, k=k, nfe=nfe,
                    g=(1 - s) / s ** 3 * sq(x1_new, x1_old), F_hat=sq(x1_new, S["x"]),
                    F_actual=sq(out, S["x"]), numel=S["x"].numel(),
                    out_path=save(img, f"out/{p['id']}__s{s}__{seed}.png"),
                    wall_s=time.time() - t1, **met(img, S["f"], c1, c0)))
            t1 = time.time()
            out, _, _, nfe = rd.rd_edit(S["x"], c1, 1.0, eps)
            img = rd.decode(out)
            append_jsonl(args.out, dict(base, arm="regen", seed=seed, s=1.0, k=None, nfe=nfe,
                                        F_actual=sq(out, S["x"]),
                                        out_path=save(img, f"out/{p['id']}__regen__{seed}.png"),
                                        wall_s=time.time() - t1, **met(img, S["f"], c1, c0)))
            append_jsonl(args.out, dict(base, arm="source", seed=seed, s=0.0, k=0, nfe=0, F_actual=0.0,
                                        out_path=f"src/{p['source_id']}.png",
                                        **met(S["img"], S["f"], c1, c0)))
            print(f"  {p['id']} seed {seed} done", flush=True)


if __name__ == "__main__":
    main()
