"""Extended video metrics (paper supplement) -> one row per clip.

Modes:
  edit   rows with video_path + c_new/instruction + c0 (+ source_id):
         CLIP-T to c'/c (mean over 16 frames + worst frame), LPIPS-Alex and
         pixel MSE vs the source clip, DINOv2 CLS 1-cos vs source, temporal
         DINO variation + RAFT warp error (also computed for the source).
  seq    v2-style rows (prompt_used, source_path = previous update's clip):
         CLIP-T to prompt_used, LPIPS/pix_mse/DINO vs the PREVIOUS clip,
         plus the same temporal metrics.
  window v3 vs v4 seed 0: for v3 rows (boundary 48), prefix [0,48) metrics
         vs source; suffix [48,97) vs source + CLIP-T to c'.

Usage:
    python -m experiments.video_metrics2 --mode edit \
        --rows-glob "results/v4_[0-9].jsonl" \
        --out results/v4_metrics2_shard0.jsonl --shard 0 --num-shards 8
"""

import argparse
import glob
import json
import os

import torch
import torch.nn.functional as F

from experiments.paper_video_metrics import load_clip

H, W = 512, 768
KEEP = ("experiment", "arm", "source_id", "pair_id", "tier", "s",
        "sigma_swap", "seed", "c0", "c_new", "instruction", "prompt_used",
        "stream_id", "tau", "video_path", "source_path", "sigma")


@torch.no_grad()
def clip_t_each(clip, proc, frames_u8, prompt, device, n=16):
    """Per-frame CLIP-T cos sim to prompt over n uniform frames."""
    idx = torch.linspace(0, len(frames_u8) - 1, n).round().long()
    imgs = [frames_u8[i] for i in idx]
    ti = proc(text=[prompt], return_tensors="pt", padding=True).to(device)
    ii = proc(images=imgs, return_tensors="pt").to(device)
    t = clip.get_text_features(**ti)
    v = clip.get_image_features(**ii)
    t = t / t.norm(dim=-1, keepdim=True)
    v = v / v.norm(dim=-1, keepdim=True)
    return (v @ t.T).squeeze(-1)


@torch.no_grad()
def dino_cls(dino, frames, device):
    """(f,3,H,W) [0,1] -> (f,D) CLS embeddings (normalized)."""
    x = F.interpolate(frames, size=(224, 224), mode="bilinear",
                      align_corners=False).to(device)
    mean = torch.tensor([0.485, 0.456, 0.406],
                        device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225],
                       device=device).view(1, 3, 1, 1)
    x = (x - mean) / std
    out = []
    for i in range(0, len(x), 16):
        e = dino(x[i:i + 16].to(device)).last_hidden_state[:, 0]
        out.append(F.normalize(e, dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def raft_warp_err(raft, raft_tf, frames_f, device):
    """Forward-backward-consistent RAFT warp error between consecutive
    frames. frames_f: (f,3,H,W) float in [0,1]. Returns
    (mean L1 over unmasked pixels, masked fraction).

    Backward flow f_b maps each cur pixel to its prev position; prev is
    sampled there to reconstruct cur. Forward flow f_f (prev->cur) is
    sampled at x + f_b(x) for the Sundaram et al. FB-consistency mask."""
    tf = raft_tf()
    prev_u8 = (frames_f[:-1] * 255).round().byte()
    cur_u8 = (frames_f[1:] * 255).round().byte()
    errs, occs = [], []
    for i in range(0, len(prev_u8), 8):
        pf, cf = (frames_f[i:i + 8].to(device),
                  frames_f[i + 1:i + 9].to(device))
        pa, ca = tf(prev_u8[i:i + 8], cur_u8[i:i + 8])
        pa, ca = pa.to(device), ca.to(device)
        fb = raft(ca, pa)[-1]   # cur -> prev
        ff = raft(pa, ca)[-1]   # prev -> cur
        n, _, hh, ww = fb.shape
        gy, gx = torch.meshgrid(torch.arange(hh, device=device),
                                torch.arange(ww, device=device),
                                indexing="ij")
        base = torch.stack([gx, gy], -1).float()              # (h,w,2)
        # normalized sampling grid: x + f_b(x) in [-1,1] coords
        tgt = base + fb.permute(0, 2, 3, 1)
        grid = torch.empty_like(tgt)
        grid[..., 0] = tgt[..., 0] / (ww - 1) * 2 - 1
        grid[..., 1] = tgt[..., 1] / (hh - 1) * 2 - 1
        warped = F.grid_sample(pf, grid, mode="bilinear",
                               padding_mode="border",
                               align_corners=True)
        # sample forward flow at y = x + f_b(x) for FB consistency
        ff_at_y = F.grid_sample(ff, grid, mode="bilinear",
                                padding_mode="border",
                                align_corners=True)
        diff2 = ((fb + ff_at_y) ** 2).sum(1)                  # (n,h,w)
        thresh = 0.01 * ((fb ** 2).sum(1) + (ff_at_y ** 2).sum(1)) + 0.5
        inb = ((tgt[..., 0] >= 0) & (tgt[..., 0] < ww) &
               (tgt[..., 1] >= 0) & (tgt[..., 1] < hh))
        occ = (diff2 >= thresh) | ~inb                        # masked out
        l1 = (warped - cf).abs().mean(1)                      # (n,h,w)
        errs.append((l1 * ~occ).sum((1, 2)).cpu() /
                    (~occ).sum((1, 2)).cpu().clamp(min=1))
        occs.append(occ.float().mean(dim=(1, 2)).cpu())
    err = float(torch.cat(errs).mean())
    occ_frac = float(torch.cat(occs).mean())
    return err, occ_frac


def temporal(dino, raft, raft_tf, frames_f, device):
    """frames_f (f,3,H,W)[0,1] -> (dino inter-frame var, raft warp err,
    raft occlusion fraction)."""
    emb = dino_cls(dino, frames_f, device)
    dvar = float((1 - (emb[:-1] * emb[1:]).sum(-1)).mean()) \
        if len(emb) > 1 else 0.0
    werr, occ = raft_warp_err(raft, raft_tf, frames_f, device)
    return dvar, werr, occ


def ref_metrics(lp, dino, out_f, ref_f, device):
    """LPIPS + pix_mse + DINO 1-cos of out_f vs ref_f (both (f,3,H,W))."""
    out_f, ref_f = out_f.to(device), ref_f.to(device)
    lp_vals = []
    for i in range(0, len(out_f), 16):
        lp_vals.append(lp((out_f[i:i + 16] * 2 - 1).to(device),
                          (ref_f[i:i + 16] * 2 - 1).to(device)).view(-1).cpu())
    d_o, d_r = dino_cls(dino, out_f, device), dino_cls(dino, ref_f, device)
    n = min(len(d_o), len(d_r))
    return dict(
        lpips=float(torch.cat(lp_vals).mean()),
        pix_mse=float(((out_f - ref_f) ** 2).mean()),
        dino_dist=float((1 - (d_o[:n] * d_r[:n]).sum(-1)).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["edit", "seq", "window"],
                    default="edit")
    ap.add_argument("--rows-glob", required=True)
    ap.add_argument("--ref-glob", default="",
                    help="window mode: v4 seed0 rows to pair v3 against")
    ap.add_argument("--boundary", type=int, default=48)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    torch.set_num_threads(8)

    from transformers import CLIPModel, CLIPProcessor, AutoModel
    import lpips as lpips_mod
    from torchvision.models.optical_flow import (
        raft_small, Raft_Small_Weights)

    dev = args.device
    clip = CLIPModel.from_pretrained(
        "openai/clip-vit-large-patch14").to(dev)
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    lp = lpips_mod.LPIPS(net="alex").to(dev)
    dino = AutoModel.from_pretrained("facebook/dinov2-base").to(dev)
    dino.eval()
    raft = raft_small(weights=Raft_Small_Weights.DEFAULT).to(dev).eval()
    raft_tf = Raft_Small_Weights.DEFAULT.transforms

    root = os.path.abspath(args.results)
    repo = os.path.dirname(root)

    rows = []
    for fp in sorted(glob.glob(args.rows_glob)):
        for line in open(fp):
            if line.strip():
                rows.append(json.loads(line))
    if args.seed is not None:
        rows = [r for r in rows if r.get("seed") == args.seed]
    rows = rows[args.shard::args.num_shards]
    if args.limit:
        rows = rows[:args.limit]
    print(f"shard {args.shard}/{args.num_shards}: {len(rows)} rows",
          flush=True)

    sources = {r["source_id"]: r for r in
               (json.loads(l) for l in open(
                   os.path.join(root, "video", "sources", "sources.jsonl")))}
    _cache = {}

    def src_clip(sid):
        # stored source mp4 through the same loader as the outputs
        # (load_media_file applies LTX input preprocessing)
        if sid not in _cache:
            _cache[sid] = frames(sources[sid]["path"])
        return _cache[sid]

    def frames(path):
        t = load_clip(os.path.join(repo, path), H, W)
        return t[0].permute(1, 0, 2, 3).float()  # (f,3,H,W)

    def u8(frames_f):
        return (frames_f * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    n = 0
    errors = 0
    with open(args.out, "w") as fo:
        for r in rows:
            vp = r.get("video_path")
            if not vp or not os.path.exists(os.path.join(repo, vp)):
                continue
            try:
                out_f = frames(vp)
                row = {k: r.get(k) for k in KEEP}
                if args.mode == "edit":
                    ref = src_clip(r["source_id"]).to(dev)[:len(out_f)]
                    row.update(ref_metrics(lp, dino, out_f, ref, dev))
                    for tag, prompt in (("new", r.get("c_new") or
                                         r.get("instruction", "")),
                                        ("old", r.get("c0", ""))):
                        if prompt:
                            v = clip_t_each(clip, proc, u8(out_f), prompt,
                                            dev)
                            row[f"clip_t_{tag}"] = float(v.mean())
                            row[f"clip_t_{tag}_min"] = float(v.min())
                    dv, we, oc = temporal(dino, raft, raft_tf, out_f, dev)
                    row["dino_var"], row["raft_warp_err"] = dv, we
                    row["raft_occ_frac"] = oc
                    sdv, swe, soc = temporal(dino, raft, raft_tf,
                                             ref.cpu().float(), dev)
                    row["src_dino_var"], row["src_raft_warp_err"] = sdv, swe
                    row["src_raft_occ_frac"] = soc
                elif args.mode == "seq":
                    prev = r.get("source_path")
                    if prev and os.path.exists(os.path.join(repo, prev)):
                        ref = frames(prev).to(dev)[:len(out_f)]
                        row.update(ref_metrics(lp, dino, out_f, ref, dev))
                    prompt = r.get("prompt_used") or r.get("instruction", "")
                    if prompt:
                        v = clip_t_each(clip, proc, u8(out_f), prompt, dev)
                        row["clip_t_new"] = float(v.mean())
                        row["clip_t_min"] = float(v.min())
                    dv, we, oc = temporal(dino, raft, raft_tf, out_f, dev)
                    row["dino_var"], row["raft_warp_err"] = dv, we
                    row["raft_occ_frac"] = oc
                else:  # window: v3 row vs source, split at boundary
                    b = args.boundary
                    ref = src_clip(r["source_id"])
                    for tag, lo, hi in (("pre", 0, b), ("post", b, len(out_f))):
                        of, rf = out_f[lo:hi], ref[lo:hi].to(dev)
                        for k, v in ref_metrics(lp, dino, of, rf, dev).items():
                            row[f"{tag}_{k}"] = v
                        cnew = r.get("c_new") or r.get("instruction", "")
                        if tag == "post" and cnew:
                            v = clip_t_each(clip, proc, u8(of), cnew, dev)
                            row["post_clip_t_new"] = float(v.mean())
                            row["post_clip_t_min"] = float(v.min())
            except Exception as e:
                print(f"error {vp}: {e!r}", flush=True)
                row = {k: r.get(k) for k in KEEP}
                row["error"] = repr(e)
                errors += 1
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            n += 1
            if n % 10 == 0:
                print(f"{n} clips", flush=True)
    print(f"wrote {args.out} ({n} clips, {errors} errors)")


if __name__ == "__main__":
    main()
