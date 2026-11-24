"""One renoise-denoise edit on FLUX.1-dev: generate X under c, renoise it to s, denoise under c'.

    python -m experiments.i1_edit --s 0.8 0.85 0.94
"""

import argparse
import os

from rdimage.flux_rd import FluxRD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="a photograph of a house cat sitting in a flower garden")
    ap.add_argument("--new-prompt", default="a photograph of a tiger sitting in a flower garden")
    ap.add_argument("--s", type=float, nargs="+", default=[0.85], help="noise levels, 1 = regenerate")
    ap.add_argument("--seed", type=int, default=8, help="source seed")
    ap.add_argument("--renoise-seed", type=int, default=8)
    ap.add_argument("--out-dir", default="results/image/i1_edit")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=3.5)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rd = FluxRD(size=args.size, steps=args.steps, guidance=args.guidance)
    rd.encode_prompts([args.prompt, args.new_prompt])
    rd.drop_text_encoders()
    x, _, _ = rd.generate(args.prompt, args.seed)
    rd.decode(x).save(os.path.join(args.out_dir, "source.png"))
    eps = rd.renoise_eps(args.renoise_seed)
    for s in args.s:
        out, _, _, nfe = rd.rd_edit(x, args.new_prompt, s, eps)
        path = os.path.join(args.out_dir, f"edit_s{s:g}.png")
        rd.decode(out).save(path)
        print(f"s = {s:g}: {nfe} of {args.steps} NFEs -> {path}")


if __name__ == "__main__":
    main()
