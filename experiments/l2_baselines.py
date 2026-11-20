"""L2: baselines at matched compute.

Arms (all inside the same sampler):
  regen      -- s=0, full regeneration under c_new
  rd         -- partial renoise at fixed s values (--s-list)
  swap       -- naive mid-trajectory condition swap: denoise fully-masked
                output under c_old for k steps, then swap prompt to c_new.
                k swept over fractions of the step budget (--swap-fracs).
  keepall    -- s=1 sanity check (output must equal source)

The AR-rewrite baseline is produced separately by rdlang/judge.py --task rewrite.

Example:
    python -m experiments.l2_baselines --out results/language/l2_baselines/l2.jsonl --n-seeds 3
"""

from rdlang.io import read_jsonl, data_path, now
from experiments.common import (base_parser, parse_s_list, init, run_rd,
                                write_row)


def main():
    ap = base_parser("L2 baselines")
    ap.add_argument("--pairs", default="condition_pairs.jsonl")
    ap.add_argument("--sources", default="seed_sources.jsonl")
    ap.add_argument("--swap-fracs", default="0.25,0.5,0.75")
    ap.add_argument("--s-list", default="0.3,0.5,0.8",
                    help="s values for the rd arm; regen/keepall run once")
    args = ap.parse_args()

    model, tok, mask_id = init(args)
    s_list = parse_s_list(args.s_list)
    swap_fracs = [float(v) for v in args.swap_fracs.split(",")]
    sources = read_jsonl(data_path(args.sources))
    pairs = read_jsonl(data_path(args.pairs))

    jobs = [(src, pr) for src in sources for pr in pairs
            if src["domain"] == pr["domain"] and src["style"] == pr["source_style"]]
    jobs = jobs[args.shard::args.num_shards]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[{now()}] {len(jobs)} jobs")

    for src, pr in jobs:
        for seed in range(args.seed, args.seed + args.n_seeds):
            base = dict(experiment="l2_baselines", source_id=src["id"],
                        pair_id=pr["id"], tier=pr["tier"],
                        instruction=pr["instruction"], source_text=src["text"],
                        seed=seed)

            # regen: s=0 under c_new, source visible in the prompt
            row = run_rd(model, tok, mask_id, pr["instruction"], src["text"],
                         0.0, args, seed, include_source=True)
            write_row(args.out, dict(row, **base, arm="regen", s=0.0))

            # rd at each s
            for s in s_list:
                row = run_rd(model, tok, mask_id, pr["instruction"], src["text"],
                             s, args, seed)
                write_row(args.out, dict(row, **base, arm="rd", s=s))

            # keepall sanity
            row = run_rd(model, tok, mask_id, pr["instruction"], src["text"],
                         1.0, args, seed)
            write_row(args.out, dict(row, **base, arm="keepall", s=1.0))

            # naive condition swap mid-trajectory: fully-masked denoise under
            # c_old, swap prompt to c_new at k = frac * steps.
            c_old_instruction = (f"Rewrite the following {src['domain']} text, "
                                 f"keeping its {src['style']} style and content.")
            from rdlang.models import encode
            n_src_tokens = encode(tok, src["text"], args.device).shape[1]
            n_steps = args.steps or n_src_tokens
            for frac in swap_fracs:
                k = max(1, int(frac * n_steps))
                row = run_rd(model, tok, mask_id, c_old_instruction, src["text"],
                             0.0, args, seed, cond_swap_at=k,
                             instruction_new=pr["instruction"],
                             include_source=True)
                write_row(args.out, dict(row, **base, arm="swap",
                                         s=None, swap_at=k,
                                         swap_frac=frac,
                                         instruction=c_old_instruction,
                                         instruction_new=pr["instruction"]))
        print(f"  {src['id']} x {pr['id']} done")
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
