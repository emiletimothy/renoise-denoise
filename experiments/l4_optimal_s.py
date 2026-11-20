"""L4: optimal stopping / s* characterization vs. update magnitude.

Mechanically identical to L1 (s-sweep over pairs) but grouped by the curated
update-magnitude tiers in condition_pairs.jsonl. More seeds are recommended
since empirical s* is estimated per tier.

Optionally, --likelihood scores each output's conditional log-likelihood under
the *new* instruction via the model's own MC estimator — a cheap proxy for the
'oracle likelihood' in the research questions (how on-manifold is the renoised
state for the target distribution).

Example:
    python -m experiments.l4_optimal_s --out results/language/l4_optimal_s/l4.jsonl \
        --n-seeds 5 --s-list 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0
"""

import argparse

from rdlang.io import read_jsonl, data_path, now
from experiments.common import (base_parser, parse_s_list, init, run_rd,
                                write_row)


def main():
    ap = base_parser("L4 optimal-s vs update magnitude")
    ap.add_argument("--pairs", default="condition_pairs.jsonl")
    ap.add_argument("--sources", default="seed_sources.jsonl")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--likelihood", action="store_true",
                    help="add m_cond_ll via MC likelihood under the new condition")
    ap.add_argument("--ll-mc", type=int, default=32)
    args = ap.parse_args()

    model, tok, mask_id = init(args)
    s_list = parse_s_list(args.s_list)
    sources = read_jsonl(data_path(args.sources))
    pairs = read_jsonl(data_path(args.pairs))

    jobs = [(src, pr) for src in sources for pr in pairs
            if src["domain"] == pr["domain"] and src["style"] == pr["source_style"]]
    jobs = jobs[args.shard::args.num_shards]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[{now()}] {len(jobs)} jobs x {len(s_list)} s x {args.n_seeds} seeds")

    if args.likelihood:
        from rdlang.llada_likelihood import get_log_likelihood
        import torch

    for src, pr in jobs:
        for s in s_list:
            for seed in range(args.seed, args.seed + args.n_seeds):
                row = run_rd(model, tok, mask_id, pr["instruction"],
                             src["text"], s, args, seed)
                if args.likelihood:
                    from rdlang.models import instruction_prompt, encode
                    prm = instruction_prompt(tok, pr["instruction"])[0].to(args.device)
                    ans = encode(tok, row["output_text"], args.device)[0]
                    with torch.no_grad():
                        ll = get_log_likelihood(model, prm, ans,
                                                mc_num=args.ll_mc,
                                                batch_size=min(16, args.ll_mc),
                                                mask_id=mask_id)
                    row["m_cond_ll"] = round(float(ll), 4)
                row.update(experiment="l4_optimal_s", arm="rd",
                           source_id=src["id"], pair_id=pr["id"], tier=pr["tier"],
                           instruction=pr["instruction"], source_text=src["text"],
                           s=s, seed=seed)
                write_row(args.out, row)
        print(f"  {src['id']} x {pr['id']} done")
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
