"""L1: the RD tradeoff curve.

For each (source, condition-pair) whose domain and source_style match, sweep
preservation level s and record outputs. Eval-time metrics (continuity vs
faithfulness) yield the paper's headline language figure.

Example:
    python -m experiments.l1_rd_curve --out results/language/l1.jsonl \
        --s-list 0,0.25,0.5,0.75,1.0 --n-seeds 3
"""

from rdlang.io import read_jsonl, data_path, now
from experiments.common import (base_parser, parse_s_list, init, run_rd,
                                write_row)


def main():
    ap = base_parser("L1 RD curve sweep")
    ap.add_argument("--pairs", default="condition_pairs.jsonl")
    ap.add_argument("--sources", default="seed_sources.jsonl")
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
    print(f"[{now()}] {len(jobs)} (source,pair) jobs x {len(s_list)} s-values "
          f"x {args.n_seeds} seeds")

    for src, pr in jobs:
        for seed in range(args.seed, args.seed + args.n_seeds):
            # fair regen baseline: source visible in the prompt
            row = run_rd(model, tok, mask_id, pr["instruction"],
                         src["text"], 0.0, args, seed, include_source=True)
            row.update(experiment="l1_rd_curve", arm="regen",
                       source_id=src["id"], pair_id=pr["id"], tier=pr["tier"],
                       instruction=pr["instruction"], source_text=src["text"],
                       s=0.0, seed=seed)
            write_row(args.out, row)
            for s in s_list:
                row = run_rd(model, tok, mask_id, pr["instruction"],
                             src["text"], s, args, seed)
                row.update(experiment="l1_rd_curve", arm="rd",
                           source_id=src["id"], pair_id=pr["id"], tier=pr["tier"],
                           instruction=pr["instruction"], source_text=src["text"],
                           s=s, seed=seed)
                write_row(args.out, row)
                print(f"  {src['id']} x {pr['id']} s={s} seed={seed} "
                      f"-> {row['output_text'][:60]!r}")
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
