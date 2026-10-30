"""L3: sequential condition tracking — the online setting.

Each stream: c_0 generates from scratch (all-MASK region), then updates
c_1..c_T arrive. Arms:

  rd        -- renoise previous output to s (--rd-s), denoise under c_{t+1}
  regen     -- discard continuity: denoise an all-MASK region under c_{t+1}
  (ar arm is produced by experiments/ar_baselines.py --mode seq)

Per-update rows log raw outputs; eval computes faithfulness, per-update and
cumulative continuity, and drift.

Example:
    python -m experiments.l3_sequential --out results/l3.jsonl \
        --rd-s 0.5 --arms rd,regen --n-seeds 2
"""

import difflib

import torch

from rdlang.io import read_jsonl, data_path, now
from experiments.common import (base_parser, init, run_rd, write_row)


def main():
    ap = base_parser("L3 sequential condition tracking")
    ap.add_argument("--streams", default="streams.jsonl")
    ap.add_argument("--rd-s", type=float, default=0.5,
                    help="preservation level for the rd arm")
    ap.add_argument("--arms", default="rd,regen")
    ap.add_argument("--gen-length", type=int, default=96,
                    help="mask budget for the c_0 generation")
    args = ap.parse_args()

    model, tok, mask_id = init(args)
    streams = read_jsonl(data_path(args.streams))
    streams = streams[args.shard::args.num_shards]
    if args.limit:
        streams = streams[:args.limit]
    arms = args.arms.split(",")
    print(f"[{now()}] {len(streams)} streams x arms={arms}")

    for st in streams:
        for seed in range(args.seed, args.seed + args.n_seeds):
            for arm in arms:
                s = args.rd_s if arm == "rd" else 0.0
                prev_text = None
                total_dist, total_nfe = 0.0, 0
                for tau, instr in enumerate([st["c0"]] + list(st["updates"])):
                    if prev_text is None:
                        # c_0: from-scratch generation through the same path
                        src_ids = torch.full((1, args.gen_length), mask_id,
                                             dtype=torch.long,
                                             device=args.device)
                        src_text = ""
                    else:
                        src_text = prev_text
                        src_ids = None  # re-encode prev_text inside run_rd
                    row = run_rd(model, tok, mask_id, instr, src_text, s,
                                 args, seed + tau, source_ids=src_ids)
                    output_text = row["output_text"]
                    dist = 0.0 if prev_text is None else 1.0 - difflib.SequenceMatcher(
                        None, prev_text, output_text).ratio()
                    total_dist += dist
                    total_nfe += row["nfe"]
                    write_row(args.out, dict(
                        experiment="l3_sequential", arm=arm,
                        stream_id=st["id"], tau=tau, s=s, seed=seed,
                        instruction=instr, source_text=src_text,
                        output_text=output_text, m_dist_to_prev=round(dist, 4),
                        m_cum_dist=round(total_dist, 4), nfe=row["nfe"]))
                    prev_text = output_text
            print(f"  {st['id']} seed={seed} done")
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
