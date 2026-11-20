"""L3: sequential condition tracking — the online setting.

Each stream: c_0 generates from scratch (all-MASK region), then updates
c_1..c_T arrive. Arms:

  rd_s{100s} -- renoise previous output to preservation s (--rd-s-list),
               denoise under c_{t+1}
  regen     -- from-scratch canvas: previous text appended to the
               instruction (include_source), output fully masked
  (ar arm is produced by experiments/ar_baselines.py --mode seq)

Per-update rows log raw outputs plus token-F1 continuity to the previous
text (m_f1_prev) and to the c_0 output (m_f1_c0).

Example:
    python -m experiments.l3_sequential --out results/language/l3.jsonl \
        --rd-s-list 0.7,0.5,0.3 --arms rd,regen --n-seeds 2
"""

import difflib

import torch

from rdlang.io import read_jsonl, data_path, now
from rdlang.metrics import token_f1
from experiments.common import (base_parser, init, run_rd, write_row,
                                parse_s_list, encode)


def main():
    ap = base_parser("L3 sequential condition tracking")
    ap.add_argument("--streams", default="streams.jsonl")
    ap.add_argument("--rd-s-list", default="0.7,0.5,0.3",
                    help="comma list of preservation levels for rd_s arms")
    ap.add_argument("--arms", default="rd,regen",
                    help="'rd' expands to one rd_s{100s} arm per --rd-s-list")
    ap.add_argument("--gen-length", type=int, default=96,
                    help="mask budget for the c_0 generation")
    args = ap.parse_args()

    model, tok, mask_id = init(args)
    streams = read_jsonl(data_path(args.streams))
    streams = streams[args.shard::args.num_shards]
    if args.limit:
        streams = streams[:args.limit]
    rd_s_list = parse_s_list(args.rd_s_list)
    arms = []  # (arm_name, preservation s)
    for a in args.arms.split(","):
        if a == "rd":
            arms += [(f"rd_s{int(round(100 * s))}", s) for s in rd_s_list]
        else:
            arms.append((a, 0.0))
    print(f"[{now()}] {len(streams)} streams x arms={[a for a, _ in arms]}")

    for st in streams:
        for seed in range(args.seed, args.seed + args.n_seeds):
            for arm, s in arms:
                prev_text, c0_out = None, None
                total_dist, total_nfe = 0.0, 0
                for tau, instr in enumerate([st["c0"]] + list(st["updates"])):
                    if prev_text is None:
                        # c_0: from-scratch generation through the same path
                        src_ids = torch.full((1, args.gen_length), mask_id,
                                             dtype=torch.long,
                                             device=args.device)
                        src_text = ""
                    elif arm == "regen":
                        # fresh canvas >= c_0 budget so outputs cannot
                        # shrink step to step; prev text goes in the prompt
                        src_text = prev_text
                        n = max(encode(tok, prev_text, "cpu").shape[1],
                                args.gen_length)
                        src_ids = torch.full((1, n), mask_id,
                                             dtype=torch.long,
                                             device=args.device)
                    else:
                        src_text = prev_text
                        src_ids = None  # re-encode prev_text inside run_rd
                    if arm == "regen" and prev_text is not None:
                        instr = "Rewrite the following text. " + instr
                    row = run_rd(model, tok, mask_id, instr, src_text, s,
                                 args, seed + tau, source_ids=src_ids,
                                 include_source=(
                                     arm == "regen" and prev_text is not None))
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
                        m_f1_prev=(None if prev_text is None else
                                   round(token_f1(prev_text, output_text), 4)),
                        m_f1_c0=round(token_f1(c0_out or output_text,
                                               output_text), 4),
                        m_cum_dist=round(total_dist, 4), nfe=row["nfe"]))
                    if c0_out is None:
                        c0_out = output_text
                    prev_text = output_text
            print(f"  {st['id']} seed={seed} done")
    print(f"[{now()}] done -> {args.out}")


if __name__ == "__main__":
    main()
