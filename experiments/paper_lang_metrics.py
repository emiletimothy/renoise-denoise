"""Paper metrics for language RD rows -> results/paper/lang_metrics.jsonl.

One output row per input row in results/language/rd_sweep_uniform/l1v_s*.jsonl (canonical set).
f1_src/lev_src use rdlang.metrics; p_target is the SST-2 classifier
probability of the TARGET sentiment (NEGATIVE for pos2neg/pos_soft,
POSITIVE for neg2pos), only for the sentiment pairs.

    python -m experiments.paper_lang_metrics --device cuda
"""

import argparse
import glob
import json
import os

from rdlang.metrics import token_f1, lev_similarity

TARGET = {"t2_sent_pos2neg": "NEGATIVE",
          "t1_sent_pos_soft": "NEGATIVE",
          "t2_sent_neg2pos": "POSITIVE"}
KEEP = ("experiment", "arm", "source_id", "pair_id", "tier", "s", "seed",
        "nfe", "kept_source_tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rows-glob", default="language/rd_sweep_uniform/l1v_s*.jsonl")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from transformers import pipeline
    clf = pipeline(
        "text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=0 if args.device == "cuda" else -1,
        truncation=True, max_length=512, top_k=None)

    out_path = args.out or os.path.join(args.results, "paper",
                                        "lang_metrics.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = 0
    with open(out_path, "w") as fo:
        for fp in sorted(glob.glob(os.path.join(
                args.results, args.rows_glob))):
            for line in open(fp):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                f1 = token_f1(r.get("source_text", ""),
                              r.get("output_text", ""))
                lev = lev_similarity(r.get("source_text", ""),
                                     r.get("output_text", ""))
                row = {k: r.get(k) for k in KEEP}
                row.update(f1_src=f1, lev_src=lev)
                pid = r.get("pair_id")
                if pid in TARGET:
                    scores = {d["label"]: d["score"]
                              for d in clf(r["output_text"])[0]}
                    row["p_target"] = scores.get(TARGET[pid])
                fo.write(json.dumps(row) + "\n")
                n += 1
                if n % 500 == 0:
                    print(f"{n} rows", flush=True)
    print(f"wrote {out_path} ({n} rows)")


if __name__ == "__main__":
    main()
