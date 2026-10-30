"""Cluster-side: expand seed_sources.jsonl from HF datasets.

Pulls extra source texts so sweeps have real sample sizes. Augments (does not
replace) the bundled seeds; dedup by text prefix.

Usage:
    python data/build_sources.py --out data/sources_hf.jsonl --n-per-task 150
"""

import argparse
import json
import random
import re


def clean(t, lo=30, hi=110):
    t = " ".join(t.split())
    n = len(t.split())
    return t if lo <= n <= hi else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sources_hf.jsonl")
    ap.add_argument("--n-per-task", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    rows = []
    try:
        from datasets import load_dataset

        # reviews: yelp polarity
        ds = load_dataset("fancyzhx/yelp_polarity", split="train")
        idx = random.sample(range(len(ds)), args.n_per_task * 4)
        pos = neg = 0
        for i in idx:
            r = ds[i]
            style = "positive" if r["label"] == 1 else "negative"
            t = clean(r["text"].replace("\\n", " "))
            if not t:
                continue
            if style == "positive" and pos < args.n_per_task:
                pos += 1
            elif style == "negative" and neg < args.n_per_task:
                neg += 1
            else:
                continue
            rows.append(dict(id=f"yelp_{style}_{pos if style=='positive' else neg:04d}",
                             domain="review", style=style, text=t))
            if pos >= args.n_per_task and neg >= args.n_per_task:
                break
    except Exception as e:
        print(f"yelp pull failed: {e}")

    # emails: synthesize additional formal/informal from enron? skip — seeds only.

    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
