"""Post-hoc metric computation over result JSONL rows.

Adds per-row m_* fields:
  m_token_f1, m_lev, m_bleu        -- continuity vs source_text
  m_bertscore                      -- semantic continuity (bert_score, optional)
  m_ppl                            -- fluency under an AR LM (optional)
  m_dist_to_prev handled inline by l3.

Writes <out>.metrics.jsonl (all rows w/ metrics) and <out>.summary.json
(grouped means by arm/s/tier).

Usage:
    python -m experiments.evaluate --rows results/language/l1.jsonl \
        --bertscore --ppl-model Qwen/Qwen2.5-0.5B
"""

import argparse
import json

from rdlang.io import read_jsonl, write_jsonl
from rdlang.metrics import (token_f1, lev_similarity, bleu_simple, summarize)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--ppl-model", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = read_jsonl(args.rows)
    out_path = args.out or args.rows.replace(".jsonl", ".metrics.jsonl")

    texts_ref = [r.get("source_text", "") for r in rows]
    texts_hyp = [r.get("output_text", "") for r in rows]

    bert = None
    if args.bertscore:
        from rdlang.metrics import bertscore_f1
        bert = bertscore_f1(texts_ref, texts_hyp)
    ppl = None
    if args.ppl_model:
        from rdlang.metrics import ar_perplexity
        ppl = ar_perplexity(texts_hyp, args.ppl_model)

    for i, r in enumerate(rows):
        ref, hyp = texts_ref[i], texts_hyp[i]
        r["m_token_f1"] = round(token_f1(ref, hyp), 4) if ref else None
        r["m_lev"] = round(lev_similarity(ref, hyp), 4) if ref else None
        r["m_bleu"] = round(bleu_simple(ref, hyp), 4) if ref else None
        if bert is not None:
            r["m_bertscore"] = round(bert[i], 4)
        if ppl is not None:
            r["m_ppl"] = round(ppl[i], 2)

    write_jsonl(out_path, rows)
    keys = tuple(k for k in ("experiment", "arm", "s", "tau", "tier")
                 if any(r.get(k) is not None for r in rows))
    summary = summarize(rows, keys=keys)
    summary_path = out_path.replace(".metrics.jsonl", ".summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {len(rows)} rows -> {out_path}\nsummary -> {summary_path}")
    for row in summary:
        print(" ", {k: v for k, v in row.items() if not k.startswith("m_")},
              {k: v for k, v in row.items() if k.startswith("m_")})


if __name__ == "__main__":
    main()
