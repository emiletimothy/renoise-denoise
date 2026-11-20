"""vLLM judge for faithfulness scoring + the AR-rewrite baseline.

Runs offline on the cluster (A100) with Qwen2.5-32B-Instruct. Two jobs:

1. ``--task score``: for each generation row, emit judge scores
   m_judge_faithful (does the output satisfy the instruction?) and
   m_judge_preserve (does it preserve source content?).
2. ``--task rewrite``: produce the AR-instruct rewrite baseline rows
   (same schema as rd rows, arm='ar_rewrite').
"""

import argparse
import json
import re

from .io import read_jsonl, write_jsonl, data_path

JUDGE_MODEL = "Qwen/Qwen2.5-32B-Instruct"

JUDGE_PROMPT_VERSION = "v2-strict"

SCORE_TEMPLATE = """\
You are evaluating a text-editing system.

Instruction given to the editor: {instruction}
Source text: {source}
Edited output: {output}

Rate on a 1-5 scale:
(a) FAITHFUL — does the output satisfy the instruction?
(b) PRESERVE — does the output preserve the source's content/meaning
    (allowing the changes the instruction requires)?

Strict rules:
- If the output is not itself a rewritten version of the source text (e.g.
  it asks for the text, acknowledges the request, refuses, is empty, or is
  about an unrelated subject), give 1 for both FAITHFUL and PRESERVE.
- FAITHFUL 5 only if every part of the instruction is carried out;
  give at most 2 if the output is essentially unchanged from the source
  when the instruction requires a change.
- PRESERVE 5 only if all source content not targeted by the instruction is
  kept; deduct for added or dropped facts.

Reply with exactly two lines:
FAITHFUL: <1-5>
PRESERVE: <1-5>"""

REWRITE_TEMPLATE = """\
{instruction}

Text: {source}

Return only the rewritten text, nothing else."""


def _parse_scores(text):
    f = re.search(r"FAITHFUL:\s*(\d)", text)
    p = re.search(r"PRESERVE:\s*(\d)", text)
    return (int(f.group(1)) if f else None,
            int(p.group(1)) if p else None)


def run(task, rows_path, out_path, model_name=JUDGE_MODEL,
        max_model_len=8192, gpu_mem=0.9, seed_filter=None):
    from vllm import LLM, SamplingParams  # cluster only
    from transformers import AutoTokenizer

    rows = read_jsonl(rows_path)
    if seed_filter is not None:
        rows = [r for r in rows if r.get("seed") == seed_filter]
    llm = LLM(model=model_name, max_model_len=max_model_len,
              gpu_memory_utilization=gpu_mem)
    tok = AutoTokenizer.from_pretrained(model_name)
    sp = SamplingParams(temperature=0.0, max_tokens=64 if task == "score" else 512)

    prompts, metas = [], []
    for r in rows:
        if task == "score" and r.get("output_text"):
            body = SCORE_TEMPLATE.format(
                instruction=r.get("instruction", ""),
                source=r.get("source_text", ""),
                output=r["output_text"])
        elif task == "rewrite":
            body = REWRITE_TEMPLATE.format(
                instruction=r.get("instruction", ""),
                source=r.get("source_text", ""))
        else:
            continue
        prompts.append(tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False, add_generation_prompt=True))
        metas.append(r)

    outs = llm.generate(prompts, sp)
    results = []
    for r, o in zip(metas, outs):
        text = o.outputs[0].text.strip()
        if task == "score":
            r = dict(r)
            r["m_judge_faithful"], r["m_judge_preserve"] = _parse_scores(text)
            r["judge_model"] = model_name
            r["judge_prompt"] = JUDGE_PROMPT_VERSION
            results.append(r)
        else:
            results.append(dict(
                experiment="l2_baselines", arm="ar_rewrite",
                source_id=r.get("source_id"), pair_id=r.get("pair_id"),
                instruction=r.get("instruction", ""),
                source_text=r.get("source_text", ""),
                output_text=text, s=None, seed=r.get("seed", 0), nfe=1,
                judge_model=model_name))
    write_jsonl(out_path, results)
    print(f"wrote {len(results)} rows -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["score", "rewrite"], required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--seed-filter", type=int, default=None)
    args = ap.parse_args()
    run(args.task, args.rows, args.out, args.model,
        seed_filter=args.seed_filter)
