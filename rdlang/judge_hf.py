"""HF-transformers judge/rewrite — fallback for rdlang/judge.py (vLLM).

Same prompts and row schema; batched greedy generation. Every emitted row
carries ``judge_model`` so the judge path is recorded.

  python -m rdlang.judge_hf --task score --rows results/language/rd_sweep_uniform/l1v_s0.jsonl \
      --out results/language/judge_dropped/l1v_judge_s0.jsonl --model Qwen/Qwen2.5-7B-Instruct
"""

import argparse

import torch

from .io import read_jsonl, write_jsonl
from .judge import (SCORE_TEMPLATE, REWRITE_TEMPLATE, _parse_scores,
                    JUDGE_MODEL, JUDGE_PROMPT_VERSION)

DEFAULT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def run(task, rows_path, out_path, model_name=DEFAULT_HF_MODEL,
        batch_size=32, max_tokens=None, seed_filter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(rows_path)
    if seed_filter is not None:
        rows = [r for r in rows if r.get("seed") == seed_filter]
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    mt = max_tokens or (64 if task == "score" else 512)

    bodies, metas = [], []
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
        bodies.append(body)
        metas.append(r)

    results = []
    for i in range(0, len(bodies), batch_size):
        chunk = bodies[i:i + batch_size]
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": b}],
            tokenize=False, add_generation_prompt=True) for b in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=mt,
                                 do_sample=False, temperature=None,
                                 top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
        for j, r in enumerate(chunk and metas[i:i + batch_size]):
            text = tok.decode(out[j, enc["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip()
            if task == "score":
                r = dict(r)
                r["m_judge_faithful"], r["m_judge_preserve"] = \
                    _parse_scores(text)
                r["judge_model"] = model_name
                r["judge_prompt"] = JUDGE_PROMPT_VERSION
                results.append(r)
            else:
                results.append(dict(
                    experiment="l2_baselines", arm="ar_rewrite",
                    source_id=r.get("source_id"), pair_id=r.get("pair_id"),
                    instruction=r.get("instruction", ""),
                    source_text=r.get("source_text", ""),
                    output_text=text, s=None, seed=r.get("seed", 0),
                    nfe=1, judge_model=model_name))
        print(f"  {min(i + batch_size, len(bodies))}/{len(bodies)}")
    write_jsonl(out_path, results)
    print(f"wrote {len(results)} rows -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["score", "rewrite"], required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_HF_MODEL)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed-filter", type=int, default=None)
    args = ap.parse_args()
    run(args.task, args.rows, args.out, args.model,
        batch_size=args.batch_size, seed_filter=args.seed_filter)
