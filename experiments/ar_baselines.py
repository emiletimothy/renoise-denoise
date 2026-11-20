"""AR-instruct baseline via vLLM (cluster only).

The 'rerun a full editing procedure' baseline from the paper: each condition
update is handled by a fresh AR rewrite that sees the previous text fully.

  --mode single : one rewrite per (source, pair) job row (L2 comparison)
  --mode seq    : chained rewrite over each stream's updates (L3 comparison)

Example:
    python -m experiments.ar_baselines --mode seq --out results/language/streams/ar_rewrite/l3_ar.jsonl
"""

import difflib

from rdlang.io import read_jsonl, write_jsonl, data_path, now

REWRITE_TEMPLATE = """\
{instruction}

Text: {source}

Return only the rewritten text, nothing else."""

GEN_TEMPLATE = "{instruction}\n\nReturn only the text, nothing else."


def chat(llm, tok, sp, bodies):
    prompts = [tok.apply_chat_template([{"role": "user", "content": b}],
                                       tokenize=False, add_generation_prompt=True)
               for b in bodies]
    return [o.outputs[0].text.strip() for o in llm.generate(prompts, sp)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "seq"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--hf", action="store_true",
                    help="use HF transformers instead of vLLM (fallback)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", default="condition_pairs.jsonl")
    ap.add_argument("--sources", default="seed_sources.jsonl")
    ap.add_argument("--streams", default="streams.jsonl")
    args = ap.parse_args()

    if args.hf:
        import torch
        from transformers import (AutoModelForCausalLM, AutoTokenizer)
        tok = AutoTokenizer.from_pretrained(args.model)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _m = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="auto")
        _m.eval()

        def chat_hf(msgs):
            prompts = [tok.apply_chat_template(
                [{"role": "user", "content": b}],
                tokenize=False, add_generation_prompt=True) for b in msgs]
            enc = tok(prompts, return_tensors="pt", padding=True,
                      truncation=True).to(_m.device)
            with torch.no_grad():
                out = _m.generate(**enc, max_new_tokens=512,
                                  do_sample=False,
                                  pad_token_id=tok.pad_token_id)
            return [tok.decode(o[enc["input_ids"].shape[1]:],
                               skip_special_tokens=True).strip()
                    for o in out]

        chat_fn = lambda _llm, _tok, _sp, bodies: chat_hf(bodies)
        llm = sp = None
    else:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        llm = LLM(model=args.model, gpu_memory_utilization=0.9)
        tok = AutoTokenizer.from_pretrained(args.model)
        sp = SamplingParams(temperature=0.0, max_tokens=512, seed=args.seed)
        chat_fn = chat

    rows = []
    if args.mode == "single":
        sources = read_jsonl(data_path(args.sources))
        pairs = read_jsonl(data_path(args.pairs))
        jobs = [(s, p) for s in sources for p in pairs
                if s["domain"] == p["domain"] and s["style"] == p["source_style"]]
        if args.limit:
            jobs = jobs[:args.limit]
        bodies = [REWRITE_TEMPLATE.format(instruction=p["instruction"],
                                          source=s["text"]) for s, p in jobs]
        outs = chat_fn(llm, tok, sp, bodies)
        for (s, p), o in zip(jobs, outs):
            rows.append(dict(experiment="l2_baselines", arm="ar_rewrite",
                             source_id=s["id"], pair_id=p["id"], tier=p["tier"],
                             instruction=p["instruction"], source_text=s["text"],
                             output_text=o, s=None, seed=args.seed, nfe=1))
    else:
        streams = read_jsonl(data_path(args.streams))
        if args.limit:
            streams = streams[:args.limit]
        for st in streams:
            prev = None
            total_dist = 0.0
            for tau, instr in enumerate([st["c0"]] + list(st["updates"])):
                body = (GEN_TEMPLATE.format(instruction=instr) if prev is None
                        else REWRITE_TEMPLATE.format(instruction=instr,
                                                     source=prev))
                out = chat_fn(llm, tok, sp, [body])[0]
                dist = 0.0 if prev is None else 1.0 - difflib.SequenceMatcher(
                    None, prev, out).ratio()
                total_dist += dist
                rows.append(dict(
                    experiment="l3_sequential", arm="ar", stream_id=st["id"],
                    tau=tau, s=None, seed=args.seed, instruction=instr,
                    source_text=prev or "", output_text=out,
                    m_dist_to_prev=round(dist, 4),
                    m_cum_dist=round(total_dist, 4), nfe=1))
                prev = out
            print(f"  {st['id']} done")

    write_jsonl(args.out, rows)
    print(f"[{now()}] wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
