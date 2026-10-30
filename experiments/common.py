"""Shared CLI + run helpers for the language RD experiments.

Every entry point writes JSONL rows to results/<name>.jsonl with the schema:
    experiment, arm, source_id, pair_id/stream_id, s, seed,
    instruction, source_text, output_text,
    n_masked, kept_source_tokens, steps, nfe, wall_s, gen config fields...

Metrics are computed afterwards by experiments/evaluate.py.
"""

import argparse
import time

import torch

from rdlang.io import set_seed, append_jsonl
from rdlang.models import load_model, mask_id_for, instruction_prompt, encode, decode


def base_parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16",
                    help="model dtype; use float16 on pre-Ampere GPUs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="cap items (smoke runs)")
    ap.add_argument("--s-list", type=str, default="")
    ap.add_argument("--steps", type=int, default=0, help="0 = num masked tokens")
    ap.add_argument("--temperature", type=float, default=0.)
    ap.add_argument("--cfg-scale", type=float, default=0.)
    ap.add_argument("--remasking", default="low_confidence",
                    choices=["low_confidence", "random"])
    ap.add_argument("--renoise", default="uniform",
                    choices=["uniform", "confidence"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    return ap


def parse_s_list(s):
    if not s:
        return [round(0.1 * i, 1) for i in range(11)]
    return [float(v) for v in s.split(",")]


def init(args):
    set_seed(args.seed)
    model, tok = load_model(args.model, args.device, args.dtype)
    return model, tok, mask_id_for(args.model)


def run_rd(model, tok, mask_id, instruction, source_text, s, args, seed,
           cond_swap_at=None, instruction_new=None, source_ids=None,
           include_source=False):
    """Tokenize, renoise at level s, denoise under `instruction`. Returns a
    results dict (minus provenance fields the caller adds).

    Pass ``source_ids`` (a (1, L) tensor, e.g. all-MASK for from-scratch
    generation) to bypass text encoding of ``source_text``.

    ``include_source`` appends the source text to the instruction — needed
    for the regen/swap baselines, where the fully-masked output gives the
    model no other way to see the content."""
    device = args.device
    if include_source:
        instruction = instruction + "\n\n" + source_text
    if instruction_new is not None and include_source:
        instruction_new = instruction_new + "\n\n" + source_text
    prompt_ids = instruction_prompt(tok, instruction).to(device)
    if source_ids is None:
        source_ids = encode(tok, source_text, device)
    else:
        source_ids = source_ids.to(device)
    attn = torch.ones_like(prompt_ids)

    prompt_new, attn_new = None, None
    if cond_swap_at is not None:
        from rdlang.rd_generate import pad_prompt_pair
        pn = instruction_prompt(tok, instruction_new).to(device)
        prompt_ids, attn, prompt_new, attn_new = pad_prompt_pair(
            prompt_ids.cpu(), pn.cpu(),
            pad_id=tok.pad_token_id or 0)
        prompt_ids, attn = prompt_ids.to(device), attn.to(device)
        prompt_new, attn_new = prompt_new.to(device), attn_new.to(device)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    steps = args.steps or None
    t0 = time.time()
    out = rd_update(model, prompt_ids, source_ids, s,
                    prompt_attention_mask=attn,
                    steps=steps, temperature=args.temperature,
                    cfg_scale=args.cfg_scale, remasking=args.remasking,
                    renoise=args.renoise, mask_id=mask_id, generator=gen,
                    cond_swap_at=cond_swap_at,
                    prompt_ids_new=prompt_new,
                    prompt_attention_mask_new=attn_new)
    wall = time.time() - t0
    output_ids = out["x"][0, prompt_ids.shape[1]:]
    return dict(
        output_text=decode(tok, output_ids.tolist()),
        n_masked=int(out["masked"].sum().item()),
        kept_source_tokens=out["kept_source_tokens"],
        steps=steps or out["nfe"],
        nfe=out["nfe"], wall_s=round(wall, 3),
        temperature=args.temperature, cfg_scale=args.cfg_scale,
        remasking=args.remasking, renoise=args.renoise,
    )


def write_row(path, row):
    append_jsonl(path, row)


# late import so argparse --help works without torch-heavy paths
from rdlang.rd_generate import rd_update  # noqa: E402
