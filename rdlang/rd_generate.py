"""Renoise-denoise (RD) updates on top of the LLaDA sampler.

Sequence layout: ``[ prompt tokens | editable region ]``. The prompt is fixed
context (never masked); the editable region starts as a renoised copy of the
source text and is iteratively denoised under the prompt condition.

This is the discrete analogue of the paper's x_s -> denoise-under-c_new step:
uniform remasking plays the role of the renoise channel K_s and the LLaDA
denoiser plays the role of the conditional velocity field integrated from
s -> 1.

Baselines the paper needs are expressible in the same loop:

- ``s = 0``                       -> full regeneration under c_new
- ``cond_swap_at = k``            -> naive mid-trajectory condition swap
- ``renoise = 'confidence'``      -> adaptive channel (extra forward pass)
"""

import torch
import torch.nn.functional as F
import numpy as np

from .llada_generate import add_gumbel_noise, get_num_transfer_tokens
from .renoise import uniform_renoise, confidence_renoise


def _confidence_from_logits(logits, remasking):
    if remasking == 'low_confidence':
        return F.softmax(logits, dim=-1)
    return None


@torch.no_grad()
def rd_update(model, prompt_ids, source_ids, s,
              prompt_attention_mask=None,
              steps=None, temperature=0., cfg_scale=0.,
              remasking='low_confidence', renoise='uniform',
              mask_id=126336, generator=None,
              cond_swap_at=None, prompt_ids_new=None,
              prompt_attention_mask_new=None,
              return_trace=False):
    """Partially renoise ``source_ids`` at level ``s`` and denoise under the
    condition carried by ``prompt_ids``.

    Args:
        model: LLaDA mask predictor (HF AutoModel, trust_remote_code).
        prompt_ids: (B, P) long tensor — fixed context, typically the
            chat-templated instruction.
        source_ids: (B, L) long tensor — text to edit.
        s: preservation level in [0, 1]. Fraction of source tokens revealed.
        steps: denoising steps. Default = number of masked tokens (one commit
            per step on average). Fewer steps = coarser/cheaper denoise.
        renoise: 'uniform' or 'confidence'.
        cond_swap_at: if set, overwrite the (padded) prompt with
            ``prompt_ids_new`` after this many denoise steps — the naive
            mid-trajectory condition-swap baseline.
        prompt_ids_new / prompt_attention_mask_new: padded to the same width P
            as ``prompt_ids``.
        return_trace: also return per-step snapshots of x.

    Returns dict with keys: x (final (B, P+L) ids), masked (bool), nfe,
    kept_source_tokens, trace (optional).
    """
    device = model.device
    B, L = source_ids.shape
    P = prompt_ids.shape[1]
    editable = torch.zeros(B, P + L, dtype=torch.bool, device=device)
    editable[:, P:] = True

    # --- renoise: K_s on the source region ---
    if s >= 1.0:
        renoised = source_ids.clone()
        masked = torch.zeros_like(source_ids, dtype=torch.bool)
        extra_nfe = 0
    elif s <= 0.0:
        renoised = torch.full_like(source_ids, mask_id)
        masked = torch.ones_like(source_ids, dtype=torch.bool)
        extra_nfe = 0
    elif renoise == 'uniform':
        renoised, masked = uniform_renoise(source_ids, s, mask_id, generator)
        extra_nfe = 0
    elif renoise == 'confidence':
        renoised, masked = confidence_renoise(
            model, prompt_ids, source_ids, s, mask_id,
            attention_mask=torch.cat(
                [prompt_attention_mask, torch.ones_like(source_ids)], dim=1)
            if prompt_attention_mask is not None else None)
        extra_nfe = 1
    else:
        raise ValueError(f"unknown renoise mode {renoise!r}")

    x = torch.cat([prompt_ids.to(device), renoised], dim=1)
    attention_mask = None
    if prompt_attention_mask is not None:
        attention_mask = torch.cat(
            [prompt_attention_mask.to(device),
             torch.ones(B, L, dtype=prompt_attention_mask.dtype, device=device)],
            dim=1)

    prompt_index = ~editable  # fixed prompt context
    mask_index = (x == mask_id) & editable
    n_masked = int(mask_index.sum().item())
    kept_source_tokens = L - int(masked[0].sum().item()) if B == 1 else None

    if n_masked == 0:
        return dict(x=x, masked=masked, nfe=extra_nfe,
                    kept_source_tokens=kept_source_tokens, trace=[x.clone()])

    if steps is None:
        steps = n_masked  # ~1 token committed per step
    num_transfer_tokens = get_num_transfer_tokens(mask_index, steps)

    trace = [x.clone()] if return_trace else None
    nfe = extra_nfe
    for i in range(steps):
        mask_index = (x == mask_id) & editable
        if cfg_scale > 0.:
            un_x = x.clone()
            un_x[prompt_index] = mask_id
            x_ = torch.cat([x, un_x], dim=0)
            attn_ = (torch.cat([attention_mask, attention_mask], dim=0)
                     if attention_mask is not None else None)
            logits = model(x_, attention_mask=attn_).logits
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
        else:
            logits = model(x, attention_mask=attention_mask).logits
        nfe += 1

        logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
        x0 = torch.argmax(logits_with_noise, dim=-1)

        if remasking == 'low_confidence':
            p = F.softmax(logits, dim=-1)
            x0_p = torch.squeeze(
                torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
        elif remasking == 'random':
            x0_p = torch.rand(x0.shape, device=device)
        else:
            raise NotImplementedError(remasking)

        x0_p[:, :P] = -np.inf
        x0 = torch.where(mask_index, x0, x)
        confidence = torch.where(mask_index, x0_p, -np.inf)

        transfer_index = torch.zeros_like(x0, dtype=torch.bool)
        for j in range(confidence.shape[0]):
            k = int(num_transfer_tokens[j, i].item())
            if k > 0:
                _, sel = torch.topk(confidence[j], k=k)
                transfer_index[j, sel] = True
        x[transfer_index] = x0[transfer_index]

        if cond_swap_at is not None and i + 1 == cond_swap_at:
            if prompt_ids_new is None:
                raise ValueError("cond_swap_at set but prompt_ids_new is None")
            x[:, :P] = prompt_ids_new.to(device)
            if attention_mask is not None and prompt_attention_mask_new is not None:
                attention_mask = torch.cat(
                    [prompt_attention_mask_new.to(device), attention_mask[:, P:]],
                    dim=1)

        if return_trace:
            trace.append(x.clone())

    return dict(x=x, masked=masked, nfe=nfe,
                kept_source_tokens=kept_source_tokens, trace=trace)


def pad_prompt_pair(ids_a, ids_b, pad_id):
    """Left-pad two (1, P) prompt tensors to equal width; returns padded ids and
    attention masks. LLaDA convention is left-padding."""
    la, lb = ids_a.shape[1], ids_b.shape[1]
    width = max(la, lb)

    def pad(ids):
        n = width - ids.shape[1]
        out = torch.cat([torch.full((1, n), pad_id, dtype=ids.dtype), ids], dim=1)
        attn = torch.cat([torch.zeros(1, n, dtype=torch.long),
                          torch.ones(1, ids.shape[1], dtype=torch.long)], dim=1)
        return out, attn

    pa, aa = pad(ids_a)
    pb, ab = pad(ids_b)
    return pa, aa, pb, ab
