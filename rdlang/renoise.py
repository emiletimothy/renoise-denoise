"""Erasure-channel renoise operators for masked diffusion LMs.

The paper's renoise step x_s = K_s(x) with preservation level s is instantiated
on text as per-token remasking: keep each token w.p. ``s``, replace w.p.
``1 - s`` by [MASK]. ``s = 1`` reveals the source fully (no edit possible);
``s = 0`` masks everything (full regeneration).

Two channel variants are provided:

- ``uniform``: i.i.d. Bernoulli masking — the canonical erasure channel, and
  the version the theory section's DPI argument applies to directly.
- ``confidence``: mask the ``(1-s)`` fraction of tokens on which the model
  places least probability mass — an adaptive channel that tends to preserve
  "easy" content tokens while hiding tokens that carry the old condition.
"""

import torch


def uniform_renoise(source_ids, s, mask_id, generator=None):
    """Mask each source token i.i.d. with probability ``1 - s``.

    source_ids: (B, L) long tensor. Returns (B, L) tensor with masked positions
    replaced by ``mask_id`` and a (B, L) bool tensor of positions that were masked.
    """
    keep = torch.rand(source_ids.shape, generator=generator,
                      device=source_ids.device) < s
    masked = ~keep
    return torch.where(masked, torch.as_tensor(mask_id, device=source_ids.device,
                                               dtype=source_ids.dtype),
                       source_ids), masked


def confidence_renoise(model, prompt_ids, source_ids, s, mask_id,
                       attention_mask=None):
    """Mask the ``(1-s)`` fraction of source tokens with lowest model confidence.

    Confidence at position i is the model's probability on the revealed token
    x_i given the full sequence. Costs one extra forward pass.
    """
    x = torch.cat([prompt_ids, source_ids], dim=1)
    logits = model(x, attention_mask=attention_mask).logits
    p = torch.softmax(logits.float(), dim=-1)
    src = p[:, prompt_ids.shape[1]:, :]
    conf = torch.gather(src, dim=-1, index=source_ids.unsqueeze(-1)).squeeze(-1)

    n_mask = int(round((1.0 - s) * source_ids.shape[1]))
    masked = torch.zeros_like(source_ids, dtype=torch.bool)
    if n_mask > 0:
        idx = torch.topk(-conf, k=n_mask, dim=1).indices
        masked.scatter_(1, idx, True)
    out = torch.where(masked, torch.as_tensor(mask_id, device=source_ids.device,
                                              dtype=source_ids.dtype),
                      source_ids)
    return out, masked
