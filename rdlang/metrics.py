"""Evaluation metrics for the language RD experiments.

Continuity metrics are pure Python (no deps). Faithfulness/fluency metrics are
deferred imports — they run on the cluster, not the laptop.

Row-level metrics are computed by experiments/evaluate.py and written back into
the JSONL rows; aggregation happens in summary().
"""

import difflib
import re
from collections import defaultdict

_WORD = re.compile(r"[a-z0-9']+")


def tokens(text):
    return _WORD.findall(text.lower())


def token_f1(a, b):
    """Bag-of-words token F1 between two texts."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    from collections import Counter
    ca, cb = Counter(ta), Counter(tb)
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(tb), overlap / len(ta)
    return 2 * prec * rec / (prec + rec)


def lev_similarity(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def bleu_simple(ref, hyp):
    """Compact BLEU-4 with add-one smoothing (sacrebleu available on cluster;
    this is a dependency-free stand-in for sanity checks)."""
    rt, ht = tokens(ref), tokens(hyp)
    if not ht:
        return 0.0
    from collections import Counter
    import math
    logp = 0.0
    for n in range(1, 5):
        rn = Counter(tuple(rt[i:i + n]) for i in range(len(rt) - n + 1))
        hn = Counter(tuple(ht[i:i + n]) for i in range(len(ht) - n + 1))
        hit = sum((rn & hn).values())
        tot = max(len(ht) - n + 1, 0)
        logp += math.log((hit + 1) / (tot + 1))
    bp = 1.0 if len(ht) > len(rt) else math.exp(1 - len(rt) / max(len(ht), 1))
    return bp * math.exp(logp / 4)


def bertscore_f1(refs, hyps, lang="en", model_type=None):
    """Requires bert_score (cluster only)."""
    from bert_score import score
    kw = dict(lang=lang, verbose=False)
    if model_type:
        kw["model_type"] = model_type
    _, _, f1 = score(hyps, refs, **kw)
    return [float(v) for v in f1]


def ar_perplexity(texts, model_name="Qwen/Qwen2.5-0.5B", device="cuda"):
    """Fluency: perplexity of each text under an AR LM (cluster only)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16).to(device).eval()
    out = []
    for t in texts:
        ids = tok(t, return_tensors="pt").input_ids.to(device)
        if ids.shape[1] < 2:
            out.append(float("nan"))
            continue
        with torch.no_grad():
            loss = model(ids, labels=ids).loss
        out.append(float(torch.exp(loss)))
    return out


def summarize(rows, keys=("arm", "s")):
    """Group rows by `keys` and average every numeric 'm_*' metric field."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in keys)].append(r)
    summary = []
    for gk, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        row = dict(zip(keys, gk))
        row["n"] = len(rs)
        metric_names = {k for r in rs for k in r if k.startswith("m_")}
        for m in metric_names:
            vals = [r[m] for r in rs if isinstance(r.get(m), (int, float))]
            if vals:
                row[m] = sum(vals) / len(vals)
        summary.append(row)
    return summary
