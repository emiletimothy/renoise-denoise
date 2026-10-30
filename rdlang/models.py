"""Model/tokenizer loading and prompt construction."""

MASK_ID_BY_NAME = {"illada": 5}
DEFAULT_MASK_ID = 126336
DEFAULT_MODEL = "GSAI-ML/LLaDA-8B-Instruct"


def mask_id_for(model_path):
    for key, mid in MASK_ID_BY_NAME.items():
        if key in model_path.lower():
            return mid
    return DEFAULT_MASK_ID


def load_model(model_path=DEFAULT_MODEL, device="cuda", dtype="bfloat16"):
    """Loads LLaDA-family mask predictor. transformers is imported lazily so the
    package is importable without it."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(
        model_path, trust_remote_code=True,
        torch_dtype=getattr(torch, dtype)).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path,
                                              trust_remote_code=True)
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    assert tokenizer.pad_token_id != mask_id_for(model_path), \
        "pad_token_id collides with mask_id; handle explicitly"
    return model, tokenizer


def instruction_prompt(tokenizer, instruction):
    """Chat-templated instruction -> (1, P) token ids, matching LLaDA's
    chat.py convention (prompt ends at the assistant-generation boundary)."""
    messages = [{"role": "user", "content": instruction}]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                         tokenize=False)
    return tokenizer(text, add_special_tokens=False,
                     return_tensors="pt")["input_ids"]


def encode(tokenizer, text, device):
    return tokenizer(text, add_special_tokens=False,
                     return_tensors="pt")["input_ids"].to(device)


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=True)
