"""Stage 1 evaluation metrics: language share and gpt2 perplexity."""

from __future__ import annotations

import math

import torch
from tqdm import tqdm


def cjk_fraction(text: str) -> float:
    """Fraction of Han characters among non-space characters (0.0 for empty)."""
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return 0.0
    han = sum(
        1
        for ch in chars
        if (
            "\u3400" <= ch <= "\u4dbf"
            or "\u4e00" <= ch <= "\u9fff"
            or "\uf900" <= ch <= "\ufaff"
        )
    )
    return han / len(chars)


def distinct_bigram_ratio(text: str) -> float:
    """Fraction of distinct adjacent bigrams (0..1); 1 = fully diverse."""
    toks = text.split()
    if len(toks) < 2:
        return 0.0
    bigrams = list(zip(toks, toks[1:]))
    return len(set(bigrams)) / len(bigrams)


def repetition_ratio(text: str) -> float:
    """1 - distinct bigram ratio; high = degenerate repeated text."""
    return 1.0 - distinct_bigram_ratio(text)


def _continuation_nll(
    logits: torch.Tensor, input_ids: torch.Tensor, cont_len: int
) -> float:
    """Mean NLL over the continuation positions of one sequence.

    logits: (T, V) or (1, T, V); input_ids: (T,); cont_len: number of tokens
    that belong to the continuation. Loss uses labels shifted by one inside
    the continuation span only.
    """
    if logits.ndim == 3:
        logits = logits[0]
    if input_ids.ndim == 2:
        input_ids = input_ids[0]
    T = input_ids.shape[0]
    cont_start = T - cont_len
    if cont_len <= 0 or cont_start < 0:
        return 0.0
    log_probs = torch.log_softmax(logits, dim=-1)
    # labels for position t are input_ids[t+1]; token t predicts token t+1.
    chosen = log_probs[cont_start - 1 : T - 1].gather(1, input_ids[cont_start:].unsqueeze(-1))
    return float(-chosen.mean())


def ppl_via_gpt2(
    prompts: list[str],
    continuations: list[str],
    model,
    tokenizer,
    *,
    device: torch.device,
    batch_size: int = 8,
    max_length: int = 256,
) -> dict:
    """Per-continuation NLL/ppl under a reference LM (gpt2).

    Returns {"nll": [...], "ppl": [...], "mean_ppl": float, "mean_nll": float}.
    """
    nlls: list[float] = []
    n_batches = (len(prompts) + batch_size - 1) // batch_size
    for start in tqdm(range(0, len(prompts), batch_size), desc="  ppl (gpt2)", total=n_batches, leave=False):
        batch_p = prompts[start : start + batch_size]
        batch_c = continuations[start : start + batch_size]
        full_ids = tokenizer(
            [p + c for p, c in zip(batch_p, batch_c)],
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        )
        prompt_lens = [
            len(tokenizer(p, add_special_tokens=False).input_ids) for p in batch_p
        ]
        with torch.inference_mode():
            out = model(
                full_ids["input_ids"].to(device),
                attention_mask=full_ids["attention_mask"].to(device),
            )
        logits = out.logits.float()
        for i, plen in enumerate(prompt_lens):
            ids_i = full_ids["input_ids"][i]
            mask_i = full_ids["attention_mask"][i]
            real_len = int(mask_i.sum())
            cont_len = real_len - plen
            nlls.append(_continuation_nll(logits[i, :real_len], ids_i[:real_len], cont_len))
    mean_nll = sum(nlls) / len(nlls) if nlls else float("nan")
    return {
        "nll": nlls,
        "ppl": [math.exp(n) for n in nlls],
        "mean_nll": mean_nll,
        "mean_ppl": math.exp(mean_nll) if nlls else float("nan"),
    }
