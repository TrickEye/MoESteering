"""Unit tests for Stage 1 evaluation metrics."""

import torch

from moe_steering.eval_metrics import _continuation_nll, cjk_fraction


def test_cjk_fraction():
    assert cjk_fraction("他说，妈妈，我回来了。") > 0.7
    assert cjk_fraction("hello world") == 0.0
    assert cjk_fraction("") == 0.0
    assert cjk_fraction("mixed 中文 text") < 1.0
    assert cjk_fraction("中文") == 1.0


def test_continuation_nll_perfect_predictor_is_zero():
    input_ids = torch.tensor([1, 2, 3, 4, 5])
    cont_len = 2  # continuation tokens are [4, 5]
    logits = torch.zeros(5, 8)
    # token 3 at position 2 predicts 4; token 4 at position 3 predicts 5
    logits[2, 4] = 10.0
    logits[3, 5] = 10.0
    nll = _continuation_nll(logits.unsqueeze(0), input_ids, cont_len)
    assert abs(nll) < 5e-3  # float32 logsumexp rounding for near-certain tokens


def test_continuation_nll_ignores_prompt_positions():
    input_ids = torch.tensor([9, 9, 1, 2])
    cont_len = 1  # only token [2] matters
    logits = torch.zeros(4, 8)
    logits[2, 2] = 10.0
    nll = _continuation_nll(logits.unsqueeze(0), input_ids, cont_len)
    assert abs(nll) < 5e-3


def test_continuation_nll_empty_cont():
    input_ids = torch.tensor([1, 2, 3])
    assert _continuation_nll(torch.zeros(3, 8).unsqueeze(0), input_ids, 0) == 0.0
