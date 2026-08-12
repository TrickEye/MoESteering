"""Unit tests for contrastive direction extraction (no real model loaded)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from moe_steering.decompose import decompose_router
from moe_steering.steering import (
    build_steering_interventions,
    extract_contrastive_directions,
)


class FakeMoEBlock(torch.nn.Module):
    def __init__(self, d: int, e: int, rank: int):
        super().__init__()
        gate = torch.nn.Linear(d, e, bias=False)
        a = torch.randn(e, rank)
        b = torch.randn(rank, d)
        gate.weight.data = a @ b  # low-rank router
        self.gate = gate
        self.experts = torch.nn.ModuleList([torch.nn.Linear(d, d) for _ in range(e)])

    def forward(self, x):
        return x  # hook path only; no-op expert computation


class FakeLayer(torch.nn.Module):
    def __init__(self, d: int, e: int, rank: int):
        super().__init__()
        self.mlp = FakeMoEBlock(d, e, rank)

    def forward(self, x):
        return self.mlp(x)


class FakeMoEModel(torch.nn.Module):
    def __init__(self, num_layers=4, d=32, e=8, rank=4, vocab=64):
        super().__init__()
        self.model = SimpleNamespace(
            layers=torch.nn.ModuleList([FakeLayer(d, e, rank) for _ in range(num_layers)])
        )
        self.embed = torch.nn.Embedding(vocab, d)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        x = self.embed(input_ids)
        hidden = []
        for layer in self.model.layers:
            x = layer(x)
            hidden.append(x)
        if output_hidden_states:
            return SimpleNamespace(hidden_states=hidden)
        return SimpleNamespace(logits=x)


class StubTokenizer:
    def __init__(self, vocab=64, max_length=16):
        self.vocab = vocab
        self.max_length = max_length

    def __call__(self, texts, return_tensors=None, truncation=None, max_length=None, padding=None):
        limit = max_length or self.max_length
        ids = [[hash(ch) % self.vocab for ch in t[:limit]] or [0] for t in texts]
        lengths = [len(row) for row in ids]
        width = max(lengths)
        padded = [row + [0] * (width - len(row)) for row in ids]
        mask = [[1] * l + [0] * (width - l) for l in lengths]
        return {
            "input_ids": torch.tensor(padded),
            "attention_mask": torch.tensor(mask),
        }


def _make_env(num_layers=4, d=32, e=8, rank=4):
    model = FakeMoEModel(num_layers=num_layers, d=d, e=e, rank=rank)
    model.eval()
    decomps = [
        decompose_router(blk.mlp.gate.weight, layer=i) for i, blk in enumerate(model.model.layers)
    ]
    tok = StubTokenizer()
    return model, tok, decomps


def test_extract_directions_are_unit_and_orthogonal():
    model, tok, decomps = _make_env()
    pos = ["sports headline %d" % i for i in range(20)]
    neg = ["technology story %d" % i for i in range(20)]
    dirs = extract_contrastive_directions(
        model, tok, pos, neg, decomps, batch_size=8, attribute="topic"
    )
    assert dirs.attribute == "topic"
    assert dirs.layers == list(range(len(decomps)))
    for channel in ("h_vis", "full", "h_blind"):
        for vec in dirs.vectors[channel]:
            assert torch.allclose(vec.norm(), torch.tensor(1.0), atol=1e-5)
    for check in dirs.ortho_checks["h_vis"]:
        assert check["proj_residual_ratio"] < 1e-3
    for check in dirs.ortho_checks["h_blind"]:
        assert check["router_residual_ratio"] < 1e-3


def test_build_steering_interventions():
    model, tok, decomps = _make_env()
    pos = ["sports %d" % i for i in range(12)]
    neg = ["tech %d" % i for i in range(12)]
    dirs = extract_contrastive_directions(model, tok, pos, neg, decomps, batch_size=6)
    ivs = build_steering_interventions(dirs, channel="h_vis", scale=2.0, layers=[0, 2])
    assert [iv.layer for iv in ivs] == [0, 2]
    for iv in ivs:
        assert iv.channel == "h_vis"
        assert iv.op == "add"
        assert iv.scale == 2.0
        assert iv.vector is dirs.vectors["h_vis"][iv.layer]


def test_extract_with_assertion_enabled_passes():
    model, tok, decomps = _make_env()
    dirs = extract_contrastive_directions(
        model, tok, ["a" * 8] * 6, ["b" * 8] * 6, decomps, assert_orthogonality=True
    )
    assert len(dirs.vectors["full"]) == len(decomps)
