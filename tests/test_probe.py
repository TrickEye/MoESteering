"""Unit tests for the linear probe (synthetic separable data, no model)."""

import torch

from moe_steering.probe import TrainableProbe


def _make_data(n=400, d=16, seed=0):
    torch.manual_seed(seed)
    X = torch.randn(n, d)
    y = (X[:, 0] + X[:, 1] > 0).long()
    return X, y


def test_probe_separates_linear_data():
    X, y = _make_data()
    probe = TrainableProbe(X.shape[1], seed=0)
    probe.fit(X, y, epochs=300)
    assert probe.accuracy(X, y) >= 0.95


def test_probe_is_deterministic():
    X, y = _make_data()
    p1 = TrainableProbe(X.shape[1], seed=7)
    p2 = TrainableProbe(X.shape[1], seed=7)
    p1.fit(X, y, epochs=50)
    p2.fit(X, y, epochs=50)
    assert torch.allclose(p1.linear.weight, p2.linear.weight)
    assert torch.allclose(p1.linear.bias, p2.linear.bias)
    assert p1.accuracy(X, y) == p2.accuracy(X, y)


def test_probe_proba_positive_class_last_column():
    X, y = _make_data()
    probe = TrainableProbe(X.shape[1], seed=0)
    probe.fit(X, y, epochs=50)
    proba = probe.predict_proba(X)
    assert proba.shape == (X.shape[0], 2)
    assert torch.allclose(proba.sum(dim=1), torch.ones(X.shape[0]), atol=1e-5)
