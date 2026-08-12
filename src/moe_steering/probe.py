"""Lightweight linear probes (torch logistic regression) on model embeddings.

Used in Stage 1 to measure control strength and attribute drift: a probe is
trained on mean-pooled final-layer hidden states of the model, then applied to
generated text.
"""

from __future__ import annotations

import torch
from tqdm import tqdm


def collect_embeddings(
    model,
    tokenizer,
    texts: list[str],
    *,
    batch_size: int = 16,
    max_length: int = 64,
) -> torch.Tensor:
    """Mean-pooled final-layer hidden states, shape (N, hidden_dim), float32 CPU."""
    embeddings = []
    device = model.device
    n_batches = (len(texts) + batch_size - 1) // batch_size
    print(f"    [probe] collecting embeddings for {len(texts)} texts (batch {batch_size}, {n_batches} fwd)", flush=True)
    with torch.inference_mode():
        for i, start in enumerate(
            tqdm(range(0, len(texts), batch_size), desc="  embeddings", total=n_batches, leave=False)
        ):
            batch = list(texts[start : start + batch_size])
            enc = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True)
            hidden = out.hidden_states[-1].float()  # (B, T, D)
            mask = enc.get("attention_mask")
            if mask is not None:
                counts = mask.sum(dim=1, keepdim=True).clamp_min(1)
                pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / counts
            else:
                pooled = hidden.mean(dim=1)
            embeddings.append(pooled.cpu())
            if device.type == "mps" and (i + 1) % 8 == 0:
                torch.mps.empty_cache()
                try:
                    alloc = torch.mps.current_allocated_memory() / 1e9
                    driver = torch.mps.driver_allocated_memory() / 1e9
                    print(
                        f"      [mem] MPS allocated={alloc:.2f}G driver={driver:.2f}G "
                        f"(batch {i + 1}/{n_batches})",
                        flush=True,
                    )
                except Exception:
                    pass
    return torch.cat(embeddings, dim=0)


class TrainableProbe:
    """Binary logistic regression over embeddings, trained with Adam.

    Features are z-scored with train statistics; the torch RNG seed is fixed in
    fit() so repeated fits on the same data are deterministic.
    """

    def __init__(self, input_dim: int, seed: int = 0):
        self.input_dim = input_dim
        self.seed = seed
        torch.manual_seed(seed)
        self.linear = torch.nn.Linear(input_dim, 2)
        self.mean = torch.zeros(input_dim)
        self.std = torch.ones(input_dim)

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        *,
        epochs: int = 200,
        lr: float = 0.01,
        batch_size: int = 256,
        weight_decay: float = 1e-4,
        verbose: bool = False,
    ) -> list[float]:
        print(f"    [probe] fitting logistic regression on {X.shape[0]}x{X.shape[1]} (epochs={epochs})", flush=True)
        X = X.float()
        y = y.long()
        self.mean = X.mean(dim=0)
        self.std = X.std(dim=0).clamp_min(1e-8)
        Xn = (X - self.mean) / self.std
        opt = torch.optim.Adam(self.linear.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = torch.nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(self.seed)
        n = Xn.shape[0]
        history = []
        for epoch in tqdm(range(epochs), desc="  probe fit", leave=False):
            perm = torch.randperm(n, generator=gen)
            losses = []
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                logits = self.linear(Xn[idx])
                loss = loss_fn(logits, y[idx])
                loss.backward()
                opt.step()
                losses.append(loss.item())
            if verbose and (epoch + 1) % 50 == 0:
                print(f"  probe epoch {epoch + 1}: loss {sum(losses) / len(losses):.4f}")
            history.append(sum(losses) / len(losses))
        return history

    def _standardize(self, X: torch.Tensor) -> torch.Tensor:
        return (X.float() - self.mean) / self.std

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return torch.softmax(self.linear(self._standardize(X)), dim=-1)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        return self.predict_proba(X).argmax(dim=-1)

    def accuracy(self, X: torch.Tensor, y: torch.Tensor) -> float:
        return float((self.predict(X) == y).float().mean())


def train_probe(
    model,
    tokenizer,
    pos_texts: list[str],
    neg_texts: list[str],
    *,
    seed: int = 0,
    epochs: int = 200,
    batch_size: int = 256,
    max_length: int = 64,
    test_pos: list[str] | None = None,
    test_neg: list[str] | None = None,
) -> tuple[TrainableProbe, dict]:
    """Train a probe on pos/neg embeddings; report train + held-out accuracy."""
    print(f"    [probe] train_probe: pos={len(pos_texts)} neg={len(neg_texts)}", flush=True)
    X = collect_embeddings(model, tokenizer, pos_texts + neg_texts, batch_size=batch_size, max_length=max_length)
    y = torch.cat([torch.ones(len(pos_texts)), torch.zeros(len(neg_texts))]).long()
    probe = TrainableProbe(X.shape[1], seed=seed)
    history = probe.fit(X, y, epochs=epochs, batch_size=batch_size)
    metrics = {
        "train_acc": probe.accuracy(X, y),
        "n_train": int(X.shape[0]),
        "final_train_loss": history[-1] if history else None,
    }
    print(f"    [probe] train acc={metrics['train_acc']:.4f}", flush=True)
    if test_pos is not None and test_neg is not None:
        print(f"    [probe] collecting held-out embeddings ({len(test_pos)}+{len(test_neg)}) ...", flush=True)
        Xt = collect_embeddings(
            model, tokenizer, test_pos + test_neg, batch_size=batch_size, max_length=max_length
        )
        yt = torch.cat([torch.ones(len(test_pos)), torch.zeros(len(test_neg))]).long()
        metrics["heldout_acc"] = probe.accuracy(Xt, yt)
        metrics["n_heldout"] = int(Xt.shape[0])
        print(f"    [probe] held-out acc={metrics['heldout_acc']:.4f}", flush=True)
    return probe, metrics


def probe_score(probe: TrainableProbe, embeddings: torch.Tensor) -> torch.Tensor:
    """P(class 1 = target) per example."""
    return probe.predict_proba(embeddings)[:, 1]
