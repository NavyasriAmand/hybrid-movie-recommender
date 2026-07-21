"""PyTorch matrix factorization trained with BPR (implicit feedback).

User and item embeddings are learned with a pairwise ranking loss:
for each observed (user, item) pair, sampled negatives must score lower.
BPR fits the recommend-top-K objective better than pointwise MSE on
implicit data, where absent interactions are not reliable negatives.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from torch import nn

from recsys.models.base import Recommender

logger = logging.getLogger(__name__)


class _BPRNet(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)
        nn.init.zeros_(self.item_bias.weight)

    def score(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        u = self.user_emb(users)
        i = self.item_emb(items)
        return (u * i).sum(dim=-1) + self.item_bias(items).squeeze(-1)


class MFModel(Recommender):
    name = "mf_bpr"

    def __init__(self, embedding_dim: int = 32, epochs: int = 8, batch_size: int = 4096,
                 learning_rate: float = 0.01, weight_decay: float = 1e-5,
                 negatives_per_positive: int = 4, seed: int = 42) -> None:
        if embedding_dim <= 0 or epochs <= 0 or batch_size <= 0:
            raise ValueError("embedding_dim, epochs, and batch_size must be positive")
        self.embedding_dim = embedding_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.negatives = negatives_per_positive
        self.seed = seed
        self.net_: _BPRNet | None = None
        self.n_items_: int = 0

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> "MFModel":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        users = torch.as_tensor(train["user_id"].to_numpy().copy(), dtype=torch.long)
        items = torch.as_tensor(train["item_id"].to_numpy().copy(), dtype=torch.long)
        n = len(train)
        self.n_items_ = n_items

        net = _BPRNet(n_users, n_items, self.embedding_dim)
        opt = torch.optim.Adam(net.parameters(), lr=self.learning_rate,
                               weight_decay=self.weight_decay)
        for epoch in range(self.epochs):
            perm = torch.as_tensor(rng.permutation(n))
            total = 0.0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                bu, bi = users[idx], items[idx]
                bu_rep = bu.repeat_interleave(self.negatives)
                bi_rep = bi.repeat_interleave(self.negatives)
                neg = torch.as_tensor(
                    rng.integers(0, n_items, size=len(bu_rep)), dtype=torch.long)
                pos_s = net.score(bu_rep, bi_rep)
                neg_s = net.score(bu_rep, neg)
                loss = -nn.functional.logsigmoid(pos_s - neg_s).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            logger.info("epoch %d/%d bpr_loss=%.4f", epoch + 1, self.epochs, total / n)
        net.eval()
        self.net_ = net
        return self

    @torch.no_grad()
    def score_items(self, user_id: int) -> np.ndarray:
        if self.net_ is None:
            raise RuntimeError("model not fitted")
        if not 0 <= user_id < self.net_.user_emb.num_embeddings:
            raise KeyError(f"unknown user_id: {user_id}")
        u = self.net_.user_emb(torch.tensor([user_id]))
        scores = (u @ self.net_.item_emb.weight.T).squeeze(0)
        scores = scores + self.net_.item_bias.weight.squeeze(-1)
        return scores.numpy()
