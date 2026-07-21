"""Item-based collaborative filtering with cosine similarity.

Chosen as the memory-based half of the hybrid: it needs no training loop,
adapts instantly when a user gains history, and is strong for warm users,
but it produces nothing useful for users with almost no interactions.
That gap is exactly what the confidence-weighted hybrid papers over.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from recsys.models.base import Recommender


class ItemKNNModel(Recommender):
    name = "item_knn"

    def __init__(self, n_neighbors: int = 50) -> None:
        if n_neighbors <= 0:
            raise ValueError("n_neighbors must be positive")
        self.n_neighbors = n_neighbors
        self.sim_: sparse.csr_matrix | None = None
        self.user_items_: sparse.csr_matrix | None = None

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> "ItemKNNModel":
        rows = train["user_id"].to_numpy()
        cols = train["item_id"].to_numpy()
        data = np.ones(len(train), dtype=np.float32)
        ui = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
        ui.data = np.minimum(ui.data, 1.0)  # binarize duplicate interactions

        norms = np.sqrt(ui.multiply(ui).sum(axis=0)).A1
        norms[norms == 0] = 1.0
        inv = sparse.diags(1.0 / norms)
        normalized = ui @ inv
        sim = (normalized.T @ normalized).tocsr()
        sim.setdiag(0)
        sim.eliminate_zeros()

        # Keep only the top-N neighbors per item to bound memory and noise.
        pruned = sparse.lil_matrix(sim.shape, dtype=np.float32)
        for i in range(sim.shape[0]):
            row = sim.getrow(i)
            if row.nnz == 0:
                continue
            if row.nnz > self.n_neighbors:
                idx = np.argpartition(-row.data, self.n_neighbors - 1)[: self.n_neighbors]
                pruned[i, row.indices[idx]] = row.data[idx]
            else:
                pruned[i, row.indices] = row.data
        self.sim_ = pruned.tocsr()
        self.user_items_ = ui
        return self

    def score_items(self, user_id: int) -> np.ndarray:
        if self.sim_ is None or self.user_items_ is None:
            raise RuntimeError("model not fitted")
        if not 0 <= user_id < self.user_items_.shape[0]:
            raise KeyError(f"unknown user_id: {user_id}")
        profile = self.user_items_.getrow(user_id)
        return (profile @ self.sim_).toarray().ravel()
