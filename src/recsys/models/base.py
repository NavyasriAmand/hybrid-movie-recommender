"""Recommender interface shared by all models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Recommender(ABC):
    """A trained model that can score every item for a given user."""

    name: str = "base"

    @abstractmethod
    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> "Recommender":
        ...

    @abstractmethod
    def score_items(self, user_id: int) -> np.ndarray:
        """Return a score for every item, shape (n_items,). Higher is better."""
        ...

    def recommend(self, user_id: int, k: int, exclude: set[int] | None = None) -> list[int]:
        if k <= 0:
            raise ValueError("k must be positive")
        scores = self.score_items(user_id).astype(np.float64, copy=True)
        if exclude:
            scores[list(exclude)] = -np.inf
        # Never backfill with excluded items: if fewer than k items remain
        # recommendable, return fewer than k. Found via a failing test where
        # a user who had seen 32 of 40 items was re-recommended seen items.
        n_available = int(np.isfinite(scores).sum())
        k = min(k, scores.shape[0], n_available)
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        return top[np.argsort(-scores[top])].tolist()
