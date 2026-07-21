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
        k = min(k, scores.shape[0])
        top = np.argpartition(-scores, k - 1)[:k]
        return top[np.argsort(-scores[top])].tolist()
