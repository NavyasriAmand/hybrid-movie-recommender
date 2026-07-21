"""Popularity baseline: the honest floor every recommender must beat."""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.models.base import Recommender


class PopularityModel(Recommender):
    name = "popularity"

    def __init__(self) -> None:
        self.scores_: np.ndarray | None = None

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> "PopularityModel":
        counts = np.bincount(train["item_id"].to_numpy(), minlength=n_items).astype(np.float64)
        # Log damping keeps the head from dominating blended scores.
        self.scores_ = np.log1p(counts)
        return self

    def score_items(self, user_id: int) -> np.ndarray:
        if self.scores_ is None:
            raise RuntimeError("model not fitted")
        return self.scores_
