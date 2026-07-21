"""Confidence-weighted hybrid: the core idea of this repo.

Per-user blend weight:

    alpha(u) = n_u / (n_u + tau)

where n_u is the user's training interaction count and tau is the half-life
of trust in personalization. The final score is

    score(u, i) = alpha(u) * [w * mf(u, i) + (1 - w) * knn(u, i)]
                + (1 - alpha(u)) * popularity(i)

A brand-new user (n_u = 0) gets pure popularity. A user with n_u = tau sits
at a 50/50 blend. Heavy users converge to the personalized models. There is
no hard if/else cliff between "cold" and "warm", so ranking quality degrades
smoothly instead of jumping between regimes.

Each component's scores are min-max normalized per user before blending so
no model dominates purely through its score scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.models.base import Recommender


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


class HybridModel(Recommender):
    name = "hybrid"

    def __init__(self, mf: Recommender, knn: Recommender, popularity: Recommender,
                 tau: float = 8.0, mf_weight: float = 0.6) -> None:
        if tau <= 0:
            raise ValueError("tau must be positive")
        if not 0.0 <= mf_weight <= 1.0:
            raise ValueError("mf_weight must be in [0, 1]")
        self.mf = mf
        self.knn = knn
        self.popularity = popularity
        self.tau = tau
        self.mf_weight = mf_weight
        self.user_counts_: np.ndarray | None = None

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> "HybridModel":
        # Component models are fitted by the pipeline; here we only need
        # per-user interaction counts for the blend weight.
        self.user_counts_ = np.bincount(train["user_id"].to_numpy(), minlength=n_users)
        return self

    def alpha(self, user_id: int) -> float:
        if self.user_counts_ is None:
            raise RuntimeError("model not fitted")
        n_u = float(self.user_counts_[user_id]) if user_id < len(self.user_counts_) else 0.0
        return n_u / (n_u + self.tau)

    def score_items(self, user_id: int) -> np.ndarray:
        a = self.alpha(user_id)
        pop = _minmax(self.popularity.score_items(user_id))
        if a == 0.0:
            return pop
        mf = _minmax(self.mf.score_items(user_id))
        knn = _minmax(self.knn.score_items(user_id))
        personalized = self.mf_weight * mf + (1.0 - self.mf_weight) * knn
        return a * personalized + (1.0 - a) * pop
