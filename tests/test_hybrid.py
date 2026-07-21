import numpy as np
import pandas as pd
import pytest

from recsys.models.hybrid import HybridModel
from recsys.models.popularity import PopularityModel


class StubModel:
    """Deterministic scores for blend arithmetic tests."""

    def __init__(self, scores):
        self._scores = np.asarray(scores, dtype=float)

    def fit(self, train, n_users, n_items):
        return self

    def score_items(self, user_id):
        return self._scores

    def recommend(self, user_id, k, exclude=None):
        raise NotImplementedError


def make_train(counts):
    rows = []
    ts = 0
    for user, n in enumerate(counts):
        for i in range(n):
            rows.append((user, i, ts))
            ts += 1
    return pd.DataFrame(rows, columns=["user_id", "item_id", "ts"])


def test_alpha_schedule():
    train = make_train([0 + 1, 8, 80])  # users with 1, 8, 80 interactions
    hybrid = HybridModel(StubModel([0]), StubModel([0]), StubModel([0]), tau=8.0)
    hybrid.fit(train, n_users=3, n_items=1)
    assert hybrid.alpha(1) == pytest.approx(0.5)      # n = tau -> 50/50
    assert hybrid.alpha(2) > 0.9                       # heavy user -> personalized
    assert hybrid.alpha(0) < hybrid.alpha(1) < hybrid.alpha(2)


def test_zero_history_user_gets_pure_popularity():
    train = make_train([3])
    pop = StubModel([0.1, 0.9, 0.5])
    hybrid = HybridModel(StubModel([9, 9, 9]), StubModel([9, 9, 9]), pop, tau=8.0)
    hybrid.fit(train, n_users=1, n_items=3)
    hybrid.user_counts_ = np.array([0])
    scores = hybrid.score_items(0)
    assert np.argmax(scores) == 1  # follows popularity, ignores stubs


def test_blend_moves_toward_personalized_with_history():
    train = make_train([100])
    mf = StubModel([1.0, 0.0])
    knn = StubModel([1.0, 0.0])
    pop = StubModel([0.0, 1.0])
    hybrid = HybridModel(mf, knn, pop, tau=8.0)
    hybrid.fit(train, n_users=1, n_items=2)
    scores = hybrid.score_items(0)
    assert scores[0] > scores[1]  # personalization outweighs popularity


def test_invalid_construction():
    with pytest.raises(ValueError):
        HybridModel(StubModel([0]), StubModel([0]), StubModel([0]), tau=0)
    with pytest.raises(ValueError):
        HybridModel(StubModel([0]), StubModel([0]), StubModel([0]), mf_weight=2.0)
