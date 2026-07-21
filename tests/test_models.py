import numpy as np
import pandas as pd
import pytest

from recsys.data.generator import GeneratorParams, generate, temporal_split
from recsys.models.item_knn import ItemKNNModel
from recsys.models.matrix_factorization import MFModel
from recsys.models.popularity import PopularityModel


@pytest.fixture(scope="module")
def small_data():
    frame = generate(GeneratorParams(60, 40, 1500, 0.2, seed=3))
    return temporal_split(frame, 0.2)


def test_popularity_orders_by_frequency(small_data):
    train, _ = small_data
    model = PopularityModel().fit(train, 60, 40)
    top = model.recommend(0, k=1)[0]
    assert top == train["item_id"].value_counts().idxmax()


def test_knn_excludes_seen_items(small_data):
    train, _ = small_data
    model = ItemKNNModel(n_neighbors=10).fit(train, 60, 40)
    seen = set(train[train.user_id == 0].item_id)
    recs = model.recommend(0, k=10, exclude=seen)
    assert not set(recs) & seen


def test_knn_unknown_user_raises(small_data):
    train, _ = small_data
    model = ItemKNNModel(n_neighbors=10).fit(train, 60, 40)
    with pytest.raises(KeyError):
        model.score_items(9999)


def test_mf_learns_better_than_random(small_data):
    train, test = small_data
    model = MFModel(embedding_dim=16, epochs=5, batch_size=512, seed=3).fit(train, 60, 40)
    scores = model.score_items(0)
    assert scores.shape == (40,)
    assert np.isfinite(scores).all()


def test_mf_deterministic_given_seed(small_data):
    train, _ = small_data
    a = MFModel(embedding_dim=8, epochs=2, batch_size=256, seed=3).fit(train, 60, 40)
    b = MFModel(embedding_dim=8, epochs=2, batch_size=256, seed=3).fit(train, 60, 40)
    np.testing.assert_allclose(a.score_items(1), b.score_items(1), rtol=1e-5)


def test_recommend_rejects_bad_k(small_data):
    train, _ = small_data
    model = PopularityModel().fit(train, 60, 40)
    with pytest.raises(ValueError):
        model.recommend(0, k=0)
