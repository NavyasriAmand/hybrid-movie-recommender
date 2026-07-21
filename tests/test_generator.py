import numpy as np
import pandas as pd
import pytest

from recsys.data.generator import GeneratorParams, generate, temporal_split


def small_params(**overrides):
    base = dict(n_users=120, n_items=80, n_interactions=3000,
                cold_user_fraction=0.2, seed=7)
    base.update(overrides)
    return GeneratorParams(**base)


def test_deterministic_with_same_seed():
    a = generate(small_params())
    b = generate(small_params())
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a = generate(small_params())
    b = generate(small_params(seed=8))
    assert not a.equals(b)


def test_cold_segment_exists():
    frame = generate(small_params())
    train, _ = temporal_split(frame, 0.2)
    counts = train.groupby("user_id").size()
    assert (counts < 5).sum() >= 0.15 * 120


def test_split_keeps_every_user_in_both_sides():
    frame = generate(small_params())
    train, test = temporal_split(frame, 0.2)
    assert train["user_id"].nunique() == 120
    assert test["user_id"].nunique() == 120
    # temporal ordering: for each user, max train ts < min test ts
    max_train = train.groupby("user_id")["ts"].max()
    min_test = test.groupby("user_id")["ts"].min()
    assert (max_train < min_test).all()


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        small_params(cold_user_fraction=1.5).validate()
    with pytest.raises(ValueError):
        small_params(n_users=0).validate()
    with pytest.raises(ValueError):
        temporal_split(generate(small_params()), 0.0)
