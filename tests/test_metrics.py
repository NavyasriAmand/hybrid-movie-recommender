import pytest

from recsys.eval.metrics import precision_at_k, recall_at_k


def test_precision_perfect():
    assert precision_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0


def test_precision_partial():
    assert precision_at_k([1, 9, 2, 8], {1, 2}, k=4) == 0.5


def test_recall_counts_all_relevant():
    assert recall_at_k([1, 2], {1, 2, 3, 4}, k=2) == 0.5


def test_empty_relevant_rejected():
    with pytest.raises(ValueError):
        recall_at_k([1], set(), k=1)


def test_bad_k_rejected():
    with pytest.raises(ValueError):
        precision_at_k([1], {1}, k=0)
