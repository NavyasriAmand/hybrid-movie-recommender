"""Ranking metrics with per-segment slicing for the cold-start ablation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.models.base import Recommender


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not recommended:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / min(k, len(recommended))


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        raise ValueError("relevant set must be non-empty")
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


@dataclass
class SegmentResult:
    segment: str
    n_users: int
    precision: float
    recall: float


def evaluate(model: Recommender, train: pd.DataFrame, test: pd.DataFrame, k: int,
             cold_threshold: int) -> list[SegmentResult]:
    """Evaluate Precision@K and Recall@K overall and per cold/warm segment.

    Training items are excluded from recommendations (standard protocol);
    the model must surface unseen items, not replay history.
    """
    train_items = train.groupby("user_id")["item_id"].agg(set)
    test_items = test.groupby("user_id")["item_id"].agg(set)
    train_counts = train.groupby("user_id").size()

    rows: list[tuple[str, float, float]] = []
    for user_id, relevant in test_items.items():
        seen = train_items.get(user_id, set())
        recs = model.recommend(int(user_id), k=k, exclude=seen)
        p = precision_at_k(recs, relevant, k)
        r = recall_at_k(recs, relevant, k)
        segment = "cold" if train_counts.get(user_id, 0) < cold_threshold else "warm"
        rows.append((segment, p, r))

    frame = pd.DataFrame(rows, columns=["segment", "precision", "recall"])
    results = []
    for seg, grp in [("all", frame)] + list(frame.groupby("segment")):
        results.append(SegmentResult(segment=str(seg), n_users=len(grp),
                                     precision=float(grp["precision"].mean()),
                                     recall=float(grp["recall"].mean())))
    return results
