"""Synthetic interaction dataset with controllable cold-start structure.

Why synthetic instead of MovieLens: see docs/adr/0002. In short, we need a
deterministic dataset with a tunable cold-user fraction so the cold-start
ablation is reproducible, and we avoid redistributing licensed data.

The generative story:
- Each user and item gets a latent taste/topic vector (mixture over genres).
- Item popularity follows a power law (a small head, a long tail), matching
  real catalog behavior.
- A user's interaction count follows a lognormal, then a configured fraction
  of users is truncated to 2-4 interactions to form a genuine cold segment.
- An interaction is sampled proportionally to (taste affinity x popularity),
  which gives collaborative structure a model can actually learn.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

N_GENRES = 8
POPULARITY_TEMPER = 0.35


@dataclass(frozen=True)
class GeneratorParams:
    n_users: int
    n_items: int
    n_interactions: int
    cold_user_fraction: float
    seed: int

    def validate(self) -> None:
        if self.n_users <= 0 or self.n_items <= 0:
            raise ValueError("n_users and n_items must be positive")
        if not 0.0 <= self.cold_user_fraction < 1.0:
            raise ValueError("cold_user_fraction must be in [0, 1)")
        if self.n_interactions < self.n_users:
            raise ValueError("need at least one interaction per user")


def generate(params: GeneratorParams) -> pd.DataFrame:
    """Return an interactions frame with columns user_id, item_id, ts."""
    params.validate()
    rng = np.random.default_rng(params.seed)

    # Sharp taste vectors (low Dirichlet alpha) give users strong genre
    # preferences, so collaborative signal is learnable. The popularity prior
    # is tempered with an exponent < 1; without it the Zipf head absorbed
    # 40%+ of all interactions and every model collapsed onto the popularity
    # ranking (see docs/adr and the war story in the README).
    user_taste = rng.dirichlet(alpha=np.full(N_GENRES, 0.12), size=params.n_users)
    item_topic = rng.dirichlet(alpha=np.full(N_GENRES, 0.08), size=params.n_items)
    popularity = rng.zipf(a=1.6, size=params.n_items).astype(np.float64)
    popularity = popularity ** POPULARITY_TEMPER
    popularity /= popularity.sum()

    counts = rng.lognormal(mean=np.log(params.n_interactions / params.n_users), sigma=0.9,
                           size=params.n_users)
    counts = np.maximum(counts, 5).astype(np.int64)

    n_cold = int(params.cold_user_fraction * params.n_users)
    cold_users = rng.choice(params.n_users, size=n_cold, replace=False)
    counts[cold_users] = rng.integers(2, 5, size=n_cold)

    non_cold = np.setdiff1d(np.arange(params.n_users), cold_users)
    budget = params.n_interactions - counts[cold_users].sum()
    scale = budget / counts[non_cold].sum()
    counts[non_cold] = np.maximum((counts[non_cold] * scale).astype(np.int64), 5)

    affinity = user_taste @ item_topic.T  # (n_users, n_items)
    rows: list[np.ndarray] = []
    ts_counter = 0
    for u in range(params.n_users):
        probs = affinity[u] * popularity
        probs = probs / probs.sum()
        k = min(int(counts[u]), params.n_items)
        items = rng.choice(params.n_items, size=k, replace=False, p=probs)
        ts = ts_counter + np.arange(k)
        ts_counter += k
        rows.append(np.column_stack([np.full(k, u), items, ts]))

    frame = pd.DataFrame(np.vstack(rows), columns=["user_id", "item_id", "ts"])
    logger.info("generated %d interactions for %d users x %d items",
                len(frame), params.n_users, params.n_items)
    return frame


def temporal_split(frame: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-user temporal split: the most recent interactions go to test.

    Every user keeps at least one train row and, when they have 2+ rows,
    at least one test row, so cold users are evaluable.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    frame = frame.sort_values(["user_id", "ts"], kind="stable")
    grp = frame.groupby("user_id", sort=False)
    sizes = grp["ts"].transform("size")
    rank = grp.cumcount()
    n_test = np.maximum((sizes * test_fraction).astype(int), 1)
    n_test = np.minimum(n_test, sizes - 1)  # always keep >= 1 train row
    is_test = rank >= (sizes - n_test)
    return frame[~is_test].reset_index(drop=True), frame[is_test].reset_index(drop=True)


def write_dataset(frame: pd.DataFrame, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "interactions.csv"
    frame.to_csv(path, index=False)
    return path
