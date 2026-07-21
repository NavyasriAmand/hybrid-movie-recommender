"""End-to-end training pipeline: generate, split, fit, evaluate, persist."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

from recsys.config import Config
from recsys.data.generator import GeneratorParams, generate, temporal_split, write_dataset
from recsys.eval.metrics import evaluate
from recsys.logging_config import configure_logging
from recsys.models.hybrid import HybridModel
from recsys.models.item_knn import ItemKNNModel
from recsys.models.matrix_factorization import MFModel
from recsys.models.popularity import PopularityModel

logger = logging.getLogger(__name__)


def run(config_path: str | None = None) -> dict:
    cfg = Config.load(config_path)
    d = cfg.section("data")
    m = cfg.section("model")
    h = cfg.section("hybrid")
    e = cfg.section("eval")

    params = GeneratorParams(
        n_users=int(d["n_users"]), n_items=int(d["n_items"]),
        n_interactions=int(d["n_interactions"]),
        cold_user_fraction=float(d["cold_user_fraction"]), seed=int(d["seed"]))
    frame = generate(params)
    write_dataset(frame, d["output_dir"])
    train, test = temporal_split(frame, float(e["test_fraction"]))
    logger.info("split done", extra={"extra_fields": {"train": len(train), "test": len(test)}})

    n_users, n_items = params.n_users, params.n_items
    pop = PopularityModel().fit(train, n_users, n_items)
    knn = ItemKNNModel(n_neighbors=int(h["knn_neighbors"])).fit(train, n_users, n_items)
    mf = MFModel(embedding_dim=int(m["embedding_dim"]), epochs=int(m["epochs"]),
                 batch_size=int(m["batch_size"]), learning_rate=float(m["learning_rate"]),
                 weight_decay=float(m["weight_decay"]),
                 negatives_per_positive=int(m["negatives_per_positive"]),
                 seed=int(d["seed"])).fit(train, n_users, n_items)
    hybrid = HybridModel(mf=mf, knn=knn, popularity=pop,
                         tau=float(h["tau"])).fit(train, n_users, n_items)

    k = int(e["k"])
    cold = int(h["cold_user_threshold"])
    report: dict = {"k": k, "cold_user_threshold": cold, "models": {}}
    for model in (pop, knn, mf, hybrid):
        segments = evaluate(model, train, test, k=k, cold_threshold=cold)
        report["models"][model.name] = [s.__dict__ for s in segments]
        for s in segments:
            logger.info("eval", extra={"extra_fields": {
                "model": model.name, "segment": s.segment, "n_users": s.n_users,
                f"precision_at_{k}": round(s.precision, 4),
                f"recall_at_{k}": round(s.recall, 4)}})

    artifacts = Path(str(cfg.raw.get("artifacts_dir", "artifacts")))
    artifacts.mkdir(parents=True, exist_ok=True)
    with open(artifacts / "models.pkl", "wb") as fh:
        pickle.dump({"hybrid": hybrid, "train_items": train.groupby("user_id")["item_id"].agg(set).to_dict()}, fh)
    with open(artifacts / "eval_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("artifacts written", extra={"extra_fields": {"dir": str(artifacts)}})
    return report


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Train and evaluate the hybrid recommender")
    parser.add_argument("--config", default=None, help="path to YAML config")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
