"""Flask serving layer for the hybrid recommender.

Endpoints:
    GET /health                          liveness and model status
    GET /recommendations/<user_id>?k=10  top-K items with blend metadata

Design notes:
- Models are loaded once at startup from the pickled artifact, not per
  request. Scoring one user is a dense matmul over 1200 items, well under
  the latency budget at this catalog size (see the Pivot section of the
  README for the Faiss trigger condition).
- Unknown users are not an error: they get the popularity prior with
  alpha=0 and the response says so. New accounts are the cold-start case
  this system exists to handle.
- Every request is logged as one JSON line with latency in milliseconds.
"""

from __future__ import annotations

import logging
import os
import pickle
import time
from pathlib import Path

from flask import Flask, jsonify, request

from recsys.logging_config import configure_logging

logger = logging.getLogger(__name__)

MAX_K = 100


def load_artifacts(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"model artifact not found at {path}; run `python -m recsys.pipeline` first")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def create_app(artifact_path: str | None = None) -> Flask:
    configure_logging()
    app = Flask(__name__)
    artifact_path = artifact_path or os.environ.get(
        "RECSYS_MODEL_PATH", "artifacts/models.pkl")
    bundle = load_artifacts(artifact_path)
    hybrid = bundle["hybrid"]
    train_items: dict[int, set[int]] = bundle["train_items"]
    n_users = len(hybrid.user_counts_)
    default_k = int(os.environ.get("RECSYS_SERVING_DEFAULT_K", "10"))

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": hybrid.name, "n_users": n_users})

    @app.get("/recommendations/<user_id>")
    def recommendations(user_id: str):
        start = time.perf_counter()
        try:
            uid = int(user_id)
        except ValueError:
            return jsonify({"error": "user_id must be an integer"}), 400
        if uid < 0:
            return jsonify({"error": "user_id must be non-negative"}), 400

        try:
            k = int(request.args.get("k", default_k))
        except ValueError:
            return jsonify({"error": "k must be an integer"}), 400
        if not 1 <= k <= MAX_K:
            return jsonify({"error": f"k must be between 1 and {MAX_K}"}), 400

        known = uid < n_users
        if known:
            items = hybrid.recommend(uid, k=k, exclude=train_items.get(uid, set()))
            alpha = hybrid.alpha(uid)
        else:
            # Cold fallback: rank by the popularity component only.
            items = hybrid.popularity.recommend(0, k=k)
            alpha = 0.0

        latency_ms = (time.perf_counter() - start) * 1000
        logger.info("recommend", extra={"extra_fields": {
            "user_id": uid, "k": k, "known_user": known,
            "alpha": round(alpha, 4), "latency_ms": round(latency_ms, 2)}})
        return jsonify({
            "user_id": uid,
            "known_user": known,
            "alpha": round(alpha, 4),
            "items": items,
        })

    @app.errorhandler(Exception)
    def on_error(exc):
        logger.exception("unhandled error")
        return jsonify({"error": "internal server error"}), 500

    return app


def main() -> None:
    app = create_app()
    host = os.environ.get("RECSYS_SERVING_HOST", "0.0.0.0")
    port = int(os.environ.get("RECSYS_SERVING_PORT", "8080"))
    app.run(host=host, port=port)


if __name__ == "__main__":
    main()
