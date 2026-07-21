import json

import yaml

from recsys.pipeline import run


def test_pipeline_end_to_end(tmp_path):
    """Tiny full run: generate, train all models, evaluate, persist."""
    cfg = {
        "data": {"n_users": 80, "n_items": 50, "n_interactions": 2000,
                 "cold_user_fraction": 0.2, "seed": 5,
                 "output_dir": str(tmp_path / "data")},
        "model": {"embedding_dim": 8, "epochs": 2, "batch_size": 512,
                  "learning_rate": 0.01, "weight_decay": 0.00001,
                  "negatives_per_positive": 2},
        "hybrid": {"tau": 8.0, "knn_neighbors": 10, "cold_user_threshold": 5},
        "eval": {"k": 5, "test_fraction": 0.2},
        "serving": {"host": "0.0.0.0", "port": 8080, "default_k": 5},
        "artifacts_dir": str(tmp_path / "artifacts"),
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    report = run(str(cfg_path))

    assert set(report["models"]) == {"popularity", "item_knn", "mf_bpr", "hybrid"}
    for segments in report["models"].values():
        names = {s["segment"] for s in segments}
        assert names == {"all", "cold", "warm"}
    assert (tmp_path / "artifacts" / "models.pkl").exists()
    saved = json.loads((tmp_path / "artifacts" / "eval_report.json").read_text())
    assert saved["k"] == 5
