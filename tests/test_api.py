import pytest
import yaml

from recsys.pipeline import run
from recsys.serving.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Hermetic client: trains a tiny model bundle instead of depending on
    a pre-existing artifacts/ directory. Keeps CI green on fresh checkouts."""
    tmp = tmp_path_factory.mktemp("api")
    cfg = {
        "data": {"n_users": 80, "n_items": 50, "n_interactions": 2000,
                 "cold_user_fraction": 0.2, "seed": 5,
                 "output_dir": str(tmp / "data")},
        "model": {"embedding_dim": 8, "epochs": 2, "batch_size": 512,
                  "learning_rate": 0.01, "weight_decay": 0.00001,
                  "negatives_per_positive": 2},
        "hybrid": {"tau": 8.0, "knn_neighbors": 10, "cold_user_threshold": 5},
        "eval": {"k": 5, "test_fraction": 0.2},
        "serving": {"host": "0.0.0.0", "port": 8080, "default_k": 5},
        "artifacts_dir": str(tmp / "artifacts"),
    }
    cfg_path = tmp / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    run(str(cfg_path))

    app = create_app(str(tmp / "artifacts" / "models.pkl"))
    app.testing = True
    return app.test_client()


def test_health(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok"
    assert body["model"] == "hybrid"


def test_known_user_recommendations(client):
    body = client.get("/recommendations/5?k=7").get_json()
    assert body["known_user"] is True
    assert len(body["items"]) == 7
    assert len(set(body["items"])) == 7
    assert 0.0 < body["alpha"] <= 1.0


def test_unknown_user_falls_back_to_popularity(client):
    body = client.get("/recommendations/999999").get_json()
    assert body["known_user"] is False
    assert body["alpha"] == 0.0
    assert body["items"]


def test_missing_artifact_fails_fast():
    with pytest.raises(FileNotFoundError):
        create_app("does/not/exist.pkl")


def test_validation_errors(client):
    assert client.get("/recommendations/abc").status_code == 400
    assert client.get("/recommendations/-3").status_code == 400
    assert client.get("/recommendations/5?k=0").status_code == 400
    assert client.get("/recommendations/5?k=very").status_code == 400
