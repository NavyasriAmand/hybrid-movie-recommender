import pytest

from recsys.serving.app import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app("artifacts/models.pkl")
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


def test_validation_errors(client):
    assert client.get("/recommendations/abc").status_code == 400
    assert client.get("/recommendations/-3").status_code == 400
    assert client.get("/recommendations/5?k=0").status_code == 400
    assert client.get("/recommendations/5?k=very").status_code == 400
