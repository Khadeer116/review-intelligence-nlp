from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "running" in response.json()["message"]


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_analyze_endpoint():
    response = client.post(
        "/analyze",
        json={
            "review": "The headphones have clear sound but keep disconnecting."
        }
    )

    assert response.status_code == 200

    data = response.json()
    assert any(
        item["aspect"] == "sound" and item["sentiment"] == "Positive"
        for item in data["aspects"]
    )
    assert any(
        item["aspect"] == "connectivity" and item["sentiment"] == "Negative"
        for item in data["aspects"]
    )


def test_invalid_request():
    response = client.post("/analyze", json={})
    assert response.status_code == 422


def test_nlp_pipeline_endpoint():
    response = client.post(
        "/nlp/pipeline",
        json={
            "review": "The headphones have clear sound but keep disconnecting."
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "tokens" in data
    assert "stemmed_tokens" in data
    assert "lemmatized_tokens" in data
    assert "ml_sentiment" in data
    assert "aspects" in data
