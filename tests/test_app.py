"""Tests for the prediction API.

Needs model.joblib, so run training/boosted.py first.
Run from the project folder with: python3 -m pytest
"""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

FLIGHT = {"airline": "F9", "origin": "MCO", "dest": "DTW",
          "departure": "20:10", "distance": 957, "planned_minutes": 160}


def predict(**changes):
    """Send the normal flight, with any changes applied."""
    return client.post("/predict", json={**FLIGHT, **changes})


def test_evening_is_riskier_than_morning():
    evening = predict().json()["probability"]
    morning = predict(departure="06:10").json()["probability"]
    assert evening > morning


def test_lowercase_gives_the_same_answer():
    lowercase = predict(airline="f9", origin="mco", dest="dtw")
    assert lowercase.status_code == 200
    assert lowercase.json() == predict().json()


def test_unknown_airline_is_rejected():
    response = predict(airline="F8")
    assert response.status_code == 422
    assert "Unknown airline" in response.json()["detail"]


def test_unknown_origin_is_rejected():
    response = predict(origin="string")
    assert response.status_code == 422
    assert "Unknown origin" in response.json()["detail"]


def test_unknown_destination_is_rejected():
    response = predict(dest="string")
    assert response.status_code == 422
    assert "Unknown destination" in response.json()["detail"]


def test_zero_distance_is_rejected():
    assert predict(distance=0).status_code == 422
