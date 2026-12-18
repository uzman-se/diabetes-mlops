# Tests for the FastAPI app
# run with:  pytest -v
import os
import tempfile

# write prediction logs to a temp folder so tests dont touch the real logs
os.environ["LOG_FILE"] = os.path.join(tempfile.mkdtemp(), "predictions.csv")

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_default_patient():
    response = client.post("/predict", json={})
    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] in [0, 1]
    assert 0 <= result["probability"] <= 1


def test_high_risk_vs_low_risk():
    risky = {"HighBP": 1, "HighChol": 1, "BMI": 40, "GenHlth": 5, "Age": 11, "DiffWalk": 1}
    healthy = {"HighBP": 0, "HighChol": 0, "BMI": 22, "GenHlth": 1, "Age": 3, "DiffWalk": 0,
               "PhysActivity": 1, "PhysHlth": 0, "Income": 8, "Education": 6}
    p_risky = client.post("/predict", json=risky).json()["probability"]
    p_healthy = client.post("/predict", json=healthy).json()["probability"]
    # the risky person should get a higher probability
    assert p_risky > p_healthy


def test_invalid_input():
    # BMI 200 is not possible, API should reject it
    response = client.post("/predict", json={"BMI": 200})
    assert response.status_code == 422


def test_prediction_is_logged():
    client.post("/predict", json={})
    assert os.path.exists(os.environ["LOG_FILE"])
