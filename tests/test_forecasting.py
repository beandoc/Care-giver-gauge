import pytest
import uuid
import datetime
from fastapi.testclient import TestClient
from app.main import app
from app.core.clinical.forecasting import predict_breakdown_risk

def test_predict_breakdown_risk_math():
    # Scenario 1: Stable, small gap
    traj_stable = [
        {"date": "2026-04-10", "score": 2.0},
        {"date": "2026-05-10", "score": 2.2},
        {"date": "2026-06-10", "score": 2.1}
    ]
    res_stable = predict_breakdown_risk(traj_stable, caregiver_capacity=80.0)
    assert res_stable["triage_status"] == "stable"
    assert res_stable["breakdown_probability_3m"] < 0.25
    
    # Scenario 2: Rapidly widening gap in red zone
    traj_critical = [
        {"date": "2026-04-10", "score": 4.0},
        {"date": "2026-05-10", "score": 8.5},
        {"date": "2026-06-10", "score": 14.2} # Gap > 8.0, velocity is high
    ]
    res_critical = predict_breakdown_risk(traj_critical, caregiver_capacity=40.0)
    assert res_critical["triage_status"] == "critical_risk"
    assert res_critical["breakdown_probability_3m"] >= 0.55
    assert "CRITICAL ALERT" in res_critical["recommendation"]

def test_burnout_forecast_endpoint():
    with TestClient(app) as client:
        # Create Patient
        res = client.post("/patients", json={
            "dob": "1960-01-01",
            "sex": "M",
            "external_mrn": "MRN-FORECAST-1"
        })
        assert res.status_code == 201
        patient_id = res.json()["id"]
        
        # Fetch forecast for patient with empty trajectory
        res = client.get(f"/patients/{patient_id}/burnout-forecast")
        assert res.status_code == 200
        data = res.json()
        assert data["breakdown_probability_3m"] == 0.0
        assert "No trajectory history" in data["recommendation"]
