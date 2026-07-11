import pytest
from fastapi.testclient import TestClient
from app.main import app

def test_symptom_checker():
    with TestClient(app) as client:
        # High match confidence
        res = client.post("/symptom-checker", json={
            "query": "Patient has sudden chest pain and shortness of breath"
        })
        assert res.status_code == 200
        data = res.json()
        assert "heart attack" in data["triage_advice"].lower() or "medical emergency" in data["triage_advice"].lower()
        
        # Low match confidence
        res = client.post("/symptom-checker", json={
            "query": "The sky is blue today"
        })
        assert res.status_code == 200
        data = res.json()
        assert data["confidence"] == "low"
