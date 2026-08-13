from fastapi.testclient import TestClient
from app.main import app
import pytest
import math


def test_cgg_api_lifecycle_ctt():
    with TestClient(app) as client:
        # 1. Create Patient
        res = client.post("/patients", json={
            "dob": "1948-05-15",
            "sex": "M",
            "external_mrn": "MRN-PUNE-987"
        })
        assert res.status_code == 201
        patient_id = res.json()["id"]
        
        # 2. Create Caregiver
        res = client.post(f"/patients/{patient_id}/caregivers", json={
            "relationship": "son",
            "is_primary": True
        })
        assert res.status_code == 201
        caregiver_id = res.json()["id"]
        
        # 3. Create Assessment
        res = client.post("/assessments", json={
            "patient_id": patient_id,
            "caregiver_id": caregiver_id,
            "assessment_date": "2026-07-11",
            "assessment_type": "T0",
            "battery_tier": "full",
            "created_by": caregiver_id
        })
        assert res.status_code == 201
        assessment_id = res.json()["id"]
        
        # 4. Submit CTT Instrument scores (e.g. Barthel and Zarit ZBI12)
        res = client.post(f"/assessments/{assessment_id}/instruments", json={
            "instrument_code": "BARTHEL",
            "raw_items": {"q1_feeding": 2, "q2_bathing": 1},
            "raw_score": 60.0
        })
        assert res.status_code == 200
        
        res = client.post(f"/assessments/{assessment_id}/instruments", json={
            "instrument_code": "ZBI12",
            "raw_items": {"q1_strain": 3},
            "raw_score": 18.0
        })
        assert res.status_code == 200
        
        # 5. Compute Gaps
        res = client.post(f"/assessments/{assessment_id}/compute")
        assert res.status_code == 200
        
        data = res.json()
        assert "overall_gap_index" in data
        assert "zone" in data
        assert "domains" in data
        assert len(data["domains"]) == 6
        
        # Verify specific CTT version strings and contract fields
        assert data["engine_version"] == "1.0.0"
        assert data["weights_version"] == "expert_v1"
        assert data["norm_version"] == "1.0.0"
        
        # 6. Retrieve computed result
        res = client.get(f"/assessments/{assessment_id}/gap")
        assert res.status_code == 200
        data_get = res.json()
        assert data_get["overall_gap_index"] == data["overall_gap_index"]

        # 7. Care-Context Fit Model: match team vs demand in a home-ICU setting.
        res = client.post(f"/assessments/{assessment_id}/context-fit", json={
            "acuity_level": "home_icu",
            "geography": "rural",
            "assessed_caregiver_availability": 0.8,
            "additional_team_members": [
                {"label": "hired attendant", "availability": 0.5,
                 "capacity": {"physical": 70, "medical": 55, "cognitive_behavioral": 40,
                              "safety": 60, "psychosocial": 50, "resource": 45}}
            ],
            "evaluate_ladder": True
        })
        assert res.status_code == 200
        fit = res.json()
        assert fit["assessment_id"] == assessment_id
        assert fit["requested_fit"]["setting"]["acuity_level"] == "home_icu"
        assert len(fit["requested_fit"]["domains"]) == 6
        assert 0.0 <= fit["requested_fit"]["escalation_risk"]["probability"] <= 1.0
        assert fit["ladder"]["max_sustainable_setting"] in (
            None, "home_basic", "home_assisted", "home_ward", "home_icu"
        )
        assert len(fit["ladder"]["rungs"]) == 4

        # 8. Registry endpoint exposes the care-context ladder.
        res = client.get("/config/settings")
        assert res.status_code == 200
        assert "home_icu" in res.json()["acuity_ladder"]


def test_care_setup_modulation():
    with TestClient(app) as client:
        # 1. Create Patient
        res = client.post("/patients", json={
            "dob": "1955-08-20",
            "sex": "F",
            "external_mrn": "MRN-PUNE-111"
        })
        assert res.status_code == 201
        patient_id = res.json()["id"]
        
        # 2. Create Caregiver
        res = client.post(f"/patients/{patient_id}/caregivers", json={
            "relationship": "spouse",
            "is_primary": True
        })
        assert res.status_code == 201
        caregiver_id = res.json()["id"]
        
        # 3. Create Care Setup (Rural Home ICU setting)
        res = client.post(f"/patients/{patient_id}/caresetup", json={
            "locale": "rural",
            "infrastructure_tier": "home_icu",
            "power_backup_status": "generator_full",
            "water_reliability": "continuous",
            "road_width_accessible": True,
            "telehealth_connectivity": "moderate",
            "distance_to_hospital_km": 18.5,
            "active_medical_assets": ["ventilator", "suction_machine"]
        })
        assert res.status_code == 200
        
        # Fetch care setup to confirm
        res = client.get(f"/patients/{patient_id}/caresetup")
        assert res.status_code == 200
        setup_data = res.json()
        assert setup_data["locale"] == "rural"
        assert setup_data["infrastructure_tier"] == "home_icu"
        
        # 4. Create Assessment
        res = client.post("/assessments", json={
            "patient_id": patient_id,
            "caregiver_id": caregiver_id,
            "assessment_date": "2026-07-11",
            "assessment_type": "scheduled",
            "battery_tier": "full",
            "created_by": caregiver_id
        })
        assert res.status_code == 201
        assessment_id = res.json()["id"]
        
        # 5. Submit Barthel = 50 (normalized direct = 50)
        # Note: Barthel is inverse, so 50 raw gives 50 normalized.
        res = client.post(f"/assessments/{assessment_id}/instruments", json={
            "instrument_code": "BARTHEL",
            "raw_items": {},
            "raw_score": 50.0
        })
        assert res.status_code == 200
        
        # 6. Compute Gaps
        res = client.post(f"/assessments/{assessment_id}/compute")
        assert res.status_code == 200
        data = res.json()
        
        # Safety domain has safety_mult = 1.8 for Rural Home ICU.
        # Demand before multiplier: 50.0.
        # Frailty factor: 1.075.
        # Compounded demand: 50.0 * 1.075 * 1.8 = 96.75.
        safety_dom = next(d for d in data["domains"] if d["key"] == "safety")
        assert math.isclose(safety_dom["demand"], 96.75, abs_tol=1e-2)


def test_educational_resources_and_prescriptions():
    with TestClient(app) as client:
        # 1. Create Patient & Caregiver
        res = client.post("/patients", json={
            "dob": "1960-04-10",
            "sex": "F",
            "external_mrn": "MRN-PUNE-222"
        })
        assert res.status_code == 201
        patient_id = res.json()["id"]
        
        res = client.post(f"/patients/{patient_id}/caregivers", json={
            "relationship": "daughter",
            "is_primary": True
        })
        assert res.status_code == 201
        caregiver_id = res.json()["id"]

        # 2. Get available resources (seeded on startup)
        res = client.get("/resources")
        assert res.status_code == 200
        resources = res.json()
        assert len(resources) >= 3
        
        resource_ids = [r["id"] for r in resources[:2]]

        # 3. Prescribe lessons to caregiver
        res = client.post(f"/caregivers/{caregiver_id}/prescriptions", json={
            "resource_ids": resource_ids
        })
        assert res.status_code == 201
        pres_resp = res.json()
        assert pres_resp["status"] == "prescribed"
        assert len(pres_resp["prescribed_ids"]) == 2
        
        prescription_id = pres_resp["prescribed_ids"][0]

        # 4. Fetch caregiver dashboard prescriptions
        res = client.get(f"/caregivers/{caregiver_id}/prescriptions")
        assert res.status_code == 200
        dashboard = res.json()
        assert len(dashboard) == 2
        assert dashboard[0]["status"] == "prescribed"
        assert dashboard[0]["resource"]["title"] is not None

        # 5. Update prescription status to in_progress
        res = client.post(f"/prescriptions/{prescription_id}/status", json={
            "status": "in_progress"
        })
        assert res.status_code == 200
        assert res.json()["status"] == "in_progress"

        # 6. Update prescription status to completed
        res = client.post(f"/prescriptions/{prescription_id}/status", json={
            "status": "completed"
        })
        assert res.status_code == 200
        assert res.json()["status"] == "completed"

        # Fetch again to verify completed timestamps
        res = client.get(f"/caregivers/{caregiver_id}/prescriptions")
        assert res.status_code == 200
        dashboard_updated = res.json()
        completed_p = next(p for p in dashboard_updated if p["id"] == prescription_id)
        assert completed_p["status"] == "completed"
        assert completed_p["completed_at"] is not None


def test_caregroups_and_patient_classifications():
    from app.core.db import SessionLocal
    from app.core.models import AppUser
    import uuid
    import datetime

    # 1. Create a dummy AppUser in the database
    db = SessionLocal()
    user_id1 = uuid.uuid4()
    user_id2 = uuid.uuid4()
    user1 = AppUser(id=user_id1, name="Anjali Joshi", role="clinician")
    user2 = AppUser(id=user_id2, name="Amit Joshi", role="nurse")
    db.add(user1)
    db.add(user2)
    db.commit()
    db.close()

    with TestClient(app) as client:
        # 2. Create Pediatric Patient with Autism
        # DOB 2015-06-15 means child (<18 years)
        res = client.post("/patients", json={
            "dob": "2015-06-15",
            "sex": "M",
            "external_mrn": "MRN-KID-001",
            "disability_type": "autism"
        })
        assert res.status_code == 201
        patient_id = res.json()["id"]

        # Verify age group derivation
        res = client.get(f"/patients/{patient_id}/agegroup")
        assert res.status_code == 200
        age_data = res.json()
        assert age_data["age_group"] == "child"
        assert age_data["disability_type"] == "autism"

        # 3. Create Caregroup Circle
        res = client.post("/caregroups", json={
            "name": "Joshi Pediatric Support Circle",
            "description": "Family forum for care coordination",
            "member_ids": [str(user_id1)]
        })
        assert res.status_code == 201
        group_id = res.json()["id"]

        # Add second member
        res = client.post(f"/caregroups/{group_id}/members", json={
            "user_id": str(user_id2),
            "role": "member"
        })
        assert res.status_code == 200
        assert res.json()["status"] == "added"

        # 4. Message Board discussion
        res = client.get(f"/caregroups/{group_id}/posts")
        assert res.status_code == 200
        assert len(res.json()) == 0

        res = client.post(f"/caregroups/{group_id}/posts", json={
            "author_id": str(user_id1),
            "content": "Schedule clinical check for next Tuesday."
        })
        assert res.status_code == 201
        assert res.json()["content"] == "Schedule clinical check for next Tuesday."

        # Fetch posts
        res = client.get(f"/caregroups/{group_id}/posts")
        assert res.status_code == 200
        posts = res.json()
        assert len(posts) == 1
        assert posts[0]["content"] == "Schedule clinical check for next Tuesday."
        assert posts[0]["author_name"] == "Anjali Joshi"

def test_api_new_instruments():
    with TestClient(app) as client:
        # 1. Create Patient
        res = client.post("/patients", json={
            "dob": "1948-05-15",
            "sex": "M",
            "external_mrn": "MRN-PUNE-NEW"
        })
        assert res.status_code == 201
        patient_id = res.json()["id"]
        
        # 2. Create Caregiver
        res = client.post(f"/patients/{patient_id}/caregivers", json={
            "relationship": "son",
            "is_primary": True
        })
        assert res.status_code == 201
        caregiver_id = res.json()["id"]
        
        # 3. Create Assessment
        res = client.post("/assessments", json={
            "patient_id": patient_id,
            "caregiver_id": caregiver_id,
            "assessment_date": "2026-07-11",
            "assessment_type": "T0",
            "battery_tier": "full",
            "created_by": caregiver_id
        })
        assert res.status_code == 201
        assessment_id = res.json()["id"]
        
        # 4. Submit CTT Instrument scores for KATZ, ZBI22, CSAQ
        res = client.post(f"/assessments/{assessment_id}/instruments", json={
            "instrument_code": "KATZ",
            "raw_items": {"q1_bathing": 1},
            "raw_score": 3.0
        })
        assert res.status_code == 200
        
        res = client.post(f"/assessments/{assessment_id}/instruments", json={
            "instrument_code": "ZBI22",
            "raw_items": {"q1_strain": 3},
            "raw_score": 44.0
        })
        assert res.status_code == 200

        res = client.post(f"/assessments/{assessment_id}/instruments", json={
            "instrument_code": "CSAQ",
            "raw_items": {"q1_decision": 1},
            "raw_score": 10.0
        })
        assert res.status_code == 200
        
        # 5. Compute Gaps
        res = client.post(f"/assessments/{assessment_id}/compute")
        assert res.status_code == 200
        
        data = res.json()
        assert "overall_gap_index" in data
        assert "zone" in data
        assert "domains" in data
        
        physical_dom = next(d for d in data["domains"] if d["key"] == "physical")
        psychosocial_dom = next(d for d in data["domains"] if d["key"] == "psychosocial")
        
        # Physical demand should be around 53.75 (3.0 raw score on KATZ = 50.0 normalized, frailty = 1.075, 50 * 1.075 = 53.75)
        assert math.isclose(physical_dom["demand"], 53.75, abs_tol=0.1)
        # Psychosocial capacity should be around 42.35
        assert math.isclose(psychosocial_dom["capacity"], 42.35, abs_tol=0.1)




