from fastapi import FastAPI, HTTPException, status, Depends
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
import uuid
import json
import math
import datetime

from app.core.db import SessionLocal, init_db, get_calibrated_parameters
from app.core.models import (
    Patient,
    Caregiver,
    Household,
    HouseholdMembership,
    Assessment,
    CatSession,
    ItemAdministration,
    ThetaEstimate,
    DomainGap,
    GapResult,
    InterventionRecommendation,
    InstrumentResult,
    Item,
    ItemParameter,
    CalibrationVersion,
    CatConfigVersion,
    DomainWeightsVersion,
    EngineVersion,
    AppUser,
    CareSetup,
    EducationalResource,
    CaregiverPrescription,
    CareGroup,
    CareGroupMembership,
    CareGroupPost
)



from app.core.clinical.engine import (
    compute_gap_index,
    normalize,
    estimate_theta_eap,
    select_next_item,
    item_fisher_information,
    ENGINE_VERSION,
    WEIGHTS_VERSION,
    CALIBRATION_VERSION
)
from app.core.clinical.registry import DEFAULT_DOMAIN_WEIGHTS, INSTRUMENTS
from app.models.schemas import (
    InstrumentSubmitRequest,
    ComputeGapResponse,
    CatStepRequest,
    CatStepResponse,
    ContextFitRequest,
)
from app.core.clinical.matching import score_fit, evaluate_ladder
from app.core.clinical.settings import DOMAINS as CCFM_DOMAINS

from fastapi.responses import FileResponse

app = FastAPI(title="Caregiver Gap Gauge (CGG) API Engine")

@app.get("/", include_in_schema=False)
def serve_index_html():
    return FileResponse("index.html")


# Build DNS UUID reverse key map from configurations
ITEM_KEY_BY_UUID = {}
try:
    params_data = get_calibrated_parameters("v1")
    for dom_code, dom_meta in params_data.get("domains", {}).items():
        for item_key in dom_meta.get("items", {}).keys():
            u = uuid.uuid5(uuid.NAMESPACE_DNS, item_key)
            ITEM_KEY_BY_UUID[u] = item_key
            ITEM_KEY_BY_UUID[str(u)] = item_key
except Exception:
    pass

# Dependency to get db session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.on_event("startup")
def startup_event():
    init_db()
    # Re-run key map build to ensure it reads after database seeder runs
    global ITEM_KEY_BY_UUID
    try:
        params_data = get_calibrated_parameters("v1")
        for dom_code, dom_meta in params_data.get("domains", {}).items():
            for item_key in dom_meta.get("items", {}).keys():
                u = uuid.uuid5(uuid.NAMESPACE_DNS, item_key)
                ITEM_KEY_BY_UUID[u] = item_key
                ITEM_KEY_BY_UUID[str(u)] = item_key
    except Exception:
        pass

class PatientCreate(BaseModel):
    external_mrn: Optional[str] = None
    dob: str
    sex: str
    primary_diagnosis: Optional[str] = "Geriatric maintenance"
    cfs: Optional[int] = 3
    disability_type: Optional[str] = "other"

class CareGroupCreate(BaseModel):
    name: str
    description: Optional[str] = None
    member_ids: List[str]

class AddMemberRequest(BaseModel):
    user_id: str
    role: Optional[str] = "member"

class PostMessageRequest(BaseModel):
    author_id: str
    content: str


class CareSetupCreate(BaseModel):
    locale: str
    infrastructure_tier: str
    power_backup_status: str
    water_reliability: str
    road_width_accessible: bool
    telehealth_connectivity: str
    distance_to_hospital_km: float
    active_medical_assets: List[str]

class PrescribeRequest(BaseModel):
    resource_ids: List[str]

class PrescriptionStatusUpdate(BaseModel):
    status: str  # 'prescribed' | 'in_progress' | 'completed'



class CaregiverCreate(BaseModel):
    relationship: str
    sex: Optional[str] = "Female"
    literacy_stratum: Optional[str] = "Secondary"
    preferred_language: Optional[str] = "en"
    is_primary: bool = True

class AssessmentCreate(BaseModel):
    patient_id: str
    caregiver_id: str
    assessment_date: str
    assessment_type: str  # T0, scheduled, event_triggered
    trigger_reason: Optional[str] = None
    battery_tier: str  # full, short
    created_by: str

@app.post("/patients", status_code=status.HTTP_201_CREATED)
def create_patient(payload: PatientCreate, db: Session = Depends(get_db)):
    patient_id = uuid.uuid4()
    patient = Patient(
        id=patient_id,
        external_mrn=payload.external_mrn,
        dob=datetime.datetime.strptime(payload.dob, "%Y-%m-%d").date(),
        sex=payload.sex,
        primary_diagnosis=payload.primary_diagnosis,
        cfs=payload.cfs if payload.cfs is not None else 3,
        disability_type=payload.disability_type or "other"
    )
    db.add(patient)
    db.commit()
    return {"id": str(patient_id), "external_mrn": payload.external_mrn, "dob": payload.dob, "sex": payload.sex}


@app.post("/patients/{id}/caresetup", status_code=status.HTTP_200_OK)
def save_care_setup(id: str, payload: CareSetupCreate, db: Session = Depends(get_db)):
    pat_uuid = uuid.UUID(id)
    patient = db.get(Patient, pat_uuid)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
        
    care_setup = db.query(CareSetup).filter_by(patient_id=pat_uuid).first()
    if not care_setup:
        care_setup = CareSetup(
            id=uuid.uuid4(),
            patient_id=pat_uuid,
            locale=payload.locale,
            infrastructure_tier=payload.infrastructure_tier,
            power_backup_status=payload.power_backup_status,
            water_reliability=payload.water_reliability,
            road_width_accessible=payload.road_width_accessible,
            telehealth_connectivity=payload.telehealth_connectivity,
            distance_to_hospital_km=payload.distance_to_hospital_km,
            active_medical_assets=payload.active_medical_assets
        )
        db.add(care_setup)
    else:
        care_setup.locale = payload.locale
        care_setup.infrastructure_tier = payload.infrastructure_tier
        care_setup.power_backup_status = payload.power_backup_status
        care_setup.water_reliability = payload.water_reliability
        care_setup.road_width_accessible = payload.road_width_accessible
        care_setup.telehealth_connectivity = payload.telehealth_connectivity
        care_setup.distance_to_hospital_km = payload.distance_to_hospital_km
        care_setup.active_medical_assets = payload.active_medical_assets
        
    db.commit()
    return {"status": "saved", "patient_id": id}

@app.get("/resources")
def get_educational_resources(db: Session = Depends(get_db)):
    resources = db.query(EducationalResource).all()
    return [{
        "id": str(r.id),
        "domain_code": r.domain_code,
        "title": r.title,
        "description": r.description,
        "language": r.language,
        "content_markdown": r.content_markdown,
        "difficulty_rung": r.difficulty_rung,
        "media_url": r.media_url
    } for r in resources]

@app.post("/caregivers/{id}/prescriptions", status_code=status.HTTP_201_CREATED)
def prescribe_resources(id: str, payload: PrescribeRequest, db: Session = Depends(get_db)):
    cg_uuid = uuid.UUID(id)
    caregiver = db.get(Caregiver, cg_uuid)
    if not caregiver:
        raise HTTPException(status_code=404, detail="Caregiver not found")
        
    created_prescriptions = []
    for r_id in payload.resource_ids:
        r_uuid = uuid.UUID(r_id)
        resource = db.get(EducationalResource, r_uuid)
        if not resource:
            raise HTTPException(status_code=400, detail=f"Educational resource {r_id} not found")
            
        # Check if already prescribed
        existing = db.query(CaregiverPrescription).filter_by(caregiver_id=cg_uuid, resource_id=r_uuid).first()
        if not existing:
            prescription = CaregiverPrescription(
                id=uuid.uuid4(),
                caregiver_id=cg_uuid,
                resource_id=r_uuid,
                status="prescribed"
            )
            db.add(prescription)
            created_prescriptions.append(str(prescription.id))
            
    db.commit()
    return {"status": "prescribed", "prescribed_ids": created_prescriptions}

@app.get("/caregivers/{id}/prescriptions")
def get_caregiver_prescriptions(id: str, db: Session = Depends(get_db)):
    cg_uuid = uuid.UUID(id)
    prescriptions = db.query(CaregiverPrescription).filter_by(caregiver_id=cg_uuid).all()
    
    return [{
        "id": str(p.id),
        "status": p.status,
        "prescribed_at": str(p.prescribed_at),
        "completed_at": str(p.completed_at) if p.completed_at else None,
        "resource": {
            "id": str(p.resource.id),
            "domain_code": p.resource.domain_code,
            "title": p.resource.title,
            "description": p.resource.description,
            "content_markdown": p.resource.content_markdown,
            "media_url": p.resource.media_url
        }
    } for p in prescriptions]

@app.post("/prescriptions/{id}/status")
def update_prescription_status(id: str, payload: PrescriptionStatusUpdate, db: Session = Depends(get_db)):
    p_uuid = uuid.UUID(id)
    prescription = db.get(CaregiverPrescription, p_uuid)
    if not prescription:
        raise HTTPException(status_code=404, detail="Prescription not found")
        
    prescription.status = payload.status
    if payload.status == "completed":
        prescription.completed_at = datetime.datetime.now(datetime.timezone.utc)
    else:
        prescription.completed_at = None
        
    db.commit()
    return {"status": prescription.status, "id": id}

@app.get("/patients/{id}/caresetup")

def get_care_setup(id: str, db: Session = Depends(get_db)):
    pat_uuid = uuid.UUID(id)
    care_setup = db.query(CareSetup).filter_by(patient_id=pat_uuid).first()
    if not care_setup:
        raise HTTPException(status_code=404, detail="Care setup not configured for Mr. Joshi")
        
    return {
        "locale": care_setup.locale,
        "infrastructure_tier": care_setup.infrastructure_tier,
        "power_backup_status": care_setup.power_backup_status,
        "water_reliability": care_setup.water_reliability,
        "road_width_accessible": care_setup.road_width_accessible,
        "telehealth_connectivity": care_setup.telehealth_connectivity,
        "distance_to_hospital_km": float(care_setup.distance_to_hospital_km),
        "active_medical_assets": care_setup.active_medical_assets
    }


@app.post("/patients/{id}/caregivers", status_code=status.HTTP_201_CREATED)
def create_caregiver(id: str, payload: CaregiverCreate, db: Session = Depends(get_db)):
    patient_uuid = uuid.UUID(id)
    patient = db.get(Patient, patient_uuid)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
        
    # Find or create patient household
    household = db.query(Household).filter_by(patient_id=patient_uuid).first()
    if not household:
        household = Household(
            id=uuid.uuid4(),
            patient_id=patient_uuid,
            locale="Pune"
        )
        db.add(household)
        db.commit()
        
    caregiver_id = uuid.uuid4()
    caregiver = Caregiver(
        id=caregiver_id,
        relationship=payload.relationship,
        sex=payload.sex,
        literacy_stratum=payload.literacy_stratum,
        preferred_language=payload.preferred_language
    )
    db.add(caregiver)
    
    membership = HouseholdMembership(
        id=uuid.uuid4(),
        household_id=household.id,
        caregiver_id=caregiver_id,
        role=payload.relationship,
        is_primary=payload.is_primary,
        substitutability=1.0
    )
    db.add(membership)
    db.commit()
    
    return {"id": str(caregiver_id), "patient_id": id, "relationship": payload.relationship, "is_primary": payload.is_primary}

@app.post("/assessments", status_code=status.HTTP_201_CREATED)
def create_assessment(payload: AssessmentCreate, db: Session = Depends(get_db)):
    pat_uuid = uuid.UUID(payload.patient_id)
    cg_uuid = uuid.UUID(payload.caregiver_id)
    patient = db.get(Patient, pat_uuid)
    caregiver = db.get(Caregiver, cg_uuid)
    if not patient or not caregiver:
        raise HTTPException(status_code=404, detail="Patient or Caregiver not found")
        
    # Get configuration versions
    cal_ver = db.query(CalibrationVersion).first()
    cat_cfg = db.query(CatConfigVersion).first()
    default_user = db.query(AppUser).first()
    
    if not cal_ver or not cat_cfg or not default_user:
        raise HTTPException(status_code=500, detail="Database config versions not seeded properly.")
        
    assessment_id = uuid.uuid4()
    assessment = Assessment(
        id=assessment_id,
        patient_id=pat_uuid,
        caregiver_id=cg_uuid,
        assessment_date=datetime.datetime.strptime(payload.assessment_date, "%Y-%m-%d").date(),
        assessment_type=payload.assessment_type,
        trigger_reason=payload.trigger_reason,
        calibration_version_id=cal_ver.id,
        cat_config_version_id=cat_cfg.id,
        created_by=default_user.id
    )
    db.add(assessment)
    db.commit()
    return {"id": str(assessment_id), **payload.dict()}

@app.post("/assessments/{id}/instruments")
def submit_instrument(id: str, payload: InstrumentSubmitRequest, db: Session = Depends(get_db)):
    ass_uuid = uuid.UUID(id)
    assessment = db.get(Assessment, ass_uuid)
    if not assessment:
        raise HTTPException(status_code=404, detail="Assessment not found")
        
    config = INSTRUMENTS.get(payload.instrument_code)
    if not config:
        raise HTTPException(status_code=400, detail=f"Instrument {payload.instrument_code} not registered")
        
    try:
        normalized_val = normalize(payload.raw_score, payload.instrument_code)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Normalization failed: {str(e)}")
        
    contribs = {}
    for dom, w in config["domains"].items():
        contribs[dom] = round(normalized_val * w, 2)
        
    result_id = uuid.uuid4()
    result = InstrumentResult(
        id=result_id,
        assessment_id=ass_uuid,
        instrument_code=payload.instrument_code,
        raw_items=payload.raw_items,
        raw_score=payload.raw_score,
        normalized_score=normalized_val,
        domain_contributions=contribs
    )
    db.add(result)
    db.commit()
    
    return {
        "id": str(result_id),
        "assessment_id": id,
        "instrument_code": payload.instrument_code,
        "normalized_score": normalized_val,
        "domain_contributions": contribs
    }

@app.post("/assessments/{id}/compute", response_model=ComputeGapResponse)
def compute_assessment_gaps(id: str, db: Session = Depends(get_db)):
    ass_uuid = uuid.UUID(id)
    assessment = db.get(Assessment, ass_uuid)
    if not assessment:
        raise HTTPException(status_code=404, detail="Assessment not found")
        
    # 1. Fetch raw CTT results
    results = db.query(InstrumentResult).filter_by(assessment_id=ass_uuid).all()
    raw_results = {r.instrument_code: float(r.raw_score) for r in results}
    
    # Check if there is any PHQ2 score submitted
    phq2_res = db.query(InstrumentResult).filter_by(assessment_id=ass_uuid, instrument_code="PHQ2").first()
    phq2_score = float(phq2_res.raw_score) if phq2_res else None
    
    # 2. Fetch historical gaps for carry-forward
    historical_gaps = {}
    prev_assessments = db.query(Assessment).filter(
        Assessment.patient_id == assessment.patient_id,
        Assessment.id != ass_uuid,
        Assessment.assessment_date < assessment.assessment_date
    ).order_by(Assessment.assessment_date.desc()).all()
    
    if prev_assessments:
        last_ass = prev_assessments[0]
        hist_gaps_rows = db.query(DomainGap).filter_by(assessment_id=last_ass.id).all()
        for hg in hist_gaps_rows:
            historical_gaps[hg.domain_code] = {
                "demand": float(hg.demand_theta),
                "capacity": float(hg.capacity_theta),
                "gap": float(hg.gap),
                "zone": hg.zone
            }
            
    # Load patient Clinical Frailty Scale (CFS)
    cfs_score = assessment.patient.cfs if (assessment.patient and assessment.patient.cfs is not None) else 3
    
    # Load patient Care Setup
    care_setup = db.query(CareSetup).filter_by(patient_id=assessment.patient_id).first()
    care_setup_dict = None
    if care_setup:
        care_setup_dict = {
            "locale": care_setup.locale,
            "infrastructure_tier": care_setup.infrastructure_tier
        }
        
    # Instantiate CTTEngine
    from app.core.clinical.engine import CTTEngine, ENGINE_VERSION, WEIGHTS_VERSION, NORM_VERSION
    engine = CTTEngine()
    
    try:
        computation = engine.score(raw_results, cfs_score=cfs_score, phq2_score=phq2_score, historical_gaps=historical_gaps, care_setup=care_setup_dict)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring computation failed: {str(e)}")

        
    # Delete existing domain gaps and write new ones
    db.query(DomainGap).filter_by(assessment_id=ass_uuid).delete()
    for dom in computation["domains"]:
        dg = DomainGap(
            id=uuid.uuid4(),
            assessment_id=ass_uuid,
            domain_code=dom["key"],
            is_two_dimensional=dom["is_two_dimensional"],
            demand_theta=dom["demand"],
            capacity_theta=dom["capacity"],
            gap=dom["gap"],
            se_gap=0.0,
            zone=dom["zone"],
            red_flag=(dom["zone"] == "red"),
            stale=dom["stale"]
        )
        db.add(dg)
        
    # Get seeded version keys
    weights_ver = db.query(DomainWeightsVersion).first()
    engine_ver = db.query(EngineVersion).first()
    
    # Clean up and insert GapResult
    db.query(GapResult).filter_by(assessment_id=ass_uuid).delete()
    
    gap_result = GapResult(
        id=uuid.uuid4(),
        assessment_id=ass_uuid,
        overall_gap_index=computation["overall_gap_index"],
        zone=computation["zone"],
        red_domains=computation["red_domains"],
        weights_version_id=weights_ver.id if weights_ver else None,
        engine_version_id=engine_ver.id if engine_ver else ENGINE_VERSION,
        norm_version=NORM_VERSION
    )
    db.add(gap_result)
    
    # Insert recommendations for red flagged domains
    db.query(InterventionRecommendation).filter_by(assessment_id=ass_uuid).delete()
    for dom in computation["domains"]:
        if dom["zone"] == "red":
            recom = InterventionRecommendation(
                id=uuid.uuid4(),
                assessment_id=ass_uuid,
                domain_code=dom["key"],
                recommended_action=f"Trigger ASHA check-in for {dom['key'].replace('_', ' ')} domain intervention.",
                status="proposed"
            )
            db.add(recom)
            
    db.commit()
    
    # Build exact compute contract response payload
    response_payload = {
        "assessment_date": str(assessment.assessment_date),
        "overall_gap_index": computation["overall_gap_index"],
        "zone": computation["zone"],
        "delta": None,
        "domains": computation["domains"],
        "red_domains": computation["red_domains"],
        "engine_version": ENGINE_VERSION,
        "weights_version": WEIGHTS_VERSION,
        "norm_version": NORM_VERSION
    }
    
    # Add trajectory delta if history exists
    if prev_assessments:
        prev_ass = prev_assessments[0]
        prev_gap = db.query(GapResult).filter_by(assessment_id=prev_ass.id).first()
        if prev_gap:
            val_diff = round(computation["overall_gap_index"] - float(prev_gap.overall_gap_index), 2)
            direction = "stable"
            if val_diff > 3.0:
                direction = "widening"
            elif val_diff < -3.0:
                direction = "closing"
            response_payload["delta"] = {
                "value": val_diff,
                "direction": direction
            }
            
    return response_payload

@app.get("/assessments/{id}/gap", response_model=ComputeGapResponse)
def get_assessment_gap(id: str, db: Session = Depends(get_db)):
    ass_uuid = uuid.UUID(id)
    assessment = db.get(Assessment, ass_uuid)
    if not assessment:
        raise HTTPException(status_code=404, detail="Assessment not found")
        
    gap = db.query(GapResult).filter_by(assessment_id=ass_uuid).first()
    if not gap:
        return compute_assessment_gaps(id, db=db)
        
    gaps_rows = db.query(DomainGap).filter_by(assessment_id=ass_uuid).all()
    domains_list = [{
        "key": g.domain_code,
        "demand": float(g.demand_theta),
        "capacity": float(g.capacity_theta),
        "gap": float(g.gap),
        "zone": g.zone,
        "is_two_dimensional": g.is_two_dimensional,
        "stale": g.stale
    } for g in gaps_rows]
    
    from app.core.clinical.engine import ENGINE_VERSION, WEIGHTS_VERSION, NORM_VERSION
    response_payload = {
        "assessment_date": str(assessment.assessment_date),
        "overall_gap_index": float(gap.overall_gap_index),
        "zone": gap.zone,
        "delta": None,
        "domains": domains_list,
        "red_domains": gap.red_domains,
        "engine_version": gap.engine_version_id,
        "weights_version": WEIGHTS_VERSION,
        "norm_version": gap.norm_version
    }
    
    # Trajectory delta check
    prev_assessments = db.query(Assessment).filter(
        Assessment.patient_id == assessment.patient_id,
        Assessment.id != ass_uuid,
        Assessment.assessment_date < assessment.assessment_date
    ).order_by(Assessment.assessment_date.desc()).all()
    if prev_assessments:
        prev_ass = prev_assessments[0]
        prev_gap = db.query(GapResult).filter_by(assessment_id=prev_ass.id).first()
        if prev_gap:
            val_diff = round(float(gap.overall_gap_index) - float(prev_gap.overall_gap_index), 2)
            direction = "stable"
            if val_diff > 3.0:
                direction = "widening"
            elif val_diff < -3.0:
                direction = "closing"
            response_payload["delta"] = {
                "value": val_diff,
                "direction": direction
            }
            
    return response_payload

@app.post("/assessments/{id}/context-fit")
def compute_context_fit(id: str, payload: ContextFitRequest, db: Session = Depends(get_db)):
    """
    Care-Context Fit Model (CCFM) endpoint.

    Matches the patient's per-domain demand (comorbidity + functional acuity,
    already loaded via the CTT frailty multiplier) against the *caregiver team's*
    aggregated capability, conditioned on the care setting (acuity level x
    geography). Returns the setting-adjusted fit, escalation risk, and — when
    requested — the safe home-care ceiling across the full acuity ladder.
    """
    ass_uuid = uuid.UUID(id)
    assessment = db.get(Assessment, ass_uuid)
    if not assessment:
        raise HTTPException(status_code=404, detail="Assessment not found")

    # 1. Derive patient demand and the assessed caregiver's capacity by scoring
    #    the assessment's submitted instruments through the CTT engine.
    results = db.query(InstrumentResult).filter_by(assessment_id=ass_uuid).all()
    raw_results = {r.instrument_code: float(r.raw_score) for r in results}
    phq2_res = db.query(InstrumentResult).filter_by(assessment_id=ass_uuid, instrument_code="PHQ2").first()
    phq2_score = float(phq2_res.raw_score) if phq2_res else None
    cfs_score = assessment.patient.cfs if (assessment.patient and assessment.patient.cfs is not None) else 3

    # Load patient Care Setup
    care_setup = db.query(CareSetup).filter_by(patient_id=assessment.patient_id).first()
    care_setup_dict = None

    if care_setup:
        care_setup_dict = {
            "locale": care_setup.locale,
            "infrastructure_tier": care_setup.infrastructure_tier
        }
        
    from app.core.clinical.engine import CTTEngine
    engine = CTTEngine()
    try:
        computation = engine.score(raw_results, cfs_score=cfs_score, phq2_score=phq2_score, care_setup=care_setup_dict)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring computation failed: {str(e)}")

    demand = {d["key"]: d["demand"] for d in computation["domains"]}
    assessed_capacity = {d["key"]: d["capacity"] for d in computation["domains"]}

    # 2. Assemble the caregiver team.
    team = []
    if payload.include_assessed_caregiver:
        team.append({
            "label": "assessed_primary",
            "availability": payload.assessed_caregiver_availability,
            "capacity": assessed_capacity,
        })
    for member in payload.additional_team_members:
        team.append({
            "label": member.label,
            "availability": member.availability,
            "capacity": {d: float(member.capacity.get(d, 0.0)) for d in CCFM_DOMAINS},
        })

    if not team:
        raise HTTPException(
            status_code=400,
            detail="No caregivers in team: enable include_assessed_caregiver or supply additional_team_members."
        )

    # 3. Score fit for the requested setting.
    try:
        fit = score_fit(demand, team, payload.acuity_level, payload.geography)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    response = {
        "assessment_id": id,
        "assessment_date": str(assessment.assessment_date),
        "patient_demand": {k: round(v, 2) for k, v in demand.items()},
        "requested_fit": fit,
    }

    # 4. Optionally walk the full acuity ladder for the recommender.
    if payload.evaluate_ladder:
        response["ladder"] = evaluate_ladder(demand, team, payload.geography)

    return response


@app.get("/config/settings")
def get_settings_config():
    """Expose the CCFM care-context registry (acuity ladder + geography)."""
    from app.core.clinical.settings import ACUITY_LADDER, GEOGRAPHY, CCFM_VERSION, SETTINGS_VERSION
    return {
        "acuity_ladder": ACUITY_LADDER,
        "geography": GEOGRAPHY,
        "domains": CCFM_DOMAINS,
        "ccfm_version": CCFM_VERSION,
        "settings_version": SETTINGS_VERSION,
    }


@app.get("/patients/{id}/trajectory")
def get_patient_trajectory(id: str, db: Session = Depends(get_db)):
    patient_uuid = uuid.UUID(id)
    assessments = db.query(Assessment).filter_by(patient_id=patient_uuid).order_by(Assessment.assessment_date.asc()).all()
    
    from app.core.clinical.engine import ENGINE_VERSION, WEIGHTS_VERSION, NORM_VERSION
    trajectory = []
    for idx, ass in enumerate(assessments):
        gap_res = db.query(GapResult).filter_by(assessment_id=ass.id).first()
        if not gap_res:
            continue
            
        gaps = db.query(DomainGap).filter_by(assessment_id=ass.id).all()
        domain_gaps_map = {g.domain_code: float(g.gap) for g in gaps}
        
        # Populate CTT fallbacks if empty
        results = db.query(InstrumentResult).filter_by(assessment_id=ass.id).all()
        raw_results = {r.instrument_code: float(r.raw_score) for r in results}
        
        # Load patient Care Setup
        care_setup = db.query(CareSetup).filter_by(patient_id=ass.patient_id).first()
        care_setup_dict = None
        if care_setup:
            care_setup_dict = {
                "locale": care_setup.locale,
                "infrastructure_tier": care_setup.infrastructure_tier
            }
            
        cfs_score = ass.patient.cfs if (ass.patient and ass.patient.cfs is not None) else 3
        phq2_res = db.query(InstrumentResult).filter_by(assessment_id=ass.id, instrument_code="PHQ2").first()
        phq2_score = float(phq2_res.raw_score) if phq2_res else None

        from app.core.clinical.engine import CTTEngine
        engine = CTTEngine()
        computation = engine.score(raw_results, cfs_score=cfs_score, phq2_score=phq2_score, care_setup=care_setup_dict)

        overall_demand = sum(d["demand"] for d in computation["domains"]) / len(computation["domains"])
        overall_capacity = sum(d["capacity"] for d in computation["domains"]) / len(computation["domains"])

        for dom in computation["domains"]:
            if dom["key"] not in domain_gaps_map:
                domain_gaps_map[dom["key"]] = dom["gap"]

        entry = {
            "assessment_id": str(ass.id),
            "assessment_date": str(ass.assessment_date),
            "assessment_type": ass.assessment_type,
            "trigger_reason": ass.trigger_reason,
            "battery_tier": "full",
            "overall_gap_index": float(gap_res.overall_gap_index),
            "overall_demand": round(overall_demand, 1),
            "overall_capacity": round(overall_capacity, 1),
            "zone": gap_res.zone,
            "red_domains": gap_res.red_domains,
            "domain_gaps": domain_gaps_map,
            "engine_version": gap_res.engine_version_id,
            "weights_version": WEIGHTS_VERSION,
            "norm_version": gap_res.norm_version,
            "delta": None
        }
        
        if idx > 0:
            prev_overall = trajectory[-1]["overall_gap_index"]
            val_diff = round(entry["overall_gap_index"] - prev_overall, 2)
            direction = "stable"
            if val_diff > 3.0:
                direction = "widening"
            elif val_diff < -3.0:
                direction = "closing"
                
            entry["delta"] = {
                "value": val_diff,
                "direction": direction
            }
            
        trajectory.append(entry)
        
    return trajectory


@app.get("/patients/{id}/burnout-forecast")
def get_burnout_forecast(id: str, db: Session = Depends(get_db)):
    # 1. Fetch patient trajectory
    trajectory_data = get_patient_trajectory(id, db)
    
    # 2. Extract trajectory points
    points = []
    for entry in trajectory_data:
        points.append({
            "date": entry["assessment_date"],
            "score": entry["overall_gap_index"]
        })
        
    # 3. Get primary caregiver capacity from the latest assessment, default to 50.0
    caregiver_capacity = 50.0
    if trajectory_data:
        caregiver_capacity = trajectory_data[-1].get("overall_capacity", 50.0)
        
    # 4. Predict risk using Cox model
    from app.core.clinical.forecasting import predict_breakdown_risk
    forecast = predict_breakdown_risk(points, caregiver_capacity=caregiver_capacity)
    return forecast


@app.get("/config/weights")
def get_weights_config(db: Session = Depends(get_db)):
    weights_ver = db.query(DomainWeightsVersion).first()
    return {
        "domain_weights": weights_ver.weights if weights_ver else DEFAULT_DOMAIN_WEIGHTS,
        "engine_version": ENGINE_VERSION,
        "weights_version": WEIGHTS_VERSION
    }

# ==========================================
# 4. Phase 1 Adaptive CAT Endpoint
# ==========================================

@app.post("/assessments/{id}/cat-step", response_model=CatStepResponse)
def execute_cat_step(id: str, payload: CatStepRequest, db: Session = Depends(get_db)):
    ass_uuid = uuid.UUID(id)
    assessment = db.get(Assessment, ass_uuid)
    if not assessment:
        raise HTTPException(status_code=404, detail="Assessment not found")
        
    # 1. Fetch available items for this domain
    domain_items = db.query(Item).filter_by(domain_code=payload.domain, active=True).all()
    if not domain_items:
        raise HTTPException(status_code=400, detail=f"Domain '{payload.domain}' is not registered or has no active items.")
        
    # Gather item mappings
    item_params = {}
    item_by_id = {}
    for itm in domain_items:
        p = db.query(ItemParameter).filter_by(item_id=itm.id, calibration_version_id=assessment.calibration_version_id).first()
        if p:
            item_params[str(itm.id)] = {
                "difficulty": float(itm.task_rung),
                "thresholds": [float(x) for x in p.thresholds],
                "side": itm.side
            }
        item_by_id[str(itm.id)] = itm

    # 2. Store response if provided
    if payload.item_id and payload.response_score is not None:
        # Convert client string (e.g. adl_feeding_demand) to UUID
        item_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, payload.item_id)
        target_item = db.get(Item, item_uuid)
        
        if not target_item or str(target_item.id) not in item_params:
            raise HTTPException(status_code=400, detail=f"Item '{payload.item_id}' not found in parameters version.")
            
        # Find or create CatSession
        session = db.query(CatSession).filter_by(
            assessment_id=ass_uuid,
            domain_code=payload.domain,
            side=target_item.side
        ).first()
        
        if not session:
            session = CatSession(
                id=uuid.uuid4(),
                assessment_id=ass_uuid,
                domain_code=payload.domain,
                side=target_item.side,
                final_theta=0.0,
                final_se=1.0,
                n_items=0,
                stopped_reason="measuring"
            )
            db.add(session)
            db.commit()
            
        # Check sequence
        admin_count = db.query(ItemAdministration).filter_by(cat_session_id=session.id).count()
        
        # Pull all existing responses for EAP
        admins = db.query(ItemAdministration).filter_by(cat_session_id=session.id).all()
        responses = {str(a.item_id): a.response_category for a in admins}
        responses[str(target_item.id)] = payload.response_score
        
        theta_after, se_after = estimate_theta_eap(responses, item_params)
        
        # Calculate Fisher Info at admin
        info_val = item_fisher_information(theta_after, item_params[str(target_item.id)]["difficulty"], item_params[str(target_item.id)]["thresholds"])
        
        admin_rec = ItemAdministration(
            id=uuid.uuid4(),
            cat_session_id=session.id,
            item_id=target_item.id,
            sequence=admin_count + 1,
            response_raw=str(payload.response_score),
            response_category=payload.response_score,
            info_at_admin=info_val,
            theta_after=theta_after,
            se_after=se_after
        )
        db.add(admin_rec)
        
        # Write to theta_estimate trace
        theta_est = db.query(ThetaEstimate).filter_by(assessment_id=ass_uuid, domain_code=payload.domain, side=target_item.side).first()
        if not theta_est:
            theta_est = ThetaEstimate(
                id=uuid.uuid4(),
                assessment_id=ass_uuid,
                domain_code=payload.domain,
                side=target_item.side,
                theta=theta_after,
                se=se_after,
                calibration_version_id=assessment.calibration_version_id
            )
            db.add(theta_est)
        else:
            theta_est.theta = theta_after
            theta_est.se = se_after
            
        session.final_theta = theta_after
        session.final_se = se_after
        session.n_items = len(responses)
        db.commit()

    # 3. Pull total answers on both sides to compute next steps and gap
    sessions = db.query(CatSession).filter_by(assessment_id=ass_uuid, domain_code=payload.domain).all()
    
    theta_demand, se_demand = 0.0, 1.0
    theta_capacity, se_capacity = 0.0, 1.0
    count_demand = 0
    count_capacity = 0
    
    administered_ids = []
    for s in sessions:
        if s.side == "demand":
            theta_demand = float(s.final_theta)
            se_demand = float(s.final_se)
            count_demand = s.n_items
        else:
            theta_capacity = float(s.final_theta)
            se_capacity = float(s.final_se)
            count_capacity = s.n_items
            
        # Get admin item IDs
        admins = db.query(ItemAdministration).filter_by(cat_session_id=s.id).all()
        administered_ids.extend([str(a.item_id) for a in admins])
        
    se_gap = math.sqrt(se_demand**2 + se_capacity**2)
    gap = round(theta_demand - theta_capacity, 3)
    
    # 4. Check targets
    target_se = 0.32 if payload.domain in ["safety", "medical"] else 0.45
    has_floor = (count_demand >= 3) and (count_capacity >= 3)
    is_capped = (count_demand >= 8) or (count_capacity >= 8)
    precision_met = (se_gap <= target_se)
    
    # Determine next side based on constraints
    if count_demand < 3:
        side_filter = "demand"
        target_theta = theta_demand
    elif count_capacity < 3:
        side_filter = "capacity"
        target_theta = theta_capacity
    else:
        side_filter = "demand" if se_demand > se_capacity else "capacity"
        target_theta = theta_demand if side_filter == "demand" else theta_capacity
        
    next_item_id = select_next_item(target_theta, administered_ids, item_params, side_filter=side_filter)
    if not next_item_id:
        next_item_id = select_next_item(target_theta, administered_ids, item_params)

    # 5. Evaluate stopping condition
    if (precision_met and has_floor) or is_capped or not next_item_id:
        # Mark sessions complete
        for s in sessions:
            s.stopped_reason = "se_met" if precision_met else "cap_hit" if is_capped else "exhausted"
            s.reduced_precision_flag = not precision_met
            
        # Insert domain gap
        db.query(DomainGap).filter_by(assessment_id=ass_uuid, domain_code=payload.domain).delete()
        dom_gap = DomainGap(
            id=uuid.uuid4(),
            assessment_id=ass_uuid,
            domain_code=payload.domain,
            demand_theta=theta_demand,
            capacity_theta=theta_capacity,
            gap=gap,
            se_gap=se_gap,
            zone="red" if gap > 1.0 else "amber" if gap > 0.0 else "green",
            red_flag=(gap > 1.0)
        )
        db.add(dom_gap)
        db.commit()
        
        return {
            "status": "complete",
            "next_item_id": None,
            "theta_demand": theta_demand,
            "theta_capacity": theta_capacity,
            "gap": gap,
            "se_gap": round(se_gap, 3),
            "reduced_precision": not precision_met,
            "administered_count": {"demand": count_demand, "capacity": count_capacity}
        }
        
    # Translate next item UUID to clinical key
    client_key = ITEM_KEY_BY_UUID.get(uuid.UUID(next_item_id)) or next_item_id
    
    return {
        "status": "measuring",
        "next_item_id": client_key,
        "theta_demand": theta_demand,
        "theta_capacity": theta_capacity,
        "gap": gap,
        "se_gap": round(se_gap, 3),
        "reduced_precision": False,
        "administered_count": {"demand": count_demand, "capacity": count_capacity}
    }


@app.post("/caregroups", status_code=status.HTTP_201_CREATED)
def create_care_group(payload: CareGroupCreate, db: Session = Depends(get_db)):
    group_id = uuid.uuid4()
    group = CareGroup(
        id=group_id,
        name=payload.name,
        description=payload.description
    )
    db.add(group)
    
    # Add initial members
    for user_str in payload.member_ids:
        user_uuid = uuid.UUID(user_str)
        user = db.get(AppUser, user_uuid)
        if user:
            mem = CareGroupMembership(
                id=uuid.uuid4(),
                group_id=group_id,
                user_id=user_uuid,
                role="admin"
            )
            db.add(mem)
            
    db.commit()
    return {"id": str(group_id), "name": payload.name, "description": payload.description}

@app.post("/caregroups/{id}/members")
def add_care_group_member(id: str, payload: AddMemberRequest, db: Session = Depends(get_db)):
    group_uuid = uuid.UUID(id)
    user_uuid = uuid.UUID(payload.user_id)
    
    group = db.get(CareGroup, group_uuid)
    user = db.get(AppUser, user_uuid)
    if not group or not user:
        raise HTTPException(status_code=404, detail="Group or User not found")
        
    existing = db.query(CareGroupMembership).filter_by(group_id=group_uuid, user_id=user_uuid).first()
    if existing:
        return {"status": "already_member", "group_id": id, "user_id": payload.user_id}
        
    mem = CareGroupMembership(
        id=uuid.uuid4(),
        group_id=group_uuid,
        user_id=user_uuid,
        role=payload.role or "member"
    )
    db.add(mem)
    db.commit()
    return {"status": "added", "group_id": id, "user_id": payload.user_id}

@app.get("/caregroups/{id}/posts")
def get_care_group_posts(id: str, db: Session = Depends(get_db)):
    group_uuid = uuid.UUID(id)
    group = db.get(CareGroup, group_uuid)
    if not group:
        raise HTTPException(status_code=404, detail="Caregroup not found")
        
    posts = db.query(CareGroupPost).filter_by(group_id=group_uuid).order_by(CareGroupPost.created_at.asc()).all()
    return [{
        "id": str(p.id),
        "author_id": str(p.author_id),
        "author_name": p.author.name if p.author else "Unknown User",
        "content": p.content,
        "created_at": str(p.created_at)
    } for p in posts]

@app.post("/caregroups/{id}/posts", status_code=status.HTTP_201_CREATED)
def post_care_group_message(id: str, payload: PostMessageRequest, db: Session = Depends(get_db)):
    group_uuid = uuid.UUID(id)
    author_uuid = uuid.UUID(payload.author_id)
    
    group = db.get(CareGroup, group_uuid)
    author = db.get(AppUser, author_uuid)
    if not group or not author:
        raise HTTPException(status_code=404, detail="Group or Author not found")
        
    is_member = db.query(CareGroupMembership).filter_by(group_id=group_uuid, user_id=author_uuid).first()
    if not is_member:
        raise HTTPException(status_code=403, detail="User is not a member of this caregroup")
        
    post = CareGroupPost(
        id=uuid.uuid4(),
        group_id=group_uuid,
        author_id=author_uuid,
        content=payload.content
    )
    db.add(post)
    db.commit()
    return {
        "id": str(post.id),
        "author_name": author.name,
        "content": post.content,
        "created_at": str(post.created_at)
    }

@app.get("/patients/{id}/agegroup")
def get_patient_age_group(id: str, db: Session = Depends(get_db)):
    pat_uuid = uuid.UUID(id)
    patient = db.get(Patient, pat_uuid)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
        
    today = datetime.date.today()
    dob = patient.dob
    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
    
    if age < 18:
        group = "child"
    elif age <= 69:
        group = "adult"
    else:
        group = "older_adult"
        
    return {
        "id": id,
        "dob": str(dob),
        "age": age,
        "age_group": group,
        "disability_type": patient.disability_type
    }

class SymptomQueryRequest(BaseModel):
    query: str

class SymptomQueryResponse(BaseModel):
    triage_advice: str
    confidence: str

@app.post("/symptom-checker", response_model=SymptomQueryResponse)
def check_symptoms(payload: SymptomQueryRequest):
    from app.services.symptom_checker import query_symptom
    result = query_symptom(payload.query)
    return result
