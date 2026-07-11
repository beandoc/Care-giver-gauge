import pytest
import uuid
import datetime
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.core.models import (
    Base,
    Domain,
    Item,
    ItemTranslation,
    CalibrationVersion,
    ItemParameter,
    CatConfigVersion,
    DomainWeightsVersion,
    EngineVersion,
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
    OutcomeEvent,
    AppUser,
    AuditLog
)

@pytest.fixture
def db_session():
    # Set up in-memory database for dialect agnostic testing
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    
    session.close()
    Base.metadata.drop_all(engine)

def test_database_schema_lifecycle(db_session):
    # 1. Config & Measurement Context Setup
    p_domain = Domain(code="physical", name="Physical & ADLs", is_two_dimensional=False)
    m_domain = Domain(code="medical", name="Medical Tasks", is_two_dimensional=False)
    db_session.add_all([p_domain, m_domain])
    db_session.commit()

    item_id = uuid.uuid4()
    p_item = Item(
        id=item_id,
        domain_code="physical",
        side="demand",
        task_rung=1,
        is_anchor=False,
        n_categories=4,
        active=True
    )
    db_session.add(p_item)
    db_session.commit()

    translation = ItemTranslation(
        id=uuid.uuid4(),
        item_id=item_id,
        language="en",
        stem="Does patient need help feeding?",
        category_labels=["Independent", "Minimal Help", "Substantial Help", "Dependent"]
    )
    db_session.add(translation)
    db_session.commit()

    cal_ver_id = uuid.uuid4()
    cal_ver = CalibrationVersion(
        id=cal_ver_id,
        label="Pune Calibration Baseline v1.3",
        model="PCM",
        fitted_on=datetime.date(2026, 7, 10),
        sample_n=320,
        notes="Fitted using mirt"
    )
    db_session.add(cal_ver)
    db_session.commit()

    item_param = ItemParameter(
        id=uuid.uuid4(),
        item_id=item_id,
        calibration_version_id=cal_ver_id,
        thresholds=[-0.5, 0.0, 0.5],
        discrimination=1.0,
        infit=0.98,
        outfit=1.02
    )
    db_session.add(item_param)
    db_session.commit()

    cat_config_id = uuid.uuid4()
    cat_config = CatConfigVersion(
        id=cat_config_id,
        label="MFI 3-8 CAT Config",
        selection_method="MFI",
        estimation="EAP",
        se_target={"medical": 0.32, "default": 0.45},
        min_items_per_side=3,
        max_items_per_side=8
    )
    db_session.add(cat_config)
    db_session.commit()

    weights_id = uuid.uuid4()
    weights_ver = DomainWeightsVersion(
        id=weights_id,
        label="Geriatric Weights v2",
        weights={"physical": 0.2, "medical": 0.2, "safety": 0.2, "cognitive_behavioral": 0.2, "psychosocial": 0.1, "resource": 0.1},
        derivation="expert"
    )
    db_session.add(weights_ver)
    db_session.commit()

    eng_ver = EngineVersion(
        id="v1.3.0",
        semver="1.3.0",
        notes="FastAPI Engine Release"
    )
    db_session.add(eng_ver)
    db_session.commit()

    # 2. Clinical Subjects Context Setup
    pat_id = uuid.uuid4()
    patient = Patient(
        id=pat_id,
        external_mrn="MRN-101",
        dob=datetime.date(1952, 5, 20),
        sex="Male",
        primary_diagnosis="Stroke recovery",
        cfs=5
    )
    db_session.add(patient)
    db_session.commit()

    cg_id = uuid.uuid4()
    caregiver = Caregiver(
        id=cg_id,
        relationship="Daughter-in-law",
        sex="Female",
        literacy_stratum="Secondary",
        preferred_language="mr"
    )
    db_session.add(caregiver)
    db_session.commit()

    h_id = uuid.uuid4()
    household = Household(id=h_id, patient_id=pat_id, locale="Pune Rural")
    db_session.add(household)
    db_session.commit()

    membership = HouseholdMembership(
        id=uuid.uuid4(),
        household_id=h_id,
        caregiver_id=cg_id,
        role="Primary Caregiver",
        is_primary=True,
        substitutability=0.8
    )
    db_session.add(membership)
    db_session.commit()

    user_id = uuid.uuid4()
    user = AppUser(id=user_id, name="Dr. Joshi", role="clinician")
    db_session.add(user)
    db_session.commit()

    # 3. Assessment & Measurement Context Setup
    ass_id = uuid.uuid4()
    assessment = Assessment(
        id=ass_id,
        patient_id=pat_id,
        caregiver_id=cg_id,
        assessment_date=datetime.date(2026, 7, 11),
        assessment_type="scheduled",
        calibration_version_id=cal_ver_id,
        cat_config_version_id=cat_config_id,
        created_by=user_id
    )
    db_session.add(assessment)
    db_session.commit()

    session_id = uuid.uuid4()
    cat_sess = CatSession(
        id=session_id,
        assessment_id=ass_id,
        domain_code="physical",
        side="demand",
        final_theta=0.85,
        final_se=0.28,
        n_items=4,
        stopped_reason="se_met",
        reduced_precision_flag=False
    )
    db_session.add(cat_sess)
    db_session.commit()

    item_admin = ItemAdministration(
        id=uuid.uuid4(),
        cat_session_id=session_id,
        item_id=item_id,
        sequence=1,
        response_raw="Needs help",
        response_category=2,
        info_at_admin=0.35,
        theta_after=0.85,
        se_after=0.28
    )
    db_session.add(item_admin)
    db_session.commit()

    # 4. Derived Results Context Setup
    theta_est = ThetaEstimate(
        id=uuid.uuid4(),
        assessment_id=ass_id,
        domain_code="physical",
        side="demand",
        theta=0.85,
        se=0.28,
        calibration_version_id=cal_ver_id
    )
    db_session.add(theta_est)
    db_session.commit()

    dom_gap = DomainGap(
        id=uuid.uuid4(),
        assessment_id=ass_id,
        domain_code="physical",
        demand_theta=0.85,
        capacity_theta=-0.25,
        gap=1.10,
        se_gap=0.35,
        zone="red",
        red_flag=True
    )
    db_session.add(dom_gap)
    db_session.commit()

    gap_res = GapResult(
        id=uuid.uuid4(),
        assessment_id=ass_id,
        overall_gap_index=22.5,
        zone="red",
        red_domains=["physical"],
        weights_version_id=weights_id,
        engine_version_id="v1.3.0",
        norm_version="1.0.0"
    )
    db_session.add(gap_res)

    db_session.commit()

    recom = InterventionRecommendation(
        id=uuid.uuid4(),
        assessment_id=ass_id,
        domain_code="physical",
        recommended_action="Physiotherapist home visit",
        status="proposed"
    )
    db_session.add(recom)
    db_session.commit()

    # 5. Outcomes & Audit Logging Setup
    outcome = OutcomeEvent(
        id=uuid.uuid4(),
        patient_id=pat_id,
        event_type="unplanned_admission",
        event_date=datetime.date(2026, 8, 1),
        source="discharge_summary"
    )
    db_session.add(outcome)
    db_session.commit()

    audit = AuditLog(
        id=uuid.uuid4(),
        user_id=user_id,
        entity="assessment",
        entity_id=ass_id,
        action="create",
        diff={"type": "scheduled"}
    )
    db_session.add(audit)
    db_session.commit()

    # --- VERIFICATION CHECKS ---
    
    # Query check
    pat_query = db_session.query(Patient).filter_by(external_mrn="MRN-101").first()
    assert pat_query is not None
    assert pat_query.cfs == 5
    assert len(pat_query.assessments) == 1
    
    # Custom NumericArray deserialization check on SQLite
    param_query = db_session.query(ItemParameter).first()
    assert isinstance(param_query.thresholds, list)
    assert len(param_query.thresholds) == 3
    assert param_query.thresholds[0] == -0.5

    # Verification of Cascade Deletion (assessment deletion cascades to derived tables)
    db_session.delete(assessment)
    db_session.commit()

    # Verify gap_result and cat_session deleted
    gap_count = db_session.query(GapResult).filter_by(assessment_id=ass_id).count()
    session_count = db_session.query(CatSession).filter_by(assessment_id=ass_id).count()
    assert gap_count == 0
    assert session_count == 0
