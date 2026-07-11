import json
from sqlalchemy import (
    Column,
    String,
    Integer,
    Boolean,
    Date,
    DateTime,
    Numeric,
    ForeignKey,
    JSON,
    Uuid,
    func,
    Index
)
from sqlalchemy.orm import declarative_base, relationship as orm_relationship
from sqlalchemy.types import TypeDecorator

Base = declarative_base()

class NumericArray(TypeDecorator):
    """
    SQLAlchemy TypeDecorator for Numeric arrays.
    Compiles to PostgreSQL ARRAY(Numeric), and fallback to text-based JSON on SQLite.
    """
    impl = String
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            from sqlalchemy.dialects.postgresql import ARRAY
            return dialect.type_descriptor(ARRAY(Numeric))
        return dialect.type_descriptor(String())

    def process_bind_param(self, value, dialect):
        if dialect.name == "postgresql":
            return value
        if value is None:
            return None
        return json.dumps([float(x) for x in value])

    def process_result_value(self, value, dialect):
        if dialect.name == "postgresql":
            return value
        if value is None:
            return []
        if isinstance(value, str):
            try:
                return json.loads(value)
            except Exception:
                return []
        return value


# ==========================================
# 1. Config & Measurement Context
# ==========================================

class Domain(Base):
    __tablename__ = "domain"
    
    code = Column(String, primary_key=True)  # physical, medical, safety, cognitive_behavioral, psychosocial, resource
    name = Column(String, nullable=False)
    is_two_dimensional = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    items = orm_relationship("Item", back_populates="domain")
    cat_sessions = orm_relationship("CatSession", back_populates="domain")
    theta_estimates = orm_relationship("ThetaEstimate", back_populates="domain")
    domain_gaps = orm_relationship("DomainGap", back_populates="domain")
    interventions = orm_relationship("InterventionRecommendation", back_populates="domain")


class Item(Base):
    __tablename__ = "item"
    
    id = Column(Uuid, primary_key=True)
    domain_code = Column(String, ForeignKey("domain.code"), nullable=False)
    side = Column(String, nullable=False)  # 'demand' | 'capacity'
    task_rung = Column(Integer, nullable=False)
    is_anchor = Column(Boolean, default=False, nullable=False)
    testlet_id = Column(Uuid, nullable=True)
    is_performance_based = Column(Boolean, default=False, nullable=False)
    n_categories = Column(Integer, nullable=False)
    active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    domain = orm_relationship("Domain", back_populates="items")
    translations = orm_relationship("ItemTranslation", back_populates="item", cascade="all, delete-orphan")
    parameters = orm_relationship("ItemParameter", back_populates="item", cascade="all, delete-orphan")


class ItemTranslation(Base):
    __tablename__ = "item_translation"
    
    id = Column(Uuid, primary_key=True)
    item_id = Column(Uuid, ForeignKey("item.id", ondelete="CASCADE"), nullable=False)
    language = Column(String, nullable=False)  # 'en' | 'hi' | 'mr'
    stem = Column(String, nullable=False)
    category_labels = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    item = orm_relationship("Item", back_populates="translations")


class CalibrationVersion(Base):
    __tablename__ = "calibration_version"
    
    id = Column(Uuid, primary_key=True)
    label = Column(String, nullable=False)
    model = Column(String, nullable=False)  # 'PCM' | 'RSM' | 'GPCM'
    fitted_on = Column(Date, nullable=False)
    sample_n = Column(Integer, nullable=False)
    notes = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    parameters = orm_relationship("ItemParameter", back_populates="calibration_version")
    assessments = orm_relationship("Assessment", back_populates="calibration_version")
    theta_estimates = orm_relationship("ThetaEstimate", back_populates="calibration_version")


class ItemParameter(Base):
    __tablename__ = "item_parameter"
    
    id = Column(Uuid, primary_key=True)
    item_id = Column(Uuid, ForeignKey("item.id", ondelete="CASCADE"), nullable=False)
    calibration_version_id = Column(Uuid, ForeignKey("calibration_version.id"), nullable=False)
    thresholds = Column(NumericArray, nullable=False)
    discrimination = Column(Numeric, nullable=True)
    infit = Column(Numeric, nullable=False)
    outfit = Column(Numeric, nullable=False)
    dif_flag = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    item = orm_relationship("Item", back_populates="parameters")
    calibration_version = orm_relationship("CalibrationVersion", back_populates="parameters")


class CatConfigVersion(Base):
    __tablename__ = "cat_config_version"
    
    id = Column(Uuid, primary_key=True)
    label = Column(String, nullable=False)
    selection_method = Column(String, nullable=False)  # 'MFI'
    estimation = Column(String, nullable=False)  # 'EAP'
    se_target = Column(JSON, nullable=False)  # e.g., {"medical": 0.32, "default": 0.45}
    min_items_per_side = Column(Integer, default=3, nullable=False)
    max_items_per_side = Column(Integer, default=8, nullable=False)
    content_constraints = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    assessments = orm_relationship("Assessment", back_populates="cat_config_version")


class DomainWeightsVersion(Base):
    __tablename__ = "domain_weights_version"
    
    id = Column(Uuid, primary_key=True)
    label = Column(String, nullable=False)
    weights = Column(JSON, nullable=False)  # {physical: ..., medical: ...}
    rationale = Column(String, nullable=True)
    derivation = Column(String, nullable=True)  # 'expert' | 'data-driven'
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    gap_results = orm_relationship("GapResult", back_populates="weights_version")


class EngineVersion(Base):
    __tablename__ = "engine_version"
    
    id = Column(String, primary_key=True)
    semver = Column(String, nullable=False)
    notes = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    gap_results = orm_relationship("GapResult", back_populates="engine_version")


# ==========================================
# 2. Clinical Subjects Context
# ==========================================

class Patient(Base):
    __tablename__ = "patient"
    
    id = Column(Uuid, primary_key=True)
    external_mrn = Column(String, nullable=True)
    dob = Column(Date, nullable=False)
    sex = Column(String, nullable=False)
    primary_diagnosis = Column(String, nullable=True)
    cfs = Column(Integer, nullable=False)
    disability_type = Column(String, default="other", nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


    assessments = orm_relationship("Assessment", back_populates="patient")
    households = orm_relationship("Household", back_populates="patient", cascade="all, delete-orphan")
    outcome_events = orm_relationship("OutcomeEvent", back_populates="patient", cascade="all, delete-orphan")
    care_setup = orm_relationship("CareSetup", uselist=False, back_populates="patient", cascade="all, delete-orphan")



class Caregiver(Base):
    __tablename__ = "caregiver"
    
    id = Column(Uuid, primary_key=True)
    relationship = Column(String, nullable=False)
    sex = Column(String, nullable=False)
    literacy_stratum = Column(String, nullable=True)
    preferred_language = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    assessments = orm_relationship("Assessment", back_populates="caregiver")
    memberships = orm_relationship("HouseholdMembership", back_populates="caregiver", cascade="all, delete-orphan")


class Household(Base):
    __tablename__ = "household"
    
    id = Column(Uuid, primary_key=True)
    patient_id = Column(Uuid, ForeignKey("patient.id", ondelete="CASCADE"), nullable=False)
    locale = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    patient = orm_relationship("Patient", back_populates="households")
    memberships = orm_relationship("HouseholdMembership", back_populates="household", cascade="all, delete-orphan")


class HouseholdMembership(Base):
    __tablename__ = "household_membership"
    
    id = Column(Uuid, primary_key=True)
    household_id = Column(Uuid, ForeignKey("household.id", ondelete="CASCADE"), nullable=False)
    caregiver_id = Column(Uuid, ForeignKey("caregiver.id", ondelete="CASCADE"), nullable=False)
    role = Column(String, nullable=False)
    is_primary = Column(Boolean, default=False, nullable=False)
    substitutability = Column(Numeric, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    household = orm_relationship("Household", back_populates="memberships")
    caregiver = orm_relationship("Caregiver", back_populates="memberships")


class CareSetup(Base):
    __tablename__ = "care_setup"
    
    id = Column(Uuid, primary_key=True)
    patient_id = Column(Uuid, ForeignKey("patient.id", ondelete="CASCADE"), nullable=False)
    locale = Column(String, nullable=False)  # 'urban' | 'rural'
    infrastructure_tier = Column(String, nullable=False)  # 'standard_home' | 'home_ward' | 'home_icu'
    power_backup_status = Column(String, nullable=False)  # 'none' | 'inverter_basic' | 'generator_full'
    water_reliability = Column(String, nullable=False)  # 'continuous' | 'intermittent' | 'stored'
    road_width_accessible = Column(Boolean, default=True, nullable=False)
    telehealth_connectivity = Column(String, nullable=False)  # 'excellent' | 'moderate' | 'poor'
    distance_to_hospital_km = Column(Numeric, nullable=False)
    active_medical_assets = Column(JSON, nullable=False)  # Array of strings
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    patient = orm_relationship("Patient", back_populates="care_setup")



# ==========================================
# 3. Assessment & Measurement Events Context
# ==========================================

class Assessment(Base):
    __tablename__ = "assessment"
    
    id = Column(Uuid, primary_key=True)
    patient_id = Column(Uuid, ForeignKey("patient.id"), nullable=False)
    caregiver_id = Column(Uuid, ForeignKey("caregiver.id"), nullable=False)
    assessment_date = Column(Date, nullable=False)
    assessment_type = Column(String, nullable=False)  # 'T0' | 'scheduled' | 'event_triggered'
    trigger_reason = Column(String, nullable=True)
    calibration_version_id = Column(Uuid, ForeignKey("calibration_version.id"), nullable=False)
    cat_config_version_id = Column(Uuid, ForeignKey("cat_config_version.id"), nullable=False)
    created_by = Column(Uuid, ForeignKey("app_user.id"), nullable=False)
    signed_off_by = Column(Uuid, ForeignKey("app_user.id"), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    patient = orm_relationship("Patient", back_populates="assessments")
    caregiver = orm_relationship("Caregiver", back_populates="assessments")
    calibration_version = orm_relationship("CalibrationVersion", back_populates="assessments")
    cat_config_version = orm_relationship("CatConfigVersion", back_populates="assessments")
    
    creator = orm_relationship("AppUser", foreign_keys=[created_by])
    signer = orm_relationship("AppUser", foreign_keys=[signed_off_by])

    cat_sessions = orm_relationship("CatSession", back_populates="assessment", cascade="all, delete-orphan")
    theta_estimates = orm_relationship("ThetaEstimate", back_populates="assessment", cascade="all, delete-orphan")
    domain_gaps = orm_relationship("DomainGap", back_populates="assessment", cascade="all, delete-orphan")
    gap_result = orm_relationship("GapResult", uselist=False, back_populates="assessment", cascade="all, delete-orphan")
    interventions = orm_relationship("InterventionRecommendation", back_populates="assessment", cascade="all, delete-orphan")
    instrument_results = orm_relationship("InstrumentResult", back_populates="assessment", cascade="all, delete-orphan")


class InstrumentResult(Base):
    __tablename__ = "instrument_result"
    
    id = Column(Uuid, primary_key=True)
    assessment_id = Column(Uuid, ForeignKey("assessment.id", ondelete="CASCADE"), nullable=False)
    instrument_code = Column(String, nullable=False)
    raw_items = Column(JSON, nullable=False)
    raw_score = Column(Numeric, nullable=False)
    normalized_score = Column(Numeric, nullable=False)
    domain_contributions = Column(JSON, nullable=False)
    computed_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    assessment = orm_relationship("Assessment", back_populates="instrument_results")


class CatSession(Base):
    __tablename__ = "cat_session"
    
    id = Column(Uuid, primary_key=True)
    assessment_id = Column(Uuid, ForeignKey("assessment.id", ondelete="CASCADE"), nullable=False)
    domain_code = Column(String, ForeignKey("domain.code"), nullable=False)
    side = Column(String, nullable=False)  # 'demand' | 'capacity'
    final_theta = Column(Numeric, nullable=False)
    final_se = Column(Numeric, nullable=False)
    n_items = Column(Integer, nullable=False)
    stopped_reason = Column(String, nullable=False)  # 'se_met'|'cap_hit'|'floor_only'
    reduced_precision_flag = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    assessment = orm_relationship("Assessment", back_populates="cat_sessions")
    domain = orm_relationship("Domain", back_populates="cat_sessions")
    administrations = orm_relationship("ItemAdministration", back_populates="cat_session", cascade="all, delete-orphan")


class ItemAdministration(Base):
    __tablename__ = "item_administration"
    
    id = Column(Uuid, primary_key=True)
    cat_session_id = Column(Uuid, ForeignKey("cat_session.id", ondelete="CASCADE"), nullable=False)
    item_id = Column(Uuid, ForeignKey("item.id"), nullable=False)
    sequence = Column(Integer, nullable=False)
    response_raw = Column(String, nullable=False)
    response_category = Column(Integer, nullable=False)
    info_at_admin = Column(Numeric, nullable=False)
    theta_after = Column(Numeric, nullable=False)
    se_after = Column(Numeric, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    cat_session = orm_relationship("CatSession", back_populates="administrations")
    item = orm_relationship("Item")


# ==========================================
# 4. Derived Results Context
# ==========================================

class ThetaEstimate(Base):
    __tablename__ = "theta_estimate"
    
    id = Column(Uuid, primary_key=True)
    assessment_id = Column(Uuid, ForeignKey("assessment.id", ondelete="CASCADE"), nullable=False)
    domain_code = Column(String, ForeignKey("domain.code"), nullable=False)
    side = Column(String, nullable=False)
    theta = Column(Numeric, nullable=False)
    se = Column(Numeric, nullable=False)
    calibration_version_id = Column(Uuid, ForeignKey("calibration_version.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    assessment = orm_relationship("Assessment", back_populates="theta_estimates")
    domain = orm_relationship("Domain", back_populates="theta_estimates")
    calibration_version = orm_relationship("CalibrationVersion", back_populates="theta_estimates")


class DomainGap(Base):
    __tablename__ = "domain_gap"
    
    id = Column(Uuid, primary_key=True)
    assessment_id = Column(Uuid, ForeignKey("assessment.id", ondelete="CASCADE"), nullable=False)
    domain_code = Column(String, ForeignKey("domain.code"), nullable=False)
    is_two_dimensional = Column(Boolean, default=False, nullable=False)
    demand_theta = Column(Numeric, nullable=False)
    capacity_theta = Column(Numeric, nullable=False)
    gap = Column(Numeric, nullable=False)
    se_gap = Column(Numeric, nullable=False)
    zone = Column(String, nullable=False)
    red_flag = Column(Boolean, default=False, nullable=False)
    stale = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    assessment = orm_relationship("Assessment", back_populates="domain_gaps")
    domain = orm_relationship("Domain", back_populates="domain_gaps")


class GapResult(Base):
    __tablename__ = "gap_result"
    
    id = Column(Uuid, primary_key=True)
    assessment_id = Column(Uuid, ForeignKey("assessment.id", ondelete="CASCADE"), unique=True, nullable=False)
    overall_gap_index = Column(Numeric, nullable=False)
    zone = Column(String, nullable=False)
    red_domains = Column(JSON, nullable=False)  # Array of strings
    weights_version_id = Column(Uuid, ForeignKey("domain_weights_version.id"), nullable=False)
    engine_version_id = Column(String, ForeignKey("engine_version.id"), nullable=False)
    norm_version = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    assessment = orm_relationship("Assessment", back_populates="gap_result")
    weights_version = orm_relationship("DomainWeightsVersion", back_populates="gap_results")
    engine_version = orm_relationship("EngineVersion", back_populates="gap_results")


class InterventionRecommendation(Base):
    __tablename__ = "intervention_recommendation"
    
    id = Column(Uuid, primary_key=True)
    assessment_id = Column(Uuid, ForeignKey("assessment.id", ondelete="CASCADE"), nullable=False)
    domain_code = Column(String, ForeignKey("domain.code"), nullable=False)
    recommended_action = Column(String, nullable=False)
    status = Column(String, nullable=False)  # 'proposed' | 'accepted' | 'declined'
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    assessment = orm_relationship("Assessment", back_populates="interventions")
    domain = orm_relationship("Domain", back_populates="interventions")


# ==========================================
# 5. Outcomes & System Context
# ==========================================

class OutcomeEvent(Base):
    __tablename__ = "outcome_event"
    
    id = Column(Uuid, primary_key=True)
    patient_id = Column(Uuid, ForeignKey("patient.id", ondelete="CASCADE"), nullable=False)
    event_type = Column(String, nullable=False)  # 'unplanned_admission', 'institutionalization', 'caregiver_breakdown', 'death'
    event_date = Column(Date, nullable=False)
    source = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    patient = orm_relationship("Patient", back_populates="outcome_events")


class AppUser(Base):
    __tablename__ = "app_user"
    
    id = Column(Uuid, primary_key=True)
    name = Column(String, nullable=False)
    role = Column(String, nullable=False)  # 'admin', 'clinician', 'nurse', 'asha'
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_log"
    
    id = Column(Uuid, primary_key=True)
    user_id = Column(Uuid, ForeignKey("app_user.id"), nullable=True)
    entity = Column(String, nullable=False)
    entity_id = Column(Uuid, nullable=False)
    action = Column(String, nullable=False)
    at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    diff = Column(JSON, nullable=True)

    user = orm_relationship("AppUser")


class EducationalResource(Base):
    __tablename__ = "educational_resource"
    
    id = Column(Uuid, primary_key=True)
    domain_code = Column(String, ForeignKey("domain.code"), nullable=False)
    title = Column(String, nullable=False)
    description = Column(String, nullable=False)
    language = Column(String, nullable=False)  # 'en' | 'hi' | 'mr'
    content_markdown = Column(String, nullable=False)
    difficulty_rung = Column(Integer, nullable=False)
    media_url = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    domain = orm_relationship("Domain")
    prescriptions = orm_relationship("CaregiverPrescription", back_populates="resource", cascade="all, delete-orphan")


class CaregiverPrescription(Base):
    __tablename__ = "caregiver_prescription"
    
    id = Column(Uuid, primary_key=True)
    caregiver_id = Column(Uuid, ForeignKey("caregiver.id", ondelete="CASCADE"), nullable=False)
    resource_id = Column(Uuid, ForeignKey("educational_resource.id", ondelete="CASCADE"), nullable=False)
    prescribed_by = Column(Uuid, ForeignKey("app_user.id"), nullable=True)
    status = Column(String, default="prescribed", nullable=False)  # 'prescribed' | 'in_progress' | 'completed'
    prescribed_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    
    caregiver = orm_relationship("Caregiver")
    resource = orm_relationship("EducationalResource", back_populates="prescriptions")
    user = orm_relationship("AppUser")


class CareGroup(Base):
    __tablename__ = "care_group"
    
    id = Column(Uuid, primary_key=True)
    name = Column(String, nullable=False)
    description = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    memberships = orm_relationship("CareGroupMembership", back_populates="group", cascade="all, delete-orphan")
    posts = orm_relationship("CareGroupPost", back_populates="group", cascade="all, delete-orphan")


class CareGroupMembership(Base):
    __tablename__ = "care_group_membership"
    
    id = Column(Uuid, primary_key=True)
    group_id = Column(Uuid, ForeignKey("care_group.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(Uuid, ForeignKey("app_user.id", ondelete="CASCADE"), nullable=False)
    role = Column(String, nullable=False)  # 'admin' | 'member'
    joined_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    group = orm_relationship("CareGroup", back_populates="memberships")
    user = orm_relationship("AppUser")


class CareGroupPost(Base):
    __tablename__ = "care_group_post"
    
    id = Column(Uuid, primary_key=True)
    group_id = Column(Uuid, ForeignKey("care_group.id", ondelete="CASCADE"), nullable=False)
    author_id = Column(Uuid, ForeignKey("app_user.id", ondelete="CASCADE"), nullable=False)
    content = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    group = orm_relationship("CareGroup", back_populates="posts")
    author = orm_relationship("AppUser")


# ==========================================


# Indices mapping
# ==========================================
Index("idx_assessment_patient_date", Assessment.patient_id, Assessment.assessment_date)
Index("idx_gap_result_assessment", GapResult.assessment_id)
