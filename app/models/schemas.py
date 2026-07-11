from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional

class InstrumentSubmitRequest(BaseModel):
    instrument_code: str = Field(..., description="Instrument code (e.g., BARTHEL, ZBI12, CFS)")
    raw_items: Dict[str, Any] = Field(..., description="Every individual raw item response")
    raw_score: float = Field(..., description="Total raw score for the instrument")

class DomainResult(BaseModel):
    key: str
    demand: float
    capacity: float
    gap: float
    zone: str
    is_two_dimensional: bool = False
    stale: bool = False

class DeltaDetail(BaseModel):
    value: float
    direction: str

class ComputeGapResponse(BaseModel):
    assessment_date: str
    overall_gap_index: float
    zone: str
    delta: Optional[DeltaDetail] = None
    domains: List[DomainResult]
    red_domains: List[str]
    engine_version: str
    weights_version: str
    norm_version: str

# Phase 1: Adaptive CAT structures
class CatStepRequest(BaseModel):
    domain: str = Field(..., description="The clinical domain being measured (e.g. physical, medical, safety)")
    item_id: Optional[str] = Field(None, description="The ID of the item being answered")
    response_score: Optional[int] = Field(None, description="The category score chosen by the user (0-3)")

class CatStepResponse(BaseModel):
    status: str = Field(..., description="Status of administration: 'measuring' or 'complete'")
    next_item_id: Optional[str] = Field(None, description="ID of the next suggested item, or null if complete")
    theta_demand: float = Field(..., description="Estimated patient demand latent location in logits")
    theta_capacity: float = Field(..., description="Estimated caregiver capacity latent location in logits")
    gap: float = Field(..., description="Calculated gap: theta_demand - theta_capacity")
    se_gap: float = Field(..., description="Standard error of the estimated gap")
    reduced_precision: bool = Field(False, description="True if administration capped before reaching target precision")
    administered_count: Dict[str, int] = Field(..., description="Count of administered items by side")


# ==========================================
# Care-Context Fit Model (CCFM) structures
# ==========================================

class TeamMember(BaseModel):
    label: Optional[str] = Field(None, description="Human label for the caregiver (e.g. 'daughter', 'hired attendant')")
    availability: float = Field(1.0, ge=0.0, le=1.0, description="Share of the care load this caregiver can carry (0-1)")
    capacity: Dict[str, float] = Field(
        ...,
        description="Per-domain competence 0-100 keyed by domain (physical, medical, cognitive_behavioral, safety, psychosocial, resource)."
    )

class ContextFitRequest(BaseModel):
    acuity_level: str = Field(
        "home_basic",
        description="Locus/acuity level: home_basic | home_assisted | home_ward | home_icu"
    )
    geography: str = Field("urban", description="urban | peri_urban | rural")
    include_assessed_caregiver: bool = Field(
        True,
        description="Seed the team with the assessed caregiver's capacity derived from this assessment's supply instruments."
    )
    assessed_caregiver_availability: float = Field(
        1.0, ge=0.0, le=1.0,
        description="Availability weight for the assessed (primary) caregiver."
    )
    additional_team_members: List[TeamMember] = Field(
        default_factory=list,
        description="Other caregivers in the household team."
    )
    evaluate_ladder: bool = Field(
        True,
        description="Also walk the full acuity ladder to recommend the safe home-care ceiling."
    )
