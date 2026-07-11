"""
Care-Context Registry for the Care-Context Fit Model (CCFM).

Where a patient is managed changes two things at once:

  1. How much the setting *amplifies* the effective demand placed on the care
     team (a home-based ICU patient's needs are far more intense than a patient
     maintained in a basic home), and
  2. The *minimum caregiver competence* required to safely deliver that care
     (you cannot run a home ICU with an untrained hand, regardless of goodwill).

We model the locus of care along two independent axes so the six settings the
product cares about — rural, urban, home, a ward created at home, and a
home-based ICU — are all expressible as (acuity_level x geography):

  * ACUITY_LADDER  : home_basic -> home_assisted -> home_ward -> home_icu
                     (ordered ascending in clinical intensity)
  * GEOGRAPHY      : urban | peri_urban | rural
                     (sets access friction: distance to escalation, supply
                      chain for consumables, availability of paid help)

Each acuity level declares, per clinical domain:
  * acuity_multiplier (lambda)  -- multiplies patient demand for that domain
  * capability_floor  (phi)     -- 0-100 minimum team capacity to deliver safely

Geography declares a scalar access_friction (alpha) in [0, 1] that degrades the
team's *effective* capacity, weighted per domain by how logistics-sensitive the
domain is (resource/medical/safety degrade most; cognitive/psychosocial least).

All numbers are expert-seeded defaults (v1) and are intended to be recalibrated
against outcome data exactly like DomainWeightsVersion / CalibrationVersion.
"""

from typing import Dict, List

CCFM_VERSION = "1.0.0"
SETTINGS_VERSION = "context_v1"

DOMAINS: List[str] = [
    "physical",
    "medical",
    "cognitive_behavioral",
    "safety",
    "psychosocial",
    "resource",
]

# ---------------------------------------------------------------------------
# Acuity ladder: ordered from least to most clinically intensive locus of care.
# `rank` gives the ordering used by the least-restrictive-setting recommender.
# ---------------------------------------------------------------------------
ACUITY_LADDER: Dict[str, Dict] = {
    "home_basic": {
        "rank": 0,
        "name": "Home (basic maintenance)",
        "description": "Independent-ish elder at home; routine supervision only.",
        "acuity_multiplier": {
            "physical": 1.00,
            "medical": 1.00,
            "cognitive_behavioral": 1.00,
            "safety": 1.00,
            "psychosocial": 1.00,
            "resource": 1.00,
        },
        "capability_floor": {
            "physical": 15.0,
            "medical": 15.0,
            "cognitive_behavioral": 15.0,
            "safety": 20.0,
            "psychosocial": 10.0,
            "resource": 10.0,
        },
    },
    "home_assisted": {
        "rank": 1,
        "name": "Home with assisted care",
        "description": "Regular hands-on ADL/IADL support; scheduled nurse visits.",
        "acuity_multiplier": {
            "physical": 1.15,
            "medical": 1.10,
            "cognitive_behavioral": 1.10,
            "safety": 1.15,
            "psychosocial": 1.05,
            "resource": 1.10,
        },
        "capability_floor": {
            "physical": 30.0,
            "medical": 30.0,
            "cognitive_behavioral": 30.0,
            "safety": 35.0,
            "psychosocial": 20.0,
            "resource": 25.0,
        },
    },
    "home_ward": {
        "rank": 2,
        "name": "Ward created at home",
        "description": "Bed-bound / high-dependency care with equipment and a "
                       "structured nursing routine delivered at home.",
        "acuity_multiplier": {
            "physical": 1.35,
            "medical": 1.40,
            "cognitive_behavioral": 1.20,
            "safety": 1.40,
            "psychosocial": 1.15,
            "resource": 1.25,
        },
        "capability_floor": {
            "physical": 45.0,
            "medical": 50.0,
            "cognitive_behavioral": 40.0,
            "safety": 55.0,
            "psychosocial": 30.0,
            "resource": 40.0,
        },
    },
    "home_icu": {
        "rank": 3,
        "name": "Home-based ICU",
        "description": "Ventilator / continuous monitoring / critical support "
                       "delivered at home; failure is life-threatening.",
        "acuity_multiplier": {
            "physical": 1.50,
            "medical": 1.75,
            "cognitive_behavioral": 1.25,
            "safety": 1.70,
            "psychosocial": 1.20,
            "resource": 1.45,
        },
        "capability_floor": {
            "physical": 60.0,
            "medical": 75.0,
            "cognitive_behavioral": 45.0,
            "safety": 70.0,
            "psychosocial": 35.0,
            "resource": 55.0,
        },
    },
}

# ---------------------------------------------------------------------------
# Geography: access friction (alpha). Higher = farther from escalation, thinner
# supply chains, less paid help -> larger effective-capacity haircut.
# ---------------------------------------------------------------------------
GEOGRAPHY: Dict[str, Dict] = {
    "urban": {"name": "Urban", "access_friction": 0.10},
    "peri_urban": {"name": "Peri-urban", "access_friction": 0.22},
    "rural": {"name": "Rural", "access_friction": 0.35},
}

# How strongly access friction degrades each domain's effective capacity.
# Resource & medical are most logistics-dependent; mood/cognition least.
FRICTION_SENSITIVITY: Dict[str, float] = {
    "physical": 0.30,
    "medical": 0.80,
    "cognitive_behavioral": 0.20,
    "safety": 0.60,
    "psychosocial": 0.20,
    "resource": 1.00,
}


def acuity_order() -> List[str]:
    """Acuity levels sorted least-restrictive first."""
    return sorted(ACUITY_LADDER.keys(), key=lambda k: ACUITY_LADDER[k]["rank"])


def resolve_setting(acuity_level: str, geography: str) -> Dict:
    """Validate and return a merged, frozen view of a care setting."""
    if acuity_level not in ACUITY_LADDER:
        raise ValueError(
            f"Unknown acuity_level '{acuity_level}'. "
            f"Expected one of {list(ACUITY_LADDER.keys())}."
        )
    if geography not in GEOGRAPHY:
        raise ValueError(
            f"Unknown geography '{geography}'. "
            f"Expected one of {list(GEOGRAPHY.keys())}."
        )
    acuity = ACUITY_LADDER[acuity_level]
    geo = GEOGRAPHY[geography]
    return {
        "acuity_level": acuity_level,
        "geography": geography,
        "rank": acuity["rank"],
        "name": f"{acuity['name']} - {geo['name']}",
        "acuity_multiplier": acuity["acuity_multiplier"],
        "capability_floor": acuity["capability_floor"],
        "access_friction": geo["access_friction"],
    }
