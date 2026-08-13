from typing import Dict, Any

# Dynamic Registry mapping clinical instruments to matched-dyad domains
INSTRUMENTS = {
    "BARTHEL": {
        "name": "Barthel ADL Index",
        "side": "demand",
        "native_range": (0, 100),
        "direction": "inverse",       # 100 raw = 0 demand; 0 raw = 100 demand
        "domains": {"physical": 0.7, "safety": 0.3},
        "tier": "full",
        "normalization_method": "linear"
    },
    "LAWTON": {
        "name": "Lawton IADL Scale",
        "side": "demand",
        "native_range": (0, 8),
        "direction": "inverse",       # 8 raw = 0 demand; 0 raw = 100 demand
        "domains": {"physical": 0.5, "resource": 0.5},
        "tier": "full",
        "normalization_method": "linear"
    },
    "CCI": {
        "name": "Charlson Comorbidity Index",
        "side": "demand",
        "native_range": (0, 10),      # capped at 10 for clinical relevance
        "direction": "direct",        # high = high demand
        "domains": {"medical": 1.0},
        "tier": "full",
        "normalization_method": "linear"
    },
    "CFS": {
        "name": "Clinical Frailty Scale",
        "side": "demand",
        "native_range": (1, 9),
        "direction": "direct",
        "domains": {},                # Global modifier
        "tier": "full",
        "global_modifier": True,
        "normalization_method": "linear"
    },
    "MINICOG": {
        "name": "Mini-Cog Cognitive Screen",
        "side": "demand",
        "native_range": (0, 5),
        "direction": "inverse",       # 5 raw = 0 cognitive demand; 0 raw = 100 demand
        "domains": {"cognitive_behavioral": 1.0},
        "tier": "full",
        "normalization_method": "piecewise_anchored",
        "anchors": [
            (0, 100),
            (2, 60),                  # Borderline cognitive impairment
            (3, 20),                  # Normal cognitive screening
            (5, 0)
        ]
    },
    "NPIQ": {
        "name": "Neuropsychiatric Inventory Questionnaire",
        "side": "demand",
        "native_range": (0, 36),
        "direction": "direct",
        "domains": {"cognitive_behavioral": 0.7, "psychosocial": 0.3},
        "tier": "full",
        "normalization_method": "linear"
    },
    "MORSE": {
        "name": "Morse Fall Scale",
        "side": "demand",
        "native_range": (0, 125),
        "direction": "direct",
        "domains": {"safety": 1.0},
        "tier": "full",
        "normalization_method": "linear"
    },
    "BRADEN": {
        "name": "Braden Scale (Pressure Sore Hazard)",
        "side": "demand",
        "native_range": (6, 23),
        "direction": "inverse",       # 23 raw = low hazard; 6 raw = high hazard
        "domains": {"safety": 0.5, "medical": 0.5},
        "tier": "full",
        "normalization_method": "linear"
    },
    "ZBI12": {
        "name": "Zarit Burden Interview (12-item)",
        "side": "supply",
        "native_range": (0, 48),
        "direction": "direct",
        "domains": {"psychosocial": 1.0},
        "tier": "short",
        "normalization_method": "piecewise_anchored",
        "anchors": [
            (0, 0),
            (10, 20),                 # Mild burden cutoff
            (20, 50),                 # Moderate burden cutoff
            (30, 80),                 # Severe burden cutoff
            (48, 100)
        ]
    },
    "MCSI": {
        "name": "Modified Caregiver Strain Index",
        "side": "supply",
        "native_range": (0, 26),
        "direction": "direct",
        "domains": {"physical": 0.4, "resource": 0.6},
        "tier": "short",
        "normalization_method": "linear"
    },
    "PREPAREDNESS": {
        "name": "Preparedness for Caregiving Scale",
        "side": "supply",
        "native_range": (0, 32),
        "direction": "inverse",       # 32 raw = 100% capacity (0% strain)
        "domains": {"medical": 0.5, "cognitive_behavioral": 0.5},
        "tier": "full",
        "normalization_method": "linear"
    },
    "SELF_EFFICACY": {
        "name": "Caregiver Self-Efficacy Scale",
        "side": "supply",
        "native_range": (0, 40),
        "direction": "inverse",
        "domains": {"medical": 0.5, "cognitive_behavioral": 0.5},
        "tier": "full",
        "normalization_method": "linear"
    },
    "PHQ2": {
        "name": "Caregiver PHQ-2 Screening",
        "side": "supply",
        "native_range": (0, 6),
        "direction": "direct",
        "domains": {},                # Global capacity modifier
        "tier": "short",
        "global_modifier": True,
        "normalization_method": "piecewise_anchored",
        "anchors": [
            (0, 0),
            (3, 50),                  # PHQ-2 threshold score >= 3 (depressive risk)
            (6, 100)
        ]
    },
    "AVAILABILITY": {
        "name": "Custom Caregiver Availability Metric",
        "side": "supply",
        "native_range": (0, 100),
        "direction": "inverse",       # 100 raw = full availability (0% strain)
        "domains": {"safety": 0.4, "resource": 0.6},
        "tier": "short",
        "normalization_method": "linear"
    },
    "CSI": {
        "name": "Caregiver Strain Index",
        "side": "supply",
        "native_range": (0, 13),
        "direction": "direct",
        "domains": {"physical": 0.3, "resource": 0.7},
        "tier": "short",
        "normalization_method": "linear"
    },
    "IDS": {
        "name": "Identity Discrepancy Scale",
        "side": "supply",
        "native_range": (0, 100),
        "direction": "direct",
        "domains": {"psychosocial": 0.8, "cognitive_behavioral": 0.2},
        "tier": "full",
        "normalization_method": "linear"
    },
    "ZBI22": {
        "name": "Zarit Burden Interview (22-item)",
        "side": "supply",
        "native_range": (0, 88),
        "direction": "direct",
        "domains": {"psychosocial": 1.0},
        "tier": "full",
        "normalization_method": "piecewise_anchored",
        "anchors": [
            (0, 0),
            (21, 20),
            (40, 50),
            (60, 80),
            (88, 100)
        ]
    },
    "CSAQ": {
        "name": "Caregiver Self-Assessment Questionnaire",
        "side": "supply",
        "native_range": (0, 18),
        "direction": "direct",
        "domains": {"psychosocial": 0.7, "physical": 0.3},
        "tier": "full",
        "normalization_method": "piecewise_anchored",
        "anchors": [
            (0, 0),
            (5, 25),
            (10, 60),
            (18, 100)
        ]
    },
    "KATZ": {
        "name": "Katz Index of Independence in Activities of Daily Living",
        "side": "demand",
        "native_range": (0, 6),
        "direction": "inverse",
        "domains": {"physical": 0.8, "safety": 0.2},
        "tier": "full",
        "normalization_method": "linear"
    }
}

DEFAULT_DOMAIN_WEIGHTS = {
    "physical": 0.15,
    "medical": 0.15,
    "cognitive_behavioral": 0.25,
    "safety": 0.25,
    "psychosocial": 0.10,
    "resource": 0.10
}
