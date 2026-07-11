"""
Care-Context Fit Model (CCFM) - v1.

A setting-conditioned, team-aggregated decision layer that sits on top of the
CGG demand/capacity engine (see engine.py). The CTT/IRT engine answers
"how big is the gap for this dyad?"; the CCFM answers the three questions the
product actually needs:

  1. MATCH  - does the *team's* capability cover the patient's demand across all
              domains, given the patient's comorbidity/functional acuity
              (which already flows in as per-domain `demand`)?
  2. TEAM   - aggregate many caregivers into a single team-capability vector
              using a noisy-OR reliability model, penalising single-points-of-
              failure (a lone competent caregiver burns out and has no backup).
  3. SETTING- condition everything on where care happens (rural..home ICU),
              gate on hard capability floors, quantify escalation risk, and
              recommend the least-restrictive setting the team can sustain.

Statistical constructs
-----------------------
* Team capability (noisy-OR):
      p_i,d = availability_i * capacity_i,d / 100          (coverage probability)
      Capacity_team,d = 100 * (1 - prod_i (1 - p_i,d))
  Monotone, saturating, rewards redundancy with diminishing returns. The
  expected number of *covering* caregivers R_d = sum_i p_i,d drives a fragility
  penalty (single point of failure).

* Setting adjustment:
      effective_demand_d   = demand_d * lambda_{s,d}
      effective_capacity_d = Capacity_team,d
                             * (1 - alpha_s * friction_sensitivity_d)
                             * fragility_discount_d
      fit_gap_d            = effective_demand_d - effective_capacity_d
  A capability-floor gate marks a domain structurally RED whenever the team's
  effective capacity is below the setting's floor phi_{s,d}, independent of the
  numeric gap.

* Escalation risk (logistic):
      logit = b0 + b1*unmet + b2*peak + b3*fragility + b4*floor_breach_frac
      P(adverse event) = sigmoid(logit)
  Maps onto the existing OutcomeEvent taxonomy (unplanned_admission,
  caregiver_breakdown, institutionalization). Coefficients are expert-seeded
  and calibratable against outcome data.

Everything here is pure Python with no DB or framework dependency so it can be
unit-tested in isolation and reused by any engine version.
"""

import math
from typing import Dict, List, Any, Optional

from app.core.clinical.settings import (
    CCFM_VERSION,
    SETTINGS_VERSION,
    DOMAINS,
    FRICTION_SENSITIVITY,
    ACUITY_LADDER,
    GEOGRAPHY,
    resolve_setting,
    acuity_order,
)
from app.core.clinical.registry import DEFAULT_DOMAIN_WEIGHTS

# Logistic escalation-risk coefficients (v1, expert-seeded).
RISK_COEFFS = {
    "intercept": -3.0,   # baseline ~4.7% when all risk inputs are zero
    "unmet": 3.5,        # weighted mean unmet demand (0-1)
    "peak": 2.0,         # worst single-domain gap (0-1)
    "fragility": 1.5,    # team fragility index (0-1)
    "floor_breach": 2.5, # fraction of domains below capability floor (0-1)
}

# Escalation-risk bands.
RISK_BANDS = [
    (0.20, "low"),
    (0.50, "moderate"),
    (0.75, "high"),
    (1.01, "critical"),
]

# A domain is amber above this setting-adjusted gap, red above RED_GAP.
AMBER_GAP = 0.0
RED_GAP = 25.0


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(v, hi))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _risk_band(p: float) -> str:
    for threshold, label in RISK_BANDS:
        if p < threshold:
            return label
    return "critical"


def aggregate_team_capacity(team: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate a caregiver team into a single per-domain capability vector via a
    noisy-OR reliability model, and compute a fragility index per domain.

    Args:
        team: list of caregivers, each a dict:
            {
              "label": str (optional),
              "availability": float in [0, 1]  (share of the load this
                              caregiver can actually carry; default 1.0),
              "capacity": {domain: 0-100, ...}  (per-domain competence)
            }

    Returns:
        {
          "capacity": {domain: 0-100},          team capability (noisy-OR)
          "redundancy": {domain: float >= 0},   expected # covering caregivers
          "fragility": {domain: 0-1},           1 = single point of failure
          "fragility_discount": {domain: 0-1},  multiplier applied to capacity
          "n_caregivers": int,
        }
    """
    n = len(team)
    capacity: Dict[str, float] = {}
    redundancy: Dict[str, float] = {}
    fragility: Dict[str, float] = {}
    fragility_discount: Dict[str, float] = {}

    for d in DOMAINS:
        prod_uncovered = 1.0
        expected_cover = 0.0
        for cg in team:
            avail = _clamp(float(cg.get("availability", 1.0)), 0.0, 1.0)
            cap = _clamp(float(cg.get("capacity", {}).get(d, 0.0)), 0.0, 100.0)
            p = avail * (cap / 100.0)           # probability this cg covers d
            prod_uncovered *= (1.0 - p)
            expected_cover += p

        team_cap = 100.0 * (1.0 - prod_uncovered)
        # Fragility: expected covering caregivers of 2.0 => no fragility.
        frag = _clamp(1.0 - (expected_cover / 2.0), 0.0, 1.0)
        # A fully redundant domain keeps its capacity; a single-point-of-failure
        # domain loses up to 25% (burnout / no-backup discount).
        discount = 1.0 - 0.25 * frag

        capacity[d] = round(team_cap, 2)
        redundancy[d] = round(expected_cover, 3)
        fragility[d] = round(frag, 3)
        fragility_discount[d] = round(discount, 3)

    return {
        "capacity": capacity,
        "redundancy": redundancy,
        "fragility": fragility,
        "fragility_discount": fragility_discount,
        "n_caregivers": n,
    }


def score_fit(
    demand: Dict[str, float],
    team: List[Dict[str, Any]],
    acuity_level: str,
    geography: str,
    domain_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Compute the setting-adjusted fit of a caregiver team to a patient's demand
    profile in a specific care setting.

    Args:
        demand: per-domain patient demand (0-100). Typically the `demand` field
                from the CTT engine output (already carries frailty/comorbidity
                loading via the CFS multiplier).
        team:   caregiver team (see aggregate_team_capacity).
        acuity_level: one of the ACUITY_LADDER keys.
        geography:    one of the GEOGRAPHY keys.
        domain_weights: overall weighting; defaults to DEFAULT_DOMAIN_WEIGHTS.

    Returns:
        A structured fit report (see keys assembled below).
    """
    weights = domain_weights or DEFAULT_DOMAIN_WEIGHTS
    setting = resolve_setting(acuity_level, geography)
    agg = aggregate_team_capacity(team)

    alpha = setting["access_friction"]
    lam = setting["acuity_multiplier"]
    floors = setting["capability_floor"]

    domain_reports: List[Dict[str, Any]] = []
    red_domains: List[str] = []
    floor_breaches: List[str] = []
    weighted_unmet = 0.0
    weight_total = 0.0
    peak_gap = 0.0

    for d in DOMAINS:
        raw_demand = _clamp(float(demand.get(d, 0.0)), 0.0, 100.0)
        eff_demand = _clamp(raw_demand * lam[d], 0.0, 100.0)

        base_cap = agg["capacity"][d]
        friction_factor = 1.0 - alpha * FRICTION_SENSITIVITY[d]
        eff_capacity = base_cap * friction_factor * agg["fragility_discount"][d]
        eff_capacity = _clamp(eff_capacity, 0.0, 100.0)

        gap = eff_demand - eff_capacity
        floor_breached = eff_capacity < floors[d]

        if floor_breached:
            zone = "red"
        elif gap > RED_GAP:
            zone = "red"
        elif gap > AMBER_GAP:
            zone = "amber"
        else:
            zone = "green"

        # Coverage ratio in [0, 1]: how much of effective demand is met.
        if eff_demand <= 0.0:
            coverage = 1.0
        else:
            coverage = _clamp(eff_capacity / eff_demand, 0.0, 1.0)

        w = weights.get(d, 0.0)
        weight_total += w
        weighted_unmet += w * (max(0.0, gap) / 100.0)
        peak_gap = max(peak_gap, max(0.0, gap))

        if zone == "red":
            red_domains.append(d)
        if floor_breached:
            floor_breaches.append(d)

        domain_reports.append({
            "key": d,
            "raw_demand": round(raw_demand, 2),
            "effective_demand": round(eff_demand, 2),
            "team_capacity": round(base_cap, 2),
            "effective_capacity": round(eff_capacity, 2),
            "capability_floor": floors[d],
            "floor_breached": floor_breached,
            "gap": round(gap, 2),
            "coverage": round(coverage, 3),
            "fragility": agg["fragility"][d],
            "zone": zone,
        })

    weighted_unmet = weighted_unmet / weight_total if weight_total > 0 else 0.0
    mean_fragility = sum(agg["fragility"].values()) / len(DOMAINS)
    floor_breach_frac = len(floor_breaches) / len(DOMAINS)

    # Logistic escalation risk.
    logit = (
        RISK_COEFFS["intercept"]
        + RISK_COEFFS["unmet"] * _clamp(weighted_unmet, 0.0, 1.0)
        + RISK_COEFFS["peak"] * _clamp(peak_gap / 100.0, 0.0, 1.0)
        + RISK_COEFFS["fragility"] * mean_fragility
        + RISK_COEFFS["floor_breach"] * floor_breach_frac
    )
    risk_p = _sigmoid(logit)

    if red_domains:
        overall_zone = "red"
    elif any(dr["zone"] == "amber" for dr in domain_reports):
        overall_zone = "amber"
    else:
        overall_zone = "green"

    # Overall fit index: weighted mean coverage on a 0-100 ruler (higher = fit).
    fit_index = 0.0
    if weight_total > 0:
        fit_index = sum(
            weights.get(dr["key"], 0.0) * dr["coverage"] for dr in domain_reports
        ) / weight_total * 100.0

    return {
        "setting": {
            "acuity_level": setting["acuity_level"],
            "geography": setting["geography"],
            "name": setting["name"],
            "access_friction": alpha,
        },
        "fit_index": round(fit_index, 2),
        "zone": overall_zone,
        "domains": domain_reports,
        "red_domains": red_domains,
        "floor_breaches": floor_breaches,
        "team": {
            "n_caregivers": agg["n_caregivers"],
            "capacity": agg["capacity"],
            "redundancy": agg["redundancy"],
            "fragility": agg["fragility"],
            "mean_fragility": round(mean_fragility, 3),
        },
        "escalation_risk": {
            "probability": round(risk_p, 4),
            "band": _risk_band(risk_p),
            "drivers": {
                "weighted_unmet_demand": round(weighted_unmet, 4),
                "peak_domain_gap": round(peak_gap, 2),
                "mean_fragility": round(mean_fragility, 3),
                "floor_breach_fraction": round(floor_breach_frac, 3),
            },
        },
        "ccfm_version": CCFM_VERSION,
        "settings_version": SETTINGS_VERSION,
    }


def evaluate_ladder(
    demand: Dict[str, float],
    team: List[Dict[str, Any]],
    geography: str,
    domain_weights: Optional[Dict[str, float]] = None,
    acceptable_bands: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Walk the full acuity ladder for a fixed geography and identify the most
    intensive setting the team can *safely sustain* for this patient.

    A setting is "sustainable" when its overall zone is not red AND its
    escalation-risk band is acceptable (default: low/moderate).

    This is the least-restrictive-setting recommender in reverse: because
    higher-acuity settings amplify demand and raise capability floors, the
    highest sustainable rung is the safe ceiling for home-based care. If even
    the lowest rung is unsustainable, the team needs reinforcement or the
    patient needs a facility.

    Returns a summary per rung plus `max_sustainable_setting` and a
    `recommendation`.
    """
    acceptable = acceptable_bands or ["low", "moderate"]
    weights = domain_weights or DEFAULT_DOMAIN_WEIGHTS

    rungs: List[Dict[str, Any]] = []
    max_sustainable: Optional[str] = None
    max_rank = -1

    for level in acuity_order():
        fit = score_fit(demand, team, level, geography, domain_weights=weights)
        sustainable = (
            fit["zone"] != "red"
            and fit["escalation_risk"]["band"] in acceptable
        )
        rank = ACUITY_LADDER[level]["rank"]
        rungs.append({
            "acuity_level": level,
            "rank": rank,
            "name": ACUITY_LADDER[level]["name"],
            "zone": fit["zone"],
            "fit_index": fit["fit_index"],
            "escalation_risk": fit["escalation_risk"]["probability"],
            "risk_band": fit["escalation_risk"]["band"],
            "red_domains": fit["red_domains"],
            "floor_breaches": fit["floor_breaches"],
            "sustainable": sustainable,
        })
        if sustainable and rank > max_rank:
            max_rank = rank
            max_sustainable = level

    if max_sustainable is None:
        recommendation = (
            "Team capacity is insufficient even for basic home care in a "
            f"{GEOGRAPHY[geography]['name'].lower()} setting. Reinforce the "
            "caregiver team (add/redundify caregivers), escalate ASHA/nursing "
            "support, or transfer to a facility."
        )
    elif max_rank >= ACUITY_LADDER["home_icu"]["rank"]:
        recommendation = (
            "Team can sustain the full home-based ICU intensity. Home-based "
            "management is viable across all evaluated settings."
        )
    else:
        ceiling = ACUITY_LADDER[max_sustainable]["name"]
        recommendation = (
            f"Safe home-care ceiling is '{ceiling}'. More intensive settings "
            "exceed the team's sustainable capability given this patient and "
            "geography; escalating beyond the ceiling requires added caregiver "
            "capacity or facility-based care."
        )

    return {
        "geography": geography,
        "rungs": rungs,
        "max_sustainable_setting": max_sustainable,
        "recommendation": recommendation,
        "ccfm_version": CCFM_VERSION,
        "settings_version": SETTINGS_VERSION,
    }
