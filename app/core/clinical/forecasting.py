import math
from typing import Dict, Any, List
import datetime

# Baseline survival probability at 90 days for a caregiver under typical baseline stress
BASELINE_SURVIVAL_90D = 0.95

# Cox Proportional Hazards beta coefficients
BETA_CURRENT_GAP = 0.12     # Impact of current gap size
BETA_VELOCITY = 0.40        # Impact of gap change rate per 30 days
BETA_RED_DAYS = 0.08        # Impact of prolonged red-zone alert days / 10
BETA_RESERVES = 0.15        # Mitigating impact of caregiver reserves capacity / 100

def parse_date(date_str: str) -> datetime.date:
    try:
        return datetime.datetime.fromisoformat(date_str).date()
    except Exception:
        return datetime.date.fromisoformat(date_str)

def predict_breakdown_risk(trajectory: List[Dict[str, Any]], caregiver_capacity: float = 50.0) -> Dict[str, Any]:
    """
    Apply a Cox Proportional Hazards survival model to estimate the caregiver's
    probability of breakdown/burnout within 90 days.
    
    Args:
        trajectory: List of trajectory points, sorted by date asc:
                    [{"date": "2026-04-10", "score": 4.1, "zone": "amber"}, ...]
        caregiver_capacity: Normalized capacity of primary caregiver (0 to 100)
        
    Returns:
        A dict containing hazard ratio, breakdown probability, covariates, and recommendations.
    """
    if not trajectory:
        return {
            "breakdown_probability_3m": 0.0,
            "hazard_ratio": 1.0,
            "triage_status": "stable",
            "recommendation": "No trajectory history available. Schedule intake assessment.",
            "covariates": {}
        }
        
    # Sort trajectory by date to ensure chronological order
    sorted_traj = sorted(trajectory, key=lambda x: x["date"])
    
    # 1. Covariate: Current Gap
    current_gap = float(sorted_traj[-1].get("score", 0.0))
    
    # 2. Covariate: Gap Velocity (change per 30 days)
    gap_velocity = 0.0
    if len(sorted_traj) >= 2:
        last = sorted_traj[-1]
        prev = sorted_traj[-2]
        
        d1 = parse_date(last["date"])
        d2 = parse_date(prev["date"])
        delta_days = (d1 - d2).days
        
        if delta_days > 0:
            change = float(last.get("score", 0.0)) - float(prev.get("score", 0.0))
            # Normalize to 30 days velocity
            gap_velocity = (change / delta_days) * 30.0
            
    # 3. Covariate: Red Zone Duration (accumulated days above threshold)
    # We estimate this by checking contiguous red-zone items in the trajectory
    red_days = 0
    red_threshold = 8.0 # Gap above 8 is considered red/high strain
    
    for i in range(len(sorted_traj)):
        point = sorted_traj[i]
        if float(point.get("score", 0.0)) >= red_threshold:
            # Estimate days since last point or since start of red zone
            if i > 0:
                d1 = parse_date(point["date"])
                d2 = parse_date(sorted_traj[i-1]["date"])
                red_days += (d1 - d2).days
            else:
                # Baseline 7 days if starting in red
                red_days += 7
                
    # 4. Covariate: Reserves (normalized 0-1)
    reserves_factor = caregiver_capacity / 100.0
    
    # Calculate hazard logit
    # HR = exp(B1*X1 + B2*X2 + B3*(X3/10) - B4*X4)
    # Clamp inputs to avoid extreme math underflow/overflow
    clamped_gap = max(-20.0, min(current_gap, 30.0))
    clamped_velocity = max(-10.0, min(gap_velocity, 15.0))
    clamped_red_factor = min(red_days / 10.0, 9.0)
    
    logit = (
        BETA_CURRENT_GAP * clamped_gap
        + BETA_VELOCITY * clamped_velocity
        + BETA_RED_DAYS * clamped_red_factor
        - BETA_RESERVES * reserves_factor
    )
    
    hazard_ratio = math.exp(logit)
    
    # P(Breakdown) = 1.0 - S0^(HR)
    survival_prob = math.pow(BASELINE_SURVIVAL_90D, hazard_ratio)
    breakdown_prob = 1.0 - survival_prob
    
    # Formatting outputs
    breakdown_prob = max(0.0, min(breakdown_prob, 1.0))
    
    # Clinical Triage Status determination
    if breakdown_prob >= 0.55:
        status = "critical_risk"
        recommendation = (
            "🔴 CRITICAL ALERT: Extremely high burnout risk within 90 days. "
            "1. Initiate immediate caregiver respite service. "
            "2. Deploy local ASHA support checks within 48 hours. "
            "3. Refer caregiver to local psychological counseling (Silver Linings Pune)."
        )
    elif breakdown_prob >= 0.25:
        status = "vulnerable"
        recommendation = (
            "🟡 VULNERABLE: Elevated burnout risk. "
            "1. Assign educational caregiver stress modules. "
            "2. Schedule ASHA field check-in within 14 days. "
            "3. Optimize home care setup to reduce demand peaks."
        )
    else:
        status = "stable"
        recommendation = (
            "🟢 STABLE: Low risk. Continue scheduled monthly assessments and routine monitoring."
        )
        
    return {
        "breakdown_probability_3m": round(breakdown_prob, 4),
        "hazard_ratio": round(hazard_ratio, 3),
        "triage_status": status,
        "recommendation": recommendation,
        "covariates": {
            "current_gap": round(current_gap, 2),
            "gap_velocity_30d": round(gap_velocity, 2),
            "accumulated_red_days": red_days,
            "caregiver_capacity": round(caregiver_capacity, 1)
        }
    }
