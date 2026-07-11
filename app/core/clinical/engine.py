import math
import json
import os
from typing import Dict, Any, List, Tuple, Optional
from app.core.clinical.registry import INSTRUMENTS, DEFAULT_DOMAIN_WEIGHTS
from app.core.clinical.interfaces import ScoringEngine

ENGINE_VERSION = "1.0.0"
WEIGHTS_VERSION = "expert_v1"
NORM_VERSION = "1.0.0"
CALIBRATION_VERSION = "1.3.0"


# ==========================================
# 1. Classical Test Theory (CTT) Engine
# ==========================================

class CTTEngine(ScoringEngine):
    """
    Classical Test Theory (CTT) Scoring Engine.
    Conforms to the ScoringEngine protocol.
    Scores assessments by normalizing raw scale responses to a unified 0-100 ruler.
    """
    def __init__(
        self,
        domain_weights: Dict[str, float] = None,
        frailty_k: float = 0.3,
        red_threshold: float = 25.0
    ):
        self.domain_weights = domain_weights or DEFAULT_DOMAIN_WEIGHTS
        self.frailty_k = frailty_k
        self.red_threshold = red_threshold
        
        # Verify domain weights sum to 1.0
        if not math.isclose(sum(self.domain_weights.values()), 1.0, rel_tol=1e-5):
            raise ValueError("Scoring weights registry config must sum exactly to 1.0.")

    def score(
        self,
        raw_results: Dict[str, float],
        cfs_score: int,
        phq2_score: float = None,
        historical_gaps: Dict[str, Any] = None,
        care_setup: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Executes CTT scoring over patient raw results and modifiers.
        """
        # Normalize raw values to 0-100 percentiles
        normalized = {}
        for code, raw in raw_results.items():
            if code in INSTRUMENTS:
                normalized[code] = self.normalize_raw(raw, code)

        # Global frailty demand modifier (CFS)
        # CFS ranges from 1 to 9. Normalize to 0-100 scale: (cfs - 1)/8 * 100
        cfs_norm = ((cfs_score - 1) / 8.0) * 100.0 if 1 <= cfs_score <= 9 else 0.0
        frailty_factor = 1.0 + (self.frailty_k * (cfs_norm / 100.0))

        # Capacity phq2 modifier if provided
        depression_factor = 1.0
        if phq2_score is not None:
            # PHQ2 ranges from 0 to 6. Normalize: (phq2 / 6.0) * 100
            phq2_norm = (phq2_score / 6.0) * 100.0
            depression_factor = 1.0 - (0.2 * (phq2_norm / 100.0))

        # Care Setup demand multipliers
        locale = (care_setup.get("locale") or "urban") if care_setup else "urban"
        tier = (care_setup.get("infrastructure_tier") or "standard_home") if care_setup else "standard_home"

        resource_multipliers = {
            ("urban", "standard_home"): 1.0,
            ("rural", "standard_home"): 1.20,
            ("urban", "home_ward"): 1.30,
            ("rural", "home_ward"): 1.50,
            ("urban", "home_icu"): 1.70,
            ("rural", "home_icu"): 2.0
        }
        safety_multipliers = {
            ("urban", "standard_home"): 1.0,
            ("rural", "standard_home"): 1.15,
            ("urban", "home_ward"): 1.25,
            ("rural", "home_ward"): 1.40,
            ("urban", "home_icu"): 1.60,
            ("rural", "home_icu"): 1.80
        }
        resource_mult = resource_multipliers.get((locale, tier), 1.0)
        safety_mult = safety_multipliers.get((locale, tier), 1.0)

        domains = ["physical", "medical", "cognitive_behavioral", "safety", "psychosocial", "resource"]
        demand_vals = {d: [] for d in domains}
        supply_vals = {d: [] for d in domains}

        # Route normalized values to corresponding domain lists
        for code, norm_score in normalized.items():
            config = INSTRUMENTS[code]
            if config.get("global_modifier", False):
                continue
                
            side = config["side"]
            for dom, weight in config["domains"].items():
                if side == "demand":
                    scaled_demand = self.clamp(norm_score * frailty_factor, 0.0, 100.0)
                    demand_vals[dom].append((scaled_demand, weight))
                else:
                    # supply-side direct score represents load, so capacity is 100 - load
                    capacity = (100.0 - norm_score) * depression_factor
                    scaled_capacity = self.clamp(capacity, 0.0, 100.0)
                    supply_vals[dom].append((scaled_capacity, weight))

        calculated_domains = []
        domain_gaps = {}
        red_domains = []

        for dom in domains:
            has_demand = len(demand_vals[dom]) > 0
            has_supply = len(supply_vals[dom]) > 0

            # Missing Data Policy: Carry forward last recorded historical values if empty
            if not has_demand and not has_supply and historical_gaps and dom in historical_gaps:
                hist = historical_gaps[dom]
                d_score = hist.get("demand", 0.0)
                c_score = hist.get("capacity", 100.0)
                gap = hist.get("gap", d_score - c_score)
                zone = hist.get("zone", "green")
                stale = True
            else:
                stale = False
                # Calculate Demand_d
                if has_demand:
                    total_w = sum(w for _, w in demand_vals[dom])
                    d_score = sum(val * w for val, w in demand_vals[dom]) / total_w if total_w > 0 else 0.0
                else:
                    d_score = 0.0

                # Apply environmental care setup demand multipliers
                if dom == "safety":
                    d_score = self.clamp(d_score * safety_mult, 0.0, 100.0)
                elif dom == "resource":
                    d_score = self.clamp(d_score * resource_mult, 0.0, 100.0)


                # Calculate Capacity_d
                if has_supply:
                    total_w = sum(w for _, w in supply_vals[dom])
                    c_score = sum(val * w for val, w in supply_vals[dom]) / total_w if total_w > 0 else 100.0
                else:
                    c_score = 100.0

                gap = d_score - c_score
                
                # Zone thresholds
                if gap > self.red_threshold:
                    zone = "red"
                elif gap > 0.0:
                    zone = "amber"
                else:
                    zone = "green"

            domain_gaps[dom] = gap
            if zone == "red":
                red_domains.append(dom)

            calculated_domains.append({
                "key": dom,
                "demand": round(d_score, 2),
                "capacity": round(c_score, 2),
                "gap": round(gap, 2),
                "zone": zone,
                "is_two_dimensional": (dom == "psychosocial"),
                "stale": stale
            })

        # Calculate Overall Gap Index
        overall_gap = sum(domain_gaps[dom] * self.domain_weights[dom] for dom in domains)
        overall_gap = round(overall_gap, 2)

        # Apply RED zone override if any domain is in the red zone
        if len(red_domains) > 0:
            overall_zone = "red"
        elif overall_gap > 0.0:
            overall_zone = "amber"
        else:
            overall_zone = "green"

        return {
            "overall_gap_index": overall_gap,
            "zone": overall_zone,
            "domains": calculated_domains,
            "red_domains": red_domains,
            "engine_version": ENGINE_VERSION,
            "weights_version": WEIGHTS_VERSION,
            "norm_version": NORM_VERSION
        }

    def normalize_raw(self, raw: float, instrument_code: str) -> float:
        config = INSTRUMENTS.get(instrument_code)
        if not config:
            raise ValueError(f"Instrument '{instrument_code}' is not registered.")
            
        min_val, max_val = config["native_range"]
        method = config.get("normalization_method", "linear")
        
        if method == "linear":
            pct = ((raw - min_val) / (max_val - min_val)) * 100.0
        elif method == "piecewise_anchored":
            pct = self.interpolate_anchors(raw, config.get("anchors", []))
        else:
            pct = 0.0
            
        pct = self.clamp(pct, 0.0, 100.0)
        if config["direction"] == "inverse":
            pct = 100.0 - pct
        return pct

    def interpolate_anchors(self, raw: float, anchors: List[tuple]) -> float:
        if not anchors:
            return 0.0
        sorted_anchors = sorted(anchors, key=lambda x: x[0])
        
        if raw <= sorted_anchors[0][0]:
            return float(sorted_anchors[0][1])
        if raw >= sorted_anchors[-1][0]:
            return float(sorted_anchors[-1][1])
            
        for i in range(len(sorted_anchors) - 1):
            x1, y1 = sorted_anchors[i]
            x2, y2 = sorted_anchors[i+1]
            if x1 <= raw <= x2:
                return float(y1 + (raw - x1) * (y2 - y1) / (x2 - x1))
        return 0.0

    def clamp(self, val: float, min_val: float, max_val: float) -> float:
        return max(min_val, min(val, max_val))

def normalize(raw: float, instrument_code: str) -> float:
    return CTTEngine().normalize_raw(raw, instrument_code)

def compute_gap_index(
    raw_results: Dict[str, float],
    domain_weights: Dict[str, float] = None,
    frailty_k: float = 0.3,
    depression_k: float = 0.2,
    red_threshold_ctt: float = 25.0,
    historical_gaps: Dict[str, Any] = None,
    cat_results: Dict[str, Any] = None,
    care_setup: Dict[str, Any] = None
) -> Dict[str, Any]:
    cfs_val = raw_results.get("CFS", 3.0)
    cfs_score = int(cfs_val)
    phq2_score = float(raw_results.get("PHQ2")) if "PHQ2" in raw_results else None
    
    cleaned_results = {k: v for k, v in raw_results.items() if k not in ["CFS", "PHQ2"]}
    engine = CTTEngine(domain_weights=domain_weights, frailty_k=frailty_k, red_threshold=red_threshold_ctt)
    return engine.score(cleaned_results, cfs_score=cfs_score, phq2_score=phq2_score, historical_gaps=historical_gaps, care_setup=care_setup)




# ==========================================
# 2. Rasch / IRT (Polytomous PCM) Math Library (Preserved for v2)
# ==========================================

def pcm_probabilities(theta: float, difficulty: float, thresholds: List[float]) -> List[float]:
    scores = [0.0]
    accum = 0.0
    for tau in thresholds:
        accum += (theta - difficulty - tau)
        scores.append(accum)
        
    exp_scores = []
    for s in scores:
        try:
            exp_scores.append(math.exp(s))
        except OverflowError:
            exp_scores.append(float('inf'))
            
    sum_exp = sum(exp_scores)
    if sum_exp == 0.0 or math.isinf(sum_exp):
        max_idx = scores.index(max(scores))
        probs = [0.0] * len(scores)
        probs[max_idx] = 1.0
        return probs
        
    return [val / sum_exp for val in exp_scores]

def item_fisher_information(theta: float, difficulty: float, thresholds: List[float]) -> float:
    probs = pcm_probabilities(theta, difficulty, thresholds)
    mean_resp = sum(k * p for k, p in enumerate(probs))
    var_resp = sum((k**2) * p for k, p in enumerate(probs)) - (mean_resp**2)
    return max(var_resp, 0.0)

def estimate_theta_eap(responses: Dict[str, int], item_params: Dict[str, Any], grid_step: float = 0.1) -> Tuple[float, float]:
    nodes = [round(-4.0 + i * grid_step, 2) for i in range(int(8.0 / grid_step) + 1)]
    
    prior_densities = []
    for node in nodes:
        prior_densities.append(math.exp(-0.5 * node**2) / math.sqrt(2 * math.pi))
        
    posteriors = []
    for idx, node in enumerate(nodes):
        likelihood = 1.0
        for item_id, resp in responses.items():
            if item_id in item_params:
                p = item_params[item_id]
                probs = pcm_probabilities(node, p["difficulty"], p["thresholds"])
                if 0 <= resp < len(probs):
                    likelihood *= probs[resp]
        posteriors.append(likelihood * prior_densities[idx])
        
    sum_post = sum(posteriors)
    if sum_post < 1e-12:
        return 0.0, 1.0
        
    mean_theta = sum(node * post for node, post in zip(nodes, posteriors)) / sum_post
    var_theta = sum(((node - mean_theta)**2) * post for node, post in zip(nodes, posteriors)) / sum_post
    return round(mean_theta, 3), round(math.sqrt(var_theta), 3)

def select_next_item(
    theta_est: float,
    administered: List[str],
    item_params: Dict[str, Any],
    side_filter: str = None
) -> str:
    best_item = None
    max_info = -1.0
    
    for item_id, p in item_params.items():
        if item_id in administered:
            continue
        if side_filter and p.get("side") != side_filter:
            continue
            
        info = item_fisher_information(theta_est, p["difficulty"], p["thresholds"])
        if info > max_info:
            max_info = info
            best_item = item_id
            
    return best_item

def get_calibrated_parameters(version: str = "v1") -> Dict[str, Any]:
    """Load and cache the versioned parameters JSON artifact."""
    dir_path = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(dir_path, "parameters", f"geriatric_{version}.json")
    
    if not os.path.exists(file_path):
        file_path = os.path.join(os.getcwd(), "app", "core", "clinical", "parameters", f"geriatric_{version}.json")
        
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Calibrated parameter file not found: {file_path}")
        
    with open(file_path, "r") as f:
        data = json.load(f)
        
    return data
