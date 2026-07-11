import pytest
import math
from app.core.clinical.engine import (
    normalize,
    compute_gap_index,
    pcm_probabilities,
    item_fisher_information,
    estimate_theta_eap,
    select_next_item
)

def test_normalization_strategies():
    # 1. Linear inverse normalization (Barthel)
    assert normalize(100.0, "BARTHEL") == 0.0
    assert normalize(0.0, "BARTHEL") == 100.0
    assert normalize(50.0, "BARTHEL") == 50.0

    # 2. Linear direct normalization (Morse)
    assert normalize(0.0, "MORSE") == 0.0
    assert normalize(125.0, "MORSE") == 100.0
    assert normalize(62.5, "MORSE") == 50.0

    # 3. Piecewise anchored direct normalization (ZBI12)
    assert normalize(0.0, "ZBI12") == 0.0
    assert normalize(10.0, "ZBI12") == 20.0
    assert normalize(15.0, "ZBI12") == 35.0
    assert normalize(20.0, "ZBI12") == 50.0
    assert normalize(48.0, "ZBI12") == 100.0

def test_frailty_multiplier_demand():
    raw_results = {
        "BARTHEL": 50.0,
        "CFS": 9.0
    }
    res = compute_gap_index(raw_results, frailty_k=0.3)
    physical_dom = next(d for d in res["domains"] if d["key"] == "physical")
    assert physical_dom["demand"] == 65.0

def test_caregiver_depression_multiplier_capacity():
    raw_results = {
        "ZBI12": 0.0,
        "PHQ2": 6.0
    }
    res = compute_gap_index(raw_results, depression_k=0.2)
    psychosocial_dom = next(d for d in res["domains"] if d["key"] == "psychosocial")
    assert psychosocial_dom["capacity"] == 80.0

def test_single_domain_red_override():
    custom_weights = {
        "physical": 0.1,
        "medical": 0.1,
        "cognitive_behavioral": 0.1,
        "safety": 0.1,
        "psychosocial": 0.5,
        "resource": 0.1
    }
    raw_results = {
        "BARTHEL": 20.0,
        "MCSI": 13.0,
        "ZBI12": 0.0
    }
    # Using the CTT threshold keyword argument name
    res = compute_gap_index(raw_results, domain_weights=custom_weights, red_threshold_ctt=25.0)
    assert "physical" in res["red_domains"]
    assert res["zone"] == "red"

# ==========================================
# 3. Rasch / IRT (Phase 1) Scoring Tests
# ==========================================

def test_pcm_probabilities_calculation():
    probs = pcm_probabilities(theta=0.0, difficulty=0.0, thresholds=[0.0])
    assert len(probs) == 2
    assert math.isclose(probs[0], 0.5)
    assert math.isclose(probs[1], 0.5)

    probs_high = pcm_probabilities(theta=2.0, difficulty=0.0, thresholds=[0.0])
    assert probs_high[1] > probs_high[0]

def test_item_fisher_information_pcm():
    info = item_fisher_information(theta=0.0, difficulty=0.0, thresholds=[0.0])
    assert math.isclose(info, 0.25)

def test_estimate_theta_eap_numerical():
    item_params = {
        "item_1": {"difficulty": 0.0, "thresholds": [0.0], "side": "demand"},
        "item_2": {"difficulty": 1.0, "thresholds": [0.0], "side": "demand"}
    }
    
    responses = {
        "item_1": 1,
        "item_2": 1
    }
    theta, se = estimate_theta_eap(responses, item_params)
    assert theta > 0.0
    assert se > 0.0

def test_select_next_item_mfi():
    item_params = {
        "easy_item": {"difficulty": -2.0, "thresholds": [0.0], "side": "demand"},
        "hard_item": {"difficulty": 2.0, "thresholds": [0.0], "side": "demand"}
    }
    
    selected = select_next_item(theta_est=2.0, administered=[], item_params=item_params)
    assert selected == "hard_item"
