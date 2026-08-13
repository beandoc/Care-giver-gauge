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

    # 4. Piecewise anchored direct normalization (ZBI22)
    assert normalize(0.0, "ZBI22") == 0.0
    assert normalize(21.0, "ZBI22") == 20.0
    assert normalize(40.0, "ZBI22") == 50.0
    assert normalize(60.0, "ZBI22") == 80.0
    assert normalize(88.0, "ZBI22") == 100.0

    # 5. Piecewise anchored direct normalization (CSAQ)
    assert normalize(0.0, "CSAQ") == 0.0
    assert normalize(5.0, "CSAQ") == 25.0
    assert normalize(10.0, "CSAQ") == 60.0
    assert normalize(18.0, "CSAQ") == 100.0

    # 6. Linear inverse normalization (KATZ)
    assert normalize(6.0, "KATZ") == 0.0
    assert normalize(0.0, "KATZ") == 100.0
    assert normalize(3.0, "KATZ") == 50.0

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

def test_partial_submission_carries_forward_missing_side_from_history():
    # Only a demand-side (BARTHEL) instrument is submitted for "physical" this
    # round; no supply-side instrument touches "physical". Historical capacity
    # for "physical" should be carried forward instead of defaulting to 100
    # (full capacity), which would silently erase a previously recorded strain.
    historical_gaps = {
        "physical": {"demand": 40.0, "capacity": 30.0, "gap": 10.0, "zone": "amber"}
    }
    raw_results = {"BARTHEL": 50.0}  # physical demand only, no supply instrument
    res = compute_gap_index(raw_results, historical_gaps=historical_gaps)
    physical_dom = next(d for d in res["domains"] if d["key"] == "physical")

    assert physical_dom["capacity"] == 30.0
    assert physical_dom["stale"] is True
    # Fresh demand this round should still be used, not the historical demand.
    assert physical_dom["demand"] != 40.0


def test_partial_submission_with_no_history_falls_back_to_default():
    # No historical data at all: falls back to the neutral defaults, same as
    # before the fix.
    raw_results = {"BARTHEL": 50.0}
    res = compute_gap_index(raw_results)
    physical_dom = next(d for d in res["domains"] if d["key"] == "physical")

    assert physical_dom["capacity"] == 100.0
    assert physical_dom["stale"] is False


def test_domain_weights_missing_key_raises_value_error():
    incomplete_weights = {
        "physical": 0.2,
        "medical": 0.2,
        "cognitive_behavioral": 0.2,
        "safety": 0.2,
        "psychosocial": 0.2,
        # "resource" key omitted, but remaining weights still sum to 1.0
    }
    with pytest.raises(ValueError):
        compute_gap_index({"BARTHEL": 50.0}, domain_weights=incomplete_weights)


def test_out_of_range_cfs_clamps_to_max_frailty_instead_of_disabling_it():
    raw_results_valid_max = {"BARTHEL": 50.0, "CFS": 9.0}
    raw_results_out_of_range = {"BARTHEL": 50.0, "CFS": 15.0}

    res_valid = compute_gap_index(raw_results_valid_max, frailty_k=0.3)
    res_invalid = compute_gap_index(raw_results_out_of_range, frailty_k=0.3)

    physical_valid = next(d for d in res_valid["domains"] if d["key"] == "physical")
    physical_invalid = next(d for d in res_invalid["domains"] if d["key"] == "physical")

    # CFS=15 should clamp to the same effective frailty boost as CFS=9, not
    # fall back to no boost at all.
    assert physical_invalid["demand"] == physical_valid["demand"]


def test_phq4_is_not_registered():
    with pytest.raises(ValueError):
        normalize(6.0, "PHQ4")


def test_new_instruments_scoring():
    raw_results = {
        "KATZ": 3.0,
        "ZBI22": 44.0,
        "CSAQ": 10.0
    }
    # Compute gaps
    res = compute_gap_index(raw_results)
    
    # KATZ has range 0-6. 3.0 raw linear inverse normalized is 50.0.
    # KATZ maps to physical (0.8) and safety (0.2).
    # Since CFS is not provided, frailty_factor = 1.0 (CFS defaults to 3.0, which normalizes to (3-1)/8 * 100 = 25.0, so frailty_factor = 1.0 + 0.3 * 0.25 = 1.075)
    # Wait, let's look at the default CFS value used by compute_gap_index: line 249: cfs_val = raw_results.get("CFS", 3.0).
    # With CFS = 3.0, frailty_factor = 1.0 + 0.3 * (25.0/100.0) = 1.075.
    # Demand for physical from KATZ = min(100.0, 50.0 * 1.075) = 53.75.
    # ZBI22 has raw 44.0. Piecewise anchored maps 44.0 to 50 + (44 - 40) * (80 - 50) / (60 - 40) = 50 + 4 * 30 / 20 = 56.0.
    # ZBI22 is direct supply side, load = 56.0. capacity = 100 - 56 = 44.0.
    # CSAQ has raw 10.0. Piecewise anchored maps 10.0 to 60.0.
    # CSAQ is direct supply side, load = 60.0. capacity = 100 - 60 = 40.0.
    
    # Let's search for physical demand and psychosocial capacity
    physical_dom = next(d for d in res["domains"] if d["key"] == "physical")
    psychosocial_dom = next(d for d in res["domains"] if d["key"] == "psychosocial")
    
    # Physical demand should be around 53.75
    assert math.isclose(physical_dom["demand"], 53.75, abs_tol=0.1)
    # Psychosocial capacity comes from ZBI22 (weight 1.0) and CSAQ (weight 0.7).
    # Wait, ZBI22 is 44.0 capacity, CSAQ is 40.0 capacity.
    # Weight average capacity: (44.0 * 1.0 + 40.0 * 0.7) / (1.0 + 0.7) = (44.0 + 28.0) / 1.7 = 72.0 / 1.7 = 42.35.
    assert math.isclose(psychosocial_dom["capacity"], 42.35, abs_tol=0.1)
