import math
import pytest

from app.core.clinical.matching import (
    aggregate_team_capacity,
    score_fit,
    evaluate_ladder,
)
from app.core.clinical.settings import DOMAINS, resolve_setting


# ------------------------------------------------------------------
# Team aggregation (noisy-OR reliability)
# ------------------------------------------------------------------

def _uniform_capacity(value):
    return {d: value for d in DOMAINS}


def test_noisy_or_two_caregivers_beats_each_alone():
    # Two moderate caregivers should cover a domain better than either alone,
    # with diminishing returns (never exceeding 100).
    team = [
        {"availability": 1.0, "capacity": _uniform_capacity(60.0)},
        {"availability": 1.0, "capacity": _uniform_capacity(60.0)},
    ]
    agg = aggregate_team_capacity(team)
    # 100 * (1 - 0.4 * 0.4) = 100 * 0.84 = 84
    assert math.isclose(agg["capacity"]["physical"], 84.0, rel_tol=1e-6)
    assert agg["capacity"]["physical"] <= 100.0


def test_availability_scales_coverage_probability():
    # A half-available caregiver contributes half its coverage probability.
    team = [{"availability": 0.5, "capacity": _uniform_capacity(80.0)}]
    agg = aggregate_team_capacity(team)
    # p = 0.5 * 0.8 = 0.4 -> capacity = 40
    assert math.isclose(agg["capacity"]["medical"], 40.0, rel_tol=1e-6)


def test_single_caregiver_is_fragile_and_discounted():
    solo = [{"availability": 1.0, "capacity": _uniform_capacity(70.0)}]
    duo = [
        {"availability": 1.0, "capacity": _uniform_capacity(70.0)},
        {"availability": 1.0, "capacity": _uniform_capacity(70.0)},
    ]
    agg_solo = aggregate_team_capacity(solo)
    agg_duo = aggregate_team_capacity(duo)
    # Solo has higher fragility than the redundant duo.
    assert agg_solo["fragility"]["safety"] > agg_duo["fragility"]["safety"]
    # Fragility discount is a haircut in (0.75, 1.0].
    assert 0.75 <= agg_solo["fragility_discount"]["safety"] <= 1.0


# ------------------------------------------------------------------
# Setting-adjusted fit
# ------------------------------------------------------------------

def test_higher_acuity_raises_effective_demand():
    demand = _uniform_capacity(50.0)
    team = [{"availability": 1.0, "capacity": _uniform_capacity(80.0)}]

    basic = score_fit(demand, team, "home_basic", "urban")
    icu = score_fit(demand, team, "home_icu", "urban")

    basic_med = next(d for d in basic["domains"] if d["key"] == "medical")
    icu_med = next(d for d in icu["domains"] if d["key"] == "medical")
    # Home ICU amplifies medical demand (lambda 1.75 > 1.0).
    assert icu_med["effective_demand"] > basic_med["effective_demand"]


def test_rural_friction_lowers_effective_capacity():
    demand = _uniform_capacity(40.0)
    team = [{"availability": 1.0, "capacity": _uniform_capacity(80.0)}]

    urban = score_fit(demand, team, "home_ward", "urban")
    rural = score_fit(demand, team, "home_ward", "rural")

    u_res = next(d for d in urban["domains"] if d["key"] == "resource")
    r_res = next(d for d in rural["domains"] if d["key"] == "resource")
    # Resource is the most friction-sensitive domain; rural must be lower.
    assert r_res["effective_capacity"] < u_res["effective_capacity"]


def test_capability_floor_gate_forces_red():
    # Weak team cannot clear the home-ICU medical floor (phi = 75) -> red,
    # regardless of a modest numeric gap.
    demand = _uniform_capacity(30.0)
    weak_team = [{"availability": 1.0, "capacity": _uniform_capacity(40.0)}]
    fit = score_fit(demand, weak_team, "home_icu", "urban")
    med = next(d for d in fit["domains"] if d["key"] == "medical")
    assert med["floor_breached"] is True
    assert med["zone"] == "red"
    assert "medical" in fit["floor_breaches"]


def test_escalation_risk_monotonic_in_demand():
    team = [{"availability": 1.0, "capacity": _uniform_capacity(70.0)}]
    low = score_fit(_uniform_capacity(20.0), team, "home_assisted", "urban")
    high = score_fit(_uniform_capacity(95.0), team, "home_assisted", "urban")
    assert (
        high["escalation_risk"]["probability"]
        > low["escalation_risk"]["probability"]
    )
    assert 0.0 <= low["escalation_risk"]["probability"] <= 1.0


def test_strong_team_low_demand_is_green_and_low_risk():
    demand = _uniform_capacity(20.0)
    team = [
        {"availability": 1.0, "capacity": _uniform_capacity(95.0)},
        {"availability": 1.0, "capacity": _uniform_capacity(90.0)},
    ]
    fit = score_fit(demand, team, "home_basic", "urban")
    assert fit["zone"] == "green"
    assert fit["escalation_risk"]["band"] == "low"
    assert fit["fit_index"] > 90.0


# ------------------------------------------------------------------
# Least-restrictive-setting recommender
# ------------------------------------------------------------------

def test_ladder_recommends_lower_ceiling_for_weak_team():
    demand = _uniform_capacity(55.0)
    weak_team = [{"availability": 1.0, "capacity": _uniform_capacity(55.0)}]
    strong_team = [
        {"availability": 1.0, "capacity": _uniform_capacity(95.0)},
        {"availability": 1.0, "capacity": _uniform_capacity(92.0)},
    ]
    weak = evaluate_ladder(demand, weak_team, "rural")
    strong = evaluate_ladder(demand, strong_team, "urban")

    def rank(level):
        from app.core.clinical.settings import ACUITY_LADDER
        return ACUITY_LADDER[level]["rank"] if level else -1

    # The stronger, urban team can sustain at least as intensive a setting.
    assert rank(strong["max_sustainable_setting"]) >= rank(weak["max_sustainable_setting"])
    assert len(weak["rungs"]) == 4


def test_resolve_setting_validates_inputs():
    resolve_setting("home_icu", "rural")  # ok
    with pytest.raises(ValueError):
        resolve_setting("space_station", "urban")
    with pytest.raises(ValueError):
        resolve_setting("home_icu", "moon")
