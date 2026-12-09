import numpy as np
import pytest

from dispatch_assistant.data import ZONES, base_scenario, marginal_cost
from dispatch_assistant.model import Run, solve


@pytest.fixture(scope="module")
def base_run() -> Run:
    return solve(base_scenario())


def test_base_case_is_optimal_without_shedding(base_run: Run) -> None:
    assert base_run.optimal
    assert all(a.sum() == pytest.approx(0, abs=1e-6) for a in base_run.shedding.values())


def test_energy_balance_holds(base_run: Run) -> None:
    s = base_scenario()
    p = s.params
    supply = (
        sum(base_run.generation[g].sum() for g in p["generators"])
        + sum(base_run.renewable_used[r].sum() for r in p["renewables"])
        + sum((base_run.discharge[x] - base_run.charge[x]).sum() for x in p["storage"])
    )
    demand = sum(s.demand(z).sum() for z in ZONES)
    assert supply == pytest.approx(demand, rel=1e-6)


def test_prices_lie_between_cheapest_and_voll(base_run: Run) -> None:
    p = base_scenario().params
    cheapest = min(marginal_cost(p, g) for g in p["generators"])
    for prices in base_run.prices.values():
        assert prices.min() >= cheapest - 1e-6 or prices.min() == pytest.approx(0, abs=1e-6)
        assert prices.max() <= p["voll"] + 1e-6


def test_uncongested_lines_equalize_prices(base_run: Run) -> None:
    p = base_scenario().params
    for line, lp in p["lines"].items():
        free = base_run.line_shadow[line] <= 1e-6
        gap = np.abs(base_run.prices[lp["from"]] - base_run.prices[lp["to"]])
        assert np.all(gap[free] < 1e-4)


def test_congestion_rent_equals_price_spread(base_run: Run) -> None:
    p = base_scenario().params
    for line, lp in p["lines"].items():
        spread = np.abs(base_run.prices[lp["to"]] - base_run.prices[lp["from"]])
        np.testing.assert_allclose(base_run.line_shadow[line], spread, atol=1e-4)


def test_cost_increases_with_gas_price(base_run: Run) -> None:
    s = base_scenario()
    s.params["fuel_prices"]["gas"] *= 2
    run = solve(s)
    assert run.total_cost > base_run.total_cost


def test_binding_co2_cap_has_positive_shadow_price(base_run: Run) -> None:
    s = base_scenario()
    s.constraints.append({"type": "co2_cap", "max_tonnes": 0.97 * base_run.emissions})
    run = solve(s)
    assert run.optimal
    assert run.emissions <= 0.97 * base_run.emissions + 1
    assert run.constraint_duals[0]["shadow_price"] > 0


def test_incompatible_constraints_are_infeasible() -> None:
    s = base_scenario()
    s.constraints += [
        {"type": "must_run", "unit": "C_coal", "min_mw": 6000},
        {"type": "co2_cap", "max_tonnes": 100_000},
    ]
    assert solve(s).status == "infeasible"


def test_unknown_constraint_is_invalid() -> None:
    s = base_scenario()
    s.constraints.append({"type": "nope"})
    run = solve(s)
    assert run.status == "invalid"
    assert "Valid types" in run.message
