import json
from typing import Any

import pytest

from dispatch_assistant.tools import Session


@pytest.fixture(scope="module")
def session() -> Session:
    s = Session()
    s.solve("base")
    return s


def test_results_are_json_serializable(session: Session) -> None:
    json.dumps(session.get_data())
    json.dumps(session.explain_duals("run_0"))
    json.dumps(session.explain_duals("run_0", 42))


def test_set_parameter_and_reset() -> None:
    s = Session()
    out = s.set_parameter("fuel_prices.gas", 70)
    assert out == {"path": "fuel_prices.gas", "old_value": 35.0, "new_value": 70.0}
    assert s.get_data("fuel_prices.gas") == 70
    s.reset()
    assert s.get_data("fuel_prices.gas") == 35.0


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({"path": "fuel_prices.oil", "value": 3}, "Unknown path"),
        ({"path": "generators.A_ccgt.zone", "value": 1}, "not a modifiable numeric parameter"),
        ({"path": "co2_price", "value": -5}, "greater than or equal to 0"),
        ({"path": "generators.A_ccgt.efficiency", "value": 1.5}, "between 0 and 1"),
    ],
)
def test_set_parameter_errors_are_returned(args: dict[str, Any], expected: str) -> None:
    result = Session().call("set_parameter", args)
    assert expected in result["error"]


def test_call_reports_unknown_tool_and_bad_arguments() -> None:
    s = Session()
    assert "Unknown tool" in s.call("delete_everything", {})["error"]
    assert "error" in s.call("set_parameter", {"chemin": "co2_price"})


def test_gas_price_doubling_raises_prices() -> None:
    s = Session()
    s.solve("base")
    s.set_parameter("fuel_prices.gas", 70)
    s.solve("gas price x2")
    diff = s.compare_runs("run_0", "run_1")
    assert diff["total_cost_meur"]["delta"] > 0
    assert all(diff["prices_eur_per_mwh"][z]["mean"]["delta"] > 0 for z in "ABC")


def test_nuclear_closure_warns_about_shedding() -> None:
    s = Session()
    s.set_parameter("generators.B_nuclear.capacity", 0)
    result = s.solve("no nuclear in zone B")
    assert any("Unserved energy" in w for w in result["warnings"])


def test_explain_hour_names_price_setter(session: Session) -> None:
    explanation = session.explain_duals("run_0", 43)
    zone_b = explanation["zones"]["B"]
    assert "B_ocgt" in zone_b["price_setter"]
    assert zone_b["price"] == pytest.approx(139.6, abs=0.1)


def test_explain_duals_uses_the_scenario_of_the_run() -> None:
    s = Session()
    s.solve("base")
    s.set_parameter("generators.B_ocgt.capacity", 0)
    # The current scenario has changed, but the explanation is about run_0.
    assert s.explain_duals("run_0", 43)["zones"]["B"]["thermal_units"][2]["capacity_mw"] == 2000


def test_infeasible_run_cannot_be_explained() -> None:
    s = Session()
    s.add_constraint({"type": "must_run", "unit": "C_coal", "min_mw": 6000})
    s.add_constraint({"type": "co2_cap", "max_tonnes": 100_000})
    assert s.solve()["status"] == "infeasible"
    assert "infeasible" in s.call("explain_duals", {"run_id": "run_0"})["error"]
