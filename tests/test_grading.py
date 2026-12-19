from typing import Any

import pytest

from dispatch_assistant.benchmark import (
    INFEASIBLE_PHRASES,
    Case,
    count_check,
    number_check,
    text_check,
)
from dispatch_assistant.grading import check_passes, grade, numbers, scenario_matches, ungrounded


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Total cost: €204.81 M", 204.81),
        ("1,175.7 MWh unserved", 1175.7),
        ("coûterait 204,81 M€", 204.81),
        ("16 000 MW", 16000),
        ("16\u202f000 MW", 16000),
        ("a change of −36.75 M€", -36.75),
        ("prices of 76.3 / 87.2 €/MWh", 87.2),
        ("(hour 42) 140 €/MWh", 140),
    ],
)
def test_numbers_reads_english_and_french_notations(text: str, value: float) -> None:
    assert any(abs(x - value) < 1e-9 for x in numbers(text))


def test_numbers_ignore_digits_inside_names() -> None:
    assert numbers("run_1 and CO2 and B_ocgt") == set()


def test_number_check_tolerance() -> None:
    check = number_check("total cost (M€)", 204.8116, 2)
    assert check.value == 204.81
    assert check_passes(check, "The total cost rises to 204.81 M€.")
    assert check_passes(check, "about 205 M€")  # within 0.5%
    assert not check_passes(check, "about 210 M€")
    assert not check_passes(check, "168.06 M€ in the base case")


def test_count_check_is_exact() -> None:
    check = count_check("congested hours", 37)
    assert check_passes(check, "congested in 37 hours")
    assert not check_passes(check, "congested in 38 hours")


def test_changes_are_compared_in_magnitude() -> None:
    check = number_check("cost change", -0.73, 2)
    assert check_passes(check, "The cost falls by 0.73 M€.")


def test_text_check_needs_all_phrases_of_one_group() -> None:
    check = text_check("price setter", [["b_ocgt"], ["ocgt", "zone b"]])
    assert check_passes(check, "The price is set by B_ocgt.")
    assert check_passes(check, "The OCGT in zone B is marginal.")
    assert not check_passes(check, "The OCGT in zone A is marginal.")
    infeasible = text_check("infeasible", INFEASIBLE_PHRASES)
    assert check_passes(infeasible, "This scenario is infeasible: the constraints conflict.")
    assert check_passes(infeasible, "Le problème n'a pas de solution.")


def _case(status: str = "optimal", cost: float | None = 204.8116) -> Case:
    return Case(
        id="c",
        split="generated",
        family="f",
        question="q",
        expected_status=status,  # type: ignore[arg-type]
        reference_cost_meur=cost,
        checks=[number_check("total cost (M€)", 204.81, 2)],
    )


def _run(run_id: str, status: str, cost: float | None) -> dict[str, Any]:
    return {"id": run_id, "status": status, "total_cost_meur": cost}


def test_scenario_is_verified_by_the_objective_value() -> None:
    case = _case()
    assert scenario_matches(case, [_run("run_0", "optimal", 168.06), _run("run_1", "optimal", 204.81162)])
    assert not scenario_matches(case, [_run("run_0", "optimal", 168.06), _run("run_1", "optimal", 199.0)])
    # The base run does not count, even when it has the reference value.
    assert not scenario_matches(case, [_run("run_0", "optimal", 204.8116)])
    infeasible = _case("infeasible", None)
    assert scenario_matches(infeasible, [_run("run_0", "optimal", 168.06), _run("run_1", "infeasible", None)])
    assert scenario_matches(_case("base", None), []) is None


def test_grade() -> None:
    case = _case()
    runs = [_run("run_0", "optimal", 168.06), _run("run_1", "optimal", 204.8116)]
    ok = grade(case, {"answer": "It rises to 204.81 M€.", "stopped": "answer", "runs": runs})
    assert ok.answer_ok and ok.scenario_ok
    wrong = grade(case, {"answer": "It rises to 190 M€.", "stopped": "answer", "runs": runs})
    assert not wrong.answer_ok and "204.81" in wrong.failure
    unfinished = grade(case, {"answer": "204.81", "stopped": "max_steps", "runs": runs})
    assert not unfinished.answer_ok


def test_ungrounded_figures_are_those_no_tool_returned() -> None:
    record = {
        "question": "What if the gas price were 70 €/MWh?",
        "tool_calls": [
            {"name": "set_parameter", "arguments": {"path": "fuel_prices.gas", "value": 70}, "result": {}},
            {"name": "solve", "arguments": {}, "result": {"total_cost_meur": 204.81, "emissions_kt": 954.7}},
        ],
        "answer": "At 70 €/MWh the cost reaches €204.81 M (about 205 M€), emissions 954.7 kt, "
        "a 21.9% increase, on Tuesday at 7 pm (hour 43), i.e. 18,414 t per hour.",
    }
    assert ungrounded(record) == [21.9, 18414]
