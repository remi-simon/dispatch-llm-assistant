"""The committed benchmark: well formed, and its expected answers reproduced by the solver."""

import pytest

from dispatch_assistant.benchmark import DEFAULT_CASES, FAMILIES, Case, load, reference

CASES = load(DEFAULT_CASES)


def test_cases_are_well_formed() -> None:
    assert len({c.id for c in CASES}) == len(CASES)
    assert {c.family for c in CASES if c.split == "generated"} == set(FAMILIES)
    for c in CASES:
        assert c.checks
        for check in c.checks:
            assert (check.value is None) != (not check.phrases), c.id
        if c.expected_status == "optimal":
            assert c.ops and c.reference_cost_meur is not None, c.id
        if c.expected_status in ("base", "unsupported"):
            assert not c.ops, c.id


def _sample() -> list[Case]:
    """First case of each family: one solve each keeps the test fast."""
    seen: set[str] = set()
    sample = []
    for c in CASES:
        if c.family not in seen:
            seen.add(c.family)
            sample.append(c)
    return sample


@pytest.mark.parametrize("case", _sample(), ids=lambda c: c.id)
def test_references_are_reproduced_by_the_solver(case: Case) -> None:
    ref = reference(case.ops)
    if case.expected_status == "infeasible":
        assert not ref.optimal
        return
    assert ref.optimal
    if case.reference_cost_meur is not None:
        assert ref.cost_meur == pytest.approx(case.reference_cost_meur, abs=1e-3)
