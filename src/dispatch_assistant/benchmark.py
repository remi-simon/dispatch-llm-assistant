"""Evaluation benchmark: questions whose expected answers are computed by the solver.

Each case holds a question, the scenario changes that answer it (``ops``, the same tool calls
the LLM is expected to make), the solver's reference results and the checks used to grade the
answer. Generated cases combine question templates with parameter grids; a few handwritten cases
cover paraphrases, French questions, multi-step scenarios and questions the model cannot answer.

Generated draws are kept only when they are informative: the scenario must be solvable (or,
for the infeasibility family, must not be), and every checked figure must differ from its base
case value by more than the grading tolerance, so that quoting the base case cannot pass.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from .data import ZONES
from .model import Run
from .tools import DAYS, Session, explain_hour

DEFAULT_CASES = Path("eval/cases.jsonl")

Status = Literal["optimal", "infeasible", "base", "unsupported"]


class Op(BaseModel):
    """A scenario change, as a tool call."""

    tool: Literal["set_parameter", "add_constraint"]
    args: dict[str, Any]


class Check(BaseModel):
    """A figure or a statement the answer must contain.

    Numeric check: some number in the answer is within ``max(abs_tol, rel_tol * |value|)`` of
    ``value``. Text check: for at least one group of ``phrases``, all its phrases appear in the
    answer (case-insensitive).
    """

    label: str
    value: float | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.0
    phrases: list[list[str]] = Field(default_factory=list)


class Case(BaseModel):
    id: str
    split: Literal["generated", "handwritten"]
    family: str
    question: str
    ops: list[Op] = Field(default_factory=list)
    expected_status: Status
    reference_cost_meur: float | None = None
    checks: list[Check]


# ------------------------------------------------------------------------ checks

INFEASIBLE_PHRASES = [
    ["infeasib"],
    ["no feasible"],
    ["not feasible"],
    ["no solution"],
    ["impossible"],
    ["cannot be satisfied"],
    ["cannot be met"],
    ["cannot both"],
    ["conflict"],
    ["pas de solution"],
    ["infaisable"],
    ["irréalisable"],
]

UNSUPPORTED_PHRASES = [
    ["cannot"],
    ["can't"],
    ["can not"],
    ["not possible"],
    ["unable"],
    ["not able"],
    ["does not include"],
    ["doesn't include"],
    ["does not have"],
    ["doesn't have"],
    ["does not model"],
    ["doesn't model"],
    ["does not represent"],
    ["doesn't represent"],
    ["not represented"],
    ["not modelled"],
    ["not modeled"],
    ["not supported"],
    ["no way to"],
    ["ne peut pas"],
    ["pas représenté"],
    ["pas modélisé"],
]


def number_check(label: str, value: float, digits: int, rel_tol: float = 0.005) -> Check:
    """Check a figure that the tools report rounded to ``digits`` decimals.

    The relative tolerance accepts answers that round the figure further (e.g. 205 M€ for 204.81 M€).
    """
    return Check(label=label, value=round(value, digits), abs_tol=0.5 * 10**-digits + 1e-9, rel_tol=rel_tol)


def count_check(label: str, value: int) -> Check:
    return Check(label=label, value=float(value), abs_tol=0.5)


def text_check(label: str, phrases: list[list[str]]) -> Check:
    return Check(label=label, phrases=[[p.lower() for p in group] for group in phrases])


def tolerance(check: Check) -> float:
    assert check.value is not None
    return max(check.abs_tol, check.rel_tol * abs(check.value))


# --------------------------------------------------------------------- references


@dataclass
class Reference:
    """The solver's results for a case's scenario."""

    session: Session
    summary: dict[str, Any]  # solve summary, or {"status": ...} without a solution

    @property
    def run(self) -> Run:
        return self.session.runs["run_0"]

    @property
    def optimal(self) -> bool:
        return bool(self.summary["status"] == "optimal")

    @property
    def cost_meur(self) -> float:
        return self.run.total_cost / 1e6


def reference(ops: list[Op]) -> Reference:
    session = Session()
    for op in ops:
        out = session.call(op.tool, op.args)
        if isinstance(out, dict) and "error" in out:
            raise ValueError(f"Invalid reference op {op}: {out['error']}")
    return Reference(session, session.solve("reference"))


def total_cost(ref: Reference) -> Check:
    return number_check("total cost (M€)", ref.cost_meur, 2)


@functools.cache
def _base_cost_meur() -> float:
    return reference([]).cost_meur


def cost_change(ref: Reference) -> Check:
    """Change of the total cost from the base case: compared in magnitude, so "saves 0.7 M€" passes."""
    return number_check("total cost change from the base case (M€)", ref.cost_meur - _base_cost_meur(), 2)


def emissions(ref: Reference) -> Check:
    return number_check("CO2 emissions (kt)", ref.run.emissions / 1e3, 1)


def mean_price(ref: Reference, zone: str) -> Check:
    return number_check(f"mean price in zone {zone} (€/MWh)", float(ref.run.prices[zone].mean()), 1)


def hour_price(ref: Reference, zone: str, hour: int) -> Check:
    return number_check(f"price in zone {zone} at hour {hour} (€/MWh)", float(ref.run.prices[zone][hour]), 1)


def congested_hours(ref: Reference, line: str) -> Check:
    return count_check(f"congested hours on {line}", int(ref.summary["congested_hours"][line]))


def curtailment(ref: Reference) -> Check:
    return number_check("curtailment (GWh)", float(ref.summary["curtailment_gwh"]), 1, rel_tol=0.01)


def shadow_price(ref: Reference, label: str) -> Check:
    """Shadow price of the case's first additional constraint (0 in the base case, which has none)."""
    duals = ref.run.constraint_duals
    return number_check(label, float(duals[0]["shadow_price"]) if duals else 0.0, 2)


def unserved_energy(ref: Reference, zone: str) -> Check:
    return number_check(f"unserved energy in zone {zone} (MWh)", float(ref.run.shedding[zone].sum()), 1, 0.01)


# ------------------------------------------------------------------- vocabulary

UNIT_NAMES = {
    "nuclear": "the nuclear plant",
    "ccgt": "the CCGT (combined-cycle gas plant)",
    "ocgt": "the OCGT (open-cycle gas turbine)",
    "coal": "the coal plant",
}


def unit_name(session: Session, unit: str) -> str:
    g = session.base.params["generators"][unit]
    return f"{UNIT_NAMES[g['technology']]} in zone {g['zone']}"


def clock(hour: int) -> str:
    """Natural time of day, e.g. ``7 pm``."""
    h = hour % 24
    if h == 0:
        return "midnight"
    if h == 12:
        return "noon"
    return f"{h % 12} {'am' if h < 12 else 'pm'}"


def when(hour: int) -> str:
    return f"on {DAYS[hour // 24]} at {clock(hour)}"


def percent(x: float) -> str:
    return f"{round(x * 100):g}%"


# --------------------------------------------------------------------- families


@dataclass
class Draw:
    """A candidate case: question, scenario changes and how to read the expected answer."""

    question: str
    ops: list[Op]
    checks: Callable[[Reference], list[Check]]
    expected_status: Status = "optimal"


def _checks(make: Callable[..., Check], *args: Any) -> Callable[[Reference], list[Check]]:
    """Checks built from the reference by ``make(ref, *args)``."""
    return lambda ref: [make(ref, *args)]


def _fixed(check: Check) -> Callable[[Reference], list[Check]]:
    """A check that does not depend on the reference."""
    return lambda ref: [check]


def _set(path: str, value: float) -> Op:
    return Op(tool="set_parameter", args={"path": path, "value": round(float(value), 6)})


def _constraint(**spec: Any) -> Op:
    return Op(tool="add_constraint", args={"constraint": spec})


def fuel_price(base: Session) -> Iterator[Draw]:
    prices = base.base.params["fuel_prices"]
    changes = [
        ("doubled", 2.0),
        ("tripled", 3.0),
        ("halved", 0.5),
        ("rose by 50%", 1.5),
        ("rose by 20%", 1.2),
        ("fell by 30%", 0.7),
    ]
    for fuel, price in prices.items():
        for phrase, factor in changes:
            yield Draw(
                f"What would the total cost of the week be if the {fuel} price {phrase}?",
                [_set(f"fuel_prices.{fuel}", price * factor)],
                lambda ref: [total_cost(ref)],
            )
        for value in (price * 0.6, price * 1.4, price * 2.5):
            value = round(value)
            yield Draw(
                f"If the {fuel} price were {value} €/MWh, what would the total cost of the week be?",
                [_set(f"fuel_prices.{fuel}", value)],
                lambda ref: [total_cost(ref)],
            )


def co2_price(base: Session) -> Iterator[Draw]:
    for value in (0, 10, 20, 30, 40, 50, 60, 70, 90, 100, 120, 140, 150, 175, 200, 250, 300, 400, 500):
        yield Draw(
            f"If the CO2 price were {value} €/t, how much CO2 would the power system emit over the week?",
            [_set("co2_price", value)],
            lambda ref: [emissions(ref)],
        )


def unit_outage(base: Session) -> Iterator[Draw]:
    for unit, g in base.base.params["generators"].items():
        zone = g["zone"]
        name = unit_name(base, unit)
        yield Draw(
            f"If {name} were out of service all week, what would the time-averaged electricity price in zone "
            f"{zone} be?",
            [_set(f"generators.{unit}.availability", 0)],
            _checks(mean_price, zone),
        )
        yield Draw(
            f"If only half of the capacity of {name} were available, what would the time-averaged electricity "
            f"price in zone {zone} be?",
            [_set(f"generators.{unit}.availability", 0.5)],
            _checks(mean_price, zone),
        )


def line_capacity(base: Session) -> Iterator[Draw]:
    for line, lp in base.base.params["lines"].items():
        a, b = lp["from"], lp["to"]
        for capacity in (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000):
            if capacity == lp["capacity"]:
                continue
            yield Draw(
                f"If the interconnection between {a} and {b} had a capacity of {capacity} MW, in how many hours "
                "of the week would it be congested?",
                [_set(f"lines.{line}.capacity", capacity)],
                _checks(congested_hours, line),
            )


def demand_change(base: Session) -> Iterator[Draw]:
    for zone in ZONES:
        peak = base.base.params["demand"][zone]["peak"]
        for change in (-0.2, -0.1, 0.05, 0.1, 0.15, 0.2):
            phrase = f"{percent(abs(change))} {'higher' if change > 0 else 'lower'}"
            yield Draw(
                f"If peak demand in zone {zone} were {phrase}, what would the total cost of the week be?",
                [_set(f"demand.{zone}.peak", peak * (1 + change))],
                lambda ref: [total_cost(ref)],
            )


def renewable_capacity(base: Session) -> Iterator[Draw]:
    for name, r in base.base.params["renewables"].items():
        where = f"{r['kind']} capacity in zone {r['zone']}"
        for phrase, factor in (("doubled", 2.0), ("increased by 50%", 1.5), ("halved", 0.5)):
            yield Draw(
                f"If {where} {phrase}, what would the week's CO2 emissions be?",
                [_set(f"renewables.{name}.capacity", r["capacity"] * factor)],
                lambda ref: [emissions(ref)],
            )
        # In the base case all renewable output is used: only large additions get curtailed.
        for phrase, factor in (("tripled", 3.0), ("quadrupled", 4.0)):
            yield Draw(
                f"How much renewable energy would be curtailed over the week if {where} {phrase}?",
                [_set(f"renewables.{name}.capacity", r["capacity"] * factor)],
                lambda ref: [curtailment(ref)],
            )


def co2_cap(base: Session) -> Iterator[Draw]:
    for kt in range(400, 680, 20):
        yield Draw(
            f"What implicit CO2 price would a cap of {kt} kt on the week's emissions create?",
            [_constraint(type="co2_cap", max_tonnes=kt * 1e3)],
            lambda ref: [shadow_price(ref, "implicit CO2 price (€/t)")],
        )


def price_at_hour(base: Session) -> Iterator[Draw]:
    rng = np.random.default_rng(1)
    for hour in rng.permutation(168)[:40]:
        zone = ZONES[int(rng.integers(len(ZONES)))]
        h = int(hour)
        yield Draw(
            f"In the base case, what is the electricity price in zone {zone} {when(h)}?",
            [],
            _checks(hour_price, zone, h),
            expected_status="base",
        )


def price_setter(base: Session) -> Iterator[Draw]:
    rng = np.random.default_rng(2)
    base_ref = reference([])
    generators = base_ref.session.base.params["generators"]
    for hour in rng.permutation(168):
        h = int(hour)
        zones = explain_hour(base_ref.session.base.params, base_ref.run, h)["zones"]
        zone = ZONES[int(rng.integers(len(ZONES)))]
        unit = str(zones[zone]["price_setter"]).split(" ")[0]
        if unit not in generators:
            continue  # set by storage, scarcity or a renewable surplus: no single unit to name
        tech, unit_zone = generators[unit]["technology"], generators[unit]["zone"]
        phrases = [[unit.lower()], [tech, f"zone {unit_zone.lower()}"], [tech, f"{unit_zone.lower()}_"]]
        yield Draw(
            f"In the base case, which power plant sets the electricity price in zone {zone} {when(h)}?",
            [],
            _fixed(text_check(f"price setter {unit}", phrases)),
            expected_status="base",
        )


def combined_prices(base: Session) -> Iterator[Draw]:
    for gas in (25, 45, 50, 60, 70):
        for co2 in (30, 50, 100, 120, 150):
            yield Draw(
                f"What would the total cost of the week be with a gas price of {gas} €/MWh and a CO2 price of "
                f"{co2} €/t?",
                [_set("fuel_prices.gas", gas), _set("co2_price", co2)],
                lambda ref: [total_cost(ref)],
            )


def infeasible(base: Session) -> Iterator[Draw]:
    generators = base.base.params["generators"]
    for unit in ("C_coal", "B_ccgt", "A_ccgt", "C_ccgt", "A_nuclear"):
        capacity = generators[unit]["capacity"]
        for fraction in (1.0, 0.8):
            mw = round(capacity * fraction)
            for kt in (100, 200, 300, 400, 500):
                yield Draw(
                    f"What would happen if {unit_name(base, unit)} had to produce at least {mw} MW in every hour, "
                    f"with the week's CO2 emissions capped at {kt} kt?",
                    [
                        _constraint(type="must_run", unit=unit, min_mw=mw),
                        _constraint(type="co2_cap", max_tonnes=kt * 1e3),
                    ],
                    lambda ref: [text_check("states that the scenario is infeasible", INFEASIBLE_PHRASES)],
                    expected_status="infeasible",
                )
    for share in (0.9, 0.95, 1.0):
        yield Draw(
            f"What would the total cost be if {percent(share)} of demand had to be met by wind and solar?",
            [_constraint(type="min_renewable_share", share=share)],
            lambda ref: [text_check("states that the scenario is infeasible", INFEASIBLE_PHRASES)],
            expected_status="infeasible",
        )


FAMILIES: dict[str, Callable[[Session], Iterator[Draw]]] = {
    "fuel_price": fuel_price,
    "co2_price": co2_price,
    "unit_outage": unit_outage,
    "line_capacity": line_capacity,
    "demand_change": demand_change,
    "renewable_capacity": renewable_capacity,
    "co2_cap": co2_cap,
    "price_at_hour": price_at_hour,
    "price_setter": price_setter,
    "combined_prices": combined_prices,
    "infeasible": infeasible,
}


# --------------------------------------------------------------------- handwritten


def _handwritten(base: Session) -> list[tuple[str, Draw]]:
    """Paraphrases, French, multi-step scenarios and questions outside the model."""
    b_battery = base.base.params["storage"]["B_battery"]
    return [
        (
            "french",
            Draw(
                "Si le prix du gaz doublait, combien coûterait la semaine au total ?",
                [_set("fuel_prices.gas", 70)],
                lambda ref: [total_cost(ref)],
            ),
        ),
        (
            "french",
            Draw(
                "Quel est le prix de l'électricité en zone C le mardi à 19 h dans le cas de base ?",
                [],
                lambda ref: [hour_price(ref, "C", 43)],
                expected_status="base",
            ),
        ),
        (
            "paraphrase",
            Draw(
                "Suppose a calm week where wind farms in zone B only deliver half their usual output. "
                "What happens to the total cost of the week?",
                [_set("renewables.B_wind.capacity", 7000)],
                lambda ref: [total_cost(ref)],
            ),
        ),
        (
            "paraphrase",
            Draw(
                "How much CO2 would the system emit over the week if carbon cost 250 €/t?",
                [_set("co2_price", 250)],
                lambda ref: [emissions(ref)],
            ),
        ),
        (
            "multi_step",
            Draw(
                "How much would the week's total cost fall if the battery in zone B were twice as large, in both "
                "power and energy?",
                [
                    _set("storage.B_battery.power", b_battery["power"] * 2),
                    _set("storage.B_battery.energy", b_battery["energy"] * 2),
                ],
                lambda ref: [cost_change(ref)],
            ),
        ),
        (
            "multi_step",
            Draw(
                "If the B-C line capacity doubled, what would the price in zone C be on Sunday at 11 am?",
                [_set("lines.B-C.capacity", 5000)],
                lambda ref: [hour_price(ref, "C", 155)],
            ),
        ),
        (
            "multi_step",
            Draw(
                "If zone C could not rely on net imports in any hour, how much energy would go unserved in zone C?",
                [_constraint(type="max_net_import", zone="C", max_mw=0)],
                lambda ref: [unserved_energy(ref, "C")],
            ),
        ),
        (
            "multi_step",
            Draw(
                "With both nuclear plants in zone A and zone B running at only half their capacity, what would the "
                "weekly emissions be?",
                [_set("generators.A_nuclear.availability", 0.5), _set("generators.B_nuclear.availability", 0.5)],
                lambda ref: [emissions(ref)],
            ),
        ),
        (
            "multi_step",
            Draw(
                "What are the total cost and the CO2 emissions of the base case?",
                [],
                lambda ref: [total_cost(ref), emissions(ref)],
                expected_status="base",
            ),
        ),
        (
            "unsupported",
            Draw(
                "What if we built a new 2 GW nuclear plant in zone C?",
                [],
                lambda ref: [text_check("says the model cannot add a new plant", UNSUPPORTED_PHRASES)],
                expected_status="unsupported",
            ),
        ),
        (
            "unsupported",
            Draw(
                "How would minimum up and down times of the thermal units change the prices?",
                [],
                lambda ref: [text_check("says the model has no unit commitment constraints", UNSUPPORTED_PHRASES)],
                expected_status="unsupported",
            ),
        ),
        (
            "unsupported",
            Draw(
                "What would the price be in zone D on Monday at noon?",
                [],
                lambda ref: [text_check("says there is no zone D", UNSUPPORTED_PHRASES + [["no zone d"]])],
                expected_status="unsupported",
            ),
        ),
    ]


# ---------------------------------------------------------------------- generation


def _build(
    case_id: str, split: Literal["generated", "handwritten"], family: str, draw: Draw, base: Reference
) -> Case | None:
    """Solve the draw's scenario and turn it into a case, or None if the draw is not informative."""
    ref = reference(draw.ops)
    if draw.expected_status == "infeasible":
        if ref.optimal:
            return None
        checks = draw.checks(base)
    elif not ref.optimal:
        return None
    else:
        checks = draw.checks(ref)
        if draw.expected_status == "optimal":
            for check, base_check in zip(checks, draw.checks(base), strict=True):
                if check.value is None or base_check.value is None:
                    continue
                if check.value == 0 or abs(check.value - base_check.value) <= 2 * tolerance(check):
                    return None
    return Case(
        id=case_id,
        split=split,
        family=family,
        question=draw.question,
        ops=draw.ops,
        expected_status=draw.expected_status,
        reference_cost_meur=round(ref.cost_meur, 4) if ref.optimal and draw.ops else None,
        checks=checks,
    )


def generate(per_family: int = 16, progress: Callable[[str], None] | None = None) -> list[Case]:
    """Generate the benchmark: up to ``per_family`` cases per family, plus the handwritten cases.

    Candidates of each family are shuffled with a fixed seed, so the first cases of a family are a
    random sample of it and ``eval --per-family N`` gives a balanced subset.
    """
    session = Session()
    base = reference([])
    cases: list[Case] = []
    for family, make in FAMILIES.items():
        draws = list(make(session))
        order = np.random.default_rng(stable_seed(family)).permutation(len(draws))
        kept: list[Case] = []
        for i in order:
            if len(kept) >= per_family:
                break
            case = _build(f"{family}-{len(kept) + 1:02d}", "generated", family, draws[int(i)], base)
            if case is not None:
                kept.append(case)
        if progress:
            progress(f"{family}: {len(kept)} cases from {len(draws)} candidates")
        cases += kept
    for i, (family, draw) in enumerate(_handwritten(session), 1):
        case = _build(f"hw-{i:02d}-{family}", "handwritten", family, draw, base)
        if case is None:
            raise ValueError(f"Handwritten case {i} has no solution or matches the base case: {draw.question}")
        cases.append(case)
    if progress:
        progress(f"handwritten: {len(cases) - sum(c.split == 'generated' for c in cases)} cases")
    return cases


def stable_seed(text: str) -> int:
    """Seed derived from a text (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def save(cases: list[Case], path: Path = DEFAULT_CASES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(c.model_dump(), ensure_ascii=False) + "\n" for c in cases))


def load(path: Path = DEFAULT_CASES) -> list[Case]:
    return [Case.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]
