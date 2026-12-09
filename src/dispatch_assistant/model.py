"""Multi-zone economic dispatch model (LP) and result extraction.

The model minimises generation cost plus the cost of unserved energy, subject to hourly
power balance in each zone, unit capacities, storage dynamics and interconnection limits
(transport model). The dual of a zone's balance constraint is its marginal price; the duals
of capacity constraints give scarcity rents and congestion values.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyomo.environ as pyo
from pyomo.contrib.appsi.base import TerminationCondition
from pyomo.contrib.appsi.solvers import Highs

from .data import HOURS, ZONES, Scenario, emission_rate, marginal_cost

# Additional constraints offered to the LLM: type -> required fields and their meaning.
CONSTRAINT_TYPES: dict[str, dict[str, str]] = {
    "co2_cap": {"max_tonnes": "Emission cap over the week, in tCO2"},
    "min_renewable_share": {"share": "Minimum renewable share of total demand, between 0 and 1"},
    "max_net_import": {"zone": "Zone", "max_mw": "Maximum net import in every hour, in MW"},
    "must_run": {"unit": "Thermal unit", "min_mw": "Minimum output in every hour, in MW"},
}


@dataclass
class Run:
    """Result of a solve. Arrays are indexed by hour (0 to 167)."""

    status: str
    message: str = ""
    total_cost: float = float("nan")
    unserved_cost: float = 0.0  # part of total_cost due to unserved energy, at the value of lost load
    generation: dict[str, np.ndarray] = field(default_factory=dict)
    renewable_used: dict[str, np.ndarray] = field(default_factory=dict)
    renewable_available: dict[str, np.ndarray] = field(default_factory=dict)
    charge: dict[str, np.ndarray] = field(default_factory=dict)
    discharge: dict[str, np.ndarray] = field(default_factory=dict)
    soc: dict[str, np.ndarray] = field(default_factory=dict)
    flows: dict[str, np.ndarray] = field(default_factory=dict)
    shedding: dict[str, np.ndarray] = field(default_factory=dict)
    demand: dict[str, np.ndarray] = field(default_factory=dict)
    prices: dict[str, np.ndarray] = field(default_factory=dict)
    line_shadow: dict[str, np.ndarray] = field(default_factory=dict)
    capacity_shadow: dict[str, np.ndarray] = field(default_factory=dict)
    constraint_duals: list[dict[str, Any]] = field(default_factory=list)
    marginal_costs: dict[str, float] = field(default_factory=dict)
    emission_rates: dict[str, float] = field(default_factory=dict)
    technologies: dict[str, str] = field(default_factory=dict)  # unit -> technology, renewables included

    @property
    def optimal(self) -> bool:
        return self.status == "optimal"

    @property
    def emissions(self) -> float:
        return sum(float(self.generation[g].sum()) * r for g, r in self.emission_rates.items())


def validate_constraint(params: dict[str, Any], spec: dict[str, Any]) -> None:
    """Check an additional constraint; raise ValueError with an actionable message."""
    kind = spec.get("type")
    if kind not in CONSTRAINT_TYPES:
        raise ValueError(f"Unknown constraint type: {kind!r}. Valid types: {sorted(CONSTRAINT_TYPES)}")
    missing = set(CONSTRAINT_TYPES[kind]) - set(spec)
    if missing:
        raise ValueError(f"Missing fields for {kind}: {sorted(missing)}")
    if kind == "max_net_import" and spec["zone"] not in ZONES:
        raise ValueError(f"Unknown zone: {spec['zone']!r}. Zones: {list(ZONES)}")
    if kind == "must_run" and spec["unit"] not in params["generators"]:
        raise ValueError(f"Unknown thermal unit: {spec['unit']!r}")
    if kind == "min_renewable_share" and not 0 <= spec["share"] <= 1:
        raise ValueError("share must be between 0 and 1")


def build_model(scenario: Scenario) -> pyo.ConcreteModel:
    """Build the Pyomo LP for a scenario; raise ValueError on an invalid additional constraint."""
    p = scenario.params
    gens, rens, stos, lines = (list(p[k]) for k in ("generators", "renewables", "storage", "lines"))
    mc = {g: marginal_cost(p, g) for g in gens}
    demand = {z: scenario.demand(z) for z in ZONES}

    m = pyo.ConcreteModel()
    m.T = pyo.RangeSet(0, HOURS - 1)
    m.Z = pyo.Set(initialize=ZONES)
    m.G = pyo.Set(initialize=gens)
    m.R = pyo.Set(initialize=rens)
    m.S = pyo.Set(initialize=stos)
    m.L = pyo.Set(initialize=lines)

    nn = pyo.NonNegativeReals
    m.gen = pyo.Var(m.G, m.T, within=nn)
    m.ren = pyo.Var(m.R, m.T, within=nn)
    m.charge = pyo.Var(m.S, m.T, within=nn)
    m.discharge = pyo.Var(m.S, m.T, within=nn)
    m.soc = pyo.Var(m.S, m.T, within=nn)
    m.flow = pyo.Var(m.L, m.T)
    m.shed = pyo.Var(m.Z, m.T, within=nn)

    # Capacities are explicit constraints rather than variable bounds, so that their duals can be read.
    m.gen_cap = pyo.Constraint(
        m.G,
        m.T,
        rule=lambda m, g, t: m.gen[g, t] <= p["generators"][g]["capacity"] * p["generators"][g]["availability"],
    )
    m.ren_cap = pyo.Constraint(
        m.R, m.T, rule=lambda m, r, t: m.ren[r, t] <= p["renewables"][r]["capacity"] * scenario.capacity_factors[r][t]
    )
    m.flow_max = pyo.Constraint(m.L, m.T, rule=lambda m, l, t: m.flow[l, t] <= p["lines"][l]["capacity"])
    m.flow_min = pyo.Constraint(m.L, m.T, rule=lambda m, l, t: -m.flow[l, t] <= p["lines"][l]["capacity"])

    m.charge_cap = pyo.Constraint(m.S, m.T, rule=lambda m, s, t: m.charge[s, t] <= p["storage"][s]["power"])
    m.discharge_cap = pyo.Constraint(m.S, m.T, rule=lambda m, s, t: m.discharge[s, t] <= p["storage"][s]["power"])
    m.soc_cap = pyo.Constraint(m.S, m.T, rule=lambda m, s, t: m.soc[s, t] <= p["storage"][s]["energy"])

    def soc_balance(m: Any, s: str, t: int) -> Any:
        # Round-trip efficiency is split evenly between charge and discharge;
        # the state of charge is cyclic over the week.
        eta = np.sqrt(p["storage"][s]["efficiency"])
        previous = m.soc[s, (t - 1) % HOURS]
        return m.soc[s, t] == previous + eta * m.charge[s, t] - m.discharge[s, t] / eta

    m.soc_balance = pyo.Constraint(m.S, m.T, rule=soc_balance)

    def net_import(m: Any, z: str, t: int) -> Any:
        flows_in = sum(m.flow[l, t] for l in lines if p["lines"][l]["to"] == z)
        flows_out = sum(m.flow[l, t] for l in lines if p["lines"][l]["from"] == z)
        return flows_in - flows_out

    def balance(m: Any, z: str, t: int) -> Any:
        local = (
            sum(m.gen[g, t] for g in gens if p["generators"][g]["zone"] == z)
            + sum(m.ren[r, t] for r in rens if p["renewables"][r]["zone"] == z)
            + sum(m.discharge[s, t] - m.charge[s, t] for s in stos if p["storage"][s]["zone"] == z)
        )
        return local + net_import(m, z, t) + m.shed[z, t] == float(demand[z][t])

    m.balance = pyo.Constraint(m.Z, m.T, rule=balance)

    m.extra = pyo.ConstraintList()
    extra_index: list[list[int]] = []  # indices in m.extra for each additional constraint
    for spec in scenario.constraints:
        validate_constraint(p, spec)
        start = len(m.extra)
        kind = spec["type"]
        if kind == "co2_cap":
            m.extra.add(sum(emission_rate(p, g) * m.gen[g, t] for g in gens for t in m.T) <= spec["max_tonnes"])
        elif kind == "min_renewable_share":
            total_demand = float(sum(d.sum() for d in demand.values()))
            m.extra.add(sum(m.ren[r, t] for r in rens for t in m.T) >= spec["share"] * total_demand)
        elif kind == "max_net_import":
            for t in m.T:
                m.extra.add(net_import(m, spec["zone"], t) <= spec["max_mw"])
        elif kind == "must_run":
            for t in m.T:
                m.extra.add(m.gen[spec["unit"], t] >= spec["min_mw"])
        extra_index.append(list(range(start + 1, len(m.extra) + 1)))
    m.extra_index = extra_index

    m.cost = pyo.Objective(
        expr=sum(mc[g] * m.gen[g, t] for g in gens for t in m.T)
        + p["voll"] * sum(m.shed[z, t] for z in ZONES for t in m.T)
    )
    return m


def _series(component: Any, keys: Iterable[str], getter: Callable[[Any, str, int], float]) -> dict[str, np.ndarray]:
    """Hourly values of an indexed variable or constraint, keyed by its first index."""
    return {k: np.array([getter(component, k, t) for t in range(HOURS)]) for k in keys}


def solve(scenario: Scenario) -> Run:
    """Solve a scenario with HiGHS. Invalid or infeasible scenarios return a Run with a message, not an exception."""
    try:
        m = build_model(scenario)
    except ValueError as exc:
        return Run(status="invalid", message=str(exc))

    opt = Highs()
    opt.config.load_solution = False
    opt.config.stream_solver = False
    res = opt.solve(m)

    if res.termination_condition != TerminationCondition.optimal:
        status = {
            TerminationCondition.infeasible: "infeasible",
            TerminationCondition.infeasibleOrUnbounded: "infeasible",
            TerminationCondition.unbounded: "unbounded",
        }.get(res.termination_condition, "error")
        message = "The problem has no feasible solution." if status == "infeasible" else str(res.termination_condition)
        if status == "infeasible" and scenario.constraints:
            message += " The additional constraints conflict with each other or with the available capacity."
        return Run(status=status, message=message)

    res.solution_loader.load_vars()
    duals = res.solution_loader.get_duals()

    p = scenario.params
    val = lambda var, k, t: pyo.value(var[k, t])  # noqa: E731
    dual = lambda con, k, t: duals.get(con[k, t], 0.0)  # noqa: E731

    run = Run(status="optimal", total_cost=float(pyo.value(m.cost)))
    run.generation = _series(m.gen, p["generators"], val)
    run.renewable_used = _series(m.ren, p["renewables"], val)
    run.renewable_available = {
        r: p["renewables"][r]["capacity"] * scenario.capacity_factors[r] for r in p["renewables"]
    }
    run.charge = _series(m.charge, p["storage"], val)
    run.discharge = _series(m.discharge, p["storage"], val)
    run.soc = _series(m.soc, p["storage"], val)
    run.flows = _series(m.flow, p["lines"], val)
    run.shedding = _series(m.shed, ZONES, val)
    run.unserved_cost = p["voll"] * float(sum(a.sum() for a in run.shedding.values()))
    run.demand = {z: scenario.demand(z) for z in ZONES}
    run.prices = _series(m.balance, ZONES, dual)
    # Duals of "<=" constraints in a minimisation are non-positive; keep the absolute value,
    # i.e. the cost saving per additional MW of capacity.
    run.line_shadow = {
        l: np.abs(_series(m.flow_max, [l], dual)[l]) + np.abs(_series(m.flow_min, [l], dual)[l]) for l in p["lines"]
    }
    run.capacity_shadow = {g: np.abs(a) for g, a in _series(m.gen_cap, p["generators"], dual).items()}
    for spec, indices in zip(scenario.constraints, m.extra_index, strict=True):
        values = [abs(duals.get(m.extra[i], 0.0)) for i in indices]
        run.constraint_duals.append(
            {**spec, "shadow_price": max(values), "binding_hours": sum(v > 1e-6 for v in values)}
        )
    run.marginal_costs = {g: marginal_cost(p, g) for g in p["generators"]}
    run.emission_rates = {g: emission_rate(p, g) for g in p["generators"]}
    run.technologies = {g: v["technology"] for g, v in p["generators"].items()}
    run.technologies |= {r: v["kind"] for r, v in p["renewables"].items()}
    return run
