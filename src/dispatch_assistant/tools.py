"""Tools exposed to the LLM.

Every tool takes and returns JSON-serialisable data. The LLM never sees full hourly series:
it gets the model structure and aggregated results. Input errors come back as an
``{"error": ...}`` message so that the LLM can correct itself.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import ValidationError

from .data import HOURS, ZONES, Scenario, base_scenario, marginal_cost
from .model import CONSTRAINT_TYPES, Run, solve, validate_constraint
from .schemas import TOOLS

TOL = 1e-6
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def hour_label(t: int) -> str:
    """Readable label for an hour of the week, e.g. ``Tuesday 18:00 (hour 42)``."""
    return f"{DAYS[t // 24]} {t % 24:02d}:00 (hour {t})"


def _r(x: float, digits: int = 1) -> float:
    return round(float(x), digits)


class ToolError(ValueError):
    """Invalid tool input; its message is returned to the LLM."""


class Session:
    """A modifiable current scenario and the history of solves."""

    def __init__(self, scenario: Scenario | None = None):
        self.base = scenario or base_scenario()
        self.scenario = self.base.copy()
        self.runs: dict[str, Run] = {}
        self.run_scenarios: dict[str, Scenario] = {}
        self.run_descriptions: dict[str, str] = {}

    # ------------------------------------------------------------------- data

    def get_data(self, path: str = "") -> Any:
        """Parameters of the current scenario: an overview, or the subtree at a dotted path."""
        if not path:
            return self._overview()
        node: Any = self.scenario.params
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                raise ToolError(f"Unknown path: {path!r}. Valid keys at this level: {_keys(node)}")
            node = node[key]
        return node

    def _overview(self) -> dict[str, Any]:
        p = self.scenario.params
        return {
            "horizon": f"{HOURS} hours, from Monday 00:00 (hour 0) to Sunday 23:00 (hour 167)",
            "zones": {z: {"peak_demand_mw": p["demand"][z]["peak"]} for z in ZONES},
            "fuel_prices_eur_per_mwh_th": p["fuel_prices"],
            "co2_price_eur_per_t": p["co2_price"],
            "voll_eur_per_mwh": p["voll"],
            "generators": {
                g: {**v, "marginal_cost_eur_per_mwh": _r(marginal_cost(p, g))} for g, v in p["generators"].items()
            },
            "renewables": p["renewables"],
            "storage": p["storage"],
            "lines": p["lines"],
            "additional_constraints": self.scenario.constraints,
        }

    def set_parameter(self, path: str, value: float) -> dict[str, Any]:
        """Change an existing numeric parameter of the current scenario."""
        keys = path.split(".")
        parent = self.get_data(".".join(keys[:-1])) if len(keys) > 1 else self.scenario.params
        leaf = keys[-1]
        if not isinstance(parent, dict) or leaf not in parent:
            raise ToolError(f"Unknown path: {path!r}. Valid keys: {_keys(parent)}")
        old = parent[leaf]
        if isinstance(old, bool) or not isinstance(old, (int, float)):
            raise ToolError(f"{path!r} is not a modifiable numeric parameter.")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolError(f"Non-numeric value: {value!r}")
        if value < 0:
            raise ToolError("Model parameters must be non-negative.")
        if (
            leaf in ("efficiency", "availability")
            and not 0 < value <= 1
            and not (leaf == "availability" and value == 0)
        ):
            raise ToolError(f"{leaf} must be between 0 and 1.")
        parent[leaf] = float(value)
        return {"path": path, "old_value": old, "new_value": float(value)}

    def add_constraint(self, constraint: dict[str, Any]) -> dict[str, Any]:
        """Add one of the predefined constraints to the current scenario."""
        try:
            validate_constraint(self.scenario.params, constraint)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        self.scenario.constraints.append(dict(constraint))
        return {"added": constraint, "constraints": self.scenario.constraints}

    def reset(self) -> dict[str, str]:
        """Restore the base scenario (the history of solves is kept)."""
        self.scenario = self.base.copy()
        return {"status": "base scenario restored"}

    # ----------------------------------------------------------------- solves

    def solve(self, description: str = "") -> dict[str, Any]:
        """Solve the current scenario and return a summary."""
        run = solve(self.scenario)
        run_id = f"run_{len(self.runs)}"
        self.runs[run_id] = run
        self.run_scenarios[run_id] = self.scenario.copy()
        self.run_descriptions[run_id] = description
        if not run.optimal:
            return {"run_id": run_id, "status": run.status, "message": run.message}
        return {"run_id": run_id, "status": run.status, **summarize(run)}

    def _run(self, run_id: str) -> Run:
        if run_id not in self.runs:
            raise ToolError(f"Unknown run: {run_id!r}. Available: {list(self.runs)}")
        run = self.runs[run_id]
        if not run.optimal:
            raise ToolError(f"{run_id} has no solution ({run.status}): {run.message}")
        return run

    def compare_runs(self, run_a: str, run_b: str) -> dict[str, Any]:
        """Changes from run a to run b: cost, emissions, prices, generation by technology."""
        a, b = summarize(self._run(run_a)), summarize(self._run(run_b))
        return {"from": run_a, "to": run_b, **_diff(a, b)}

    def explain_duals(self, run_id: str, hour: int | None = None) -> dict[str, Any]:
        """Explain price formation, at a given hour or as a summary over the week."""
        run = self._run(run_id)
        if hour is None:
            return explain_week(run)
        if not 0 <= hour < HOURS:
            raise ToolError(f"hour must be between 0 and {HOURS - 1}.")
        return explain_hour(self.run_scenarios[run_id].params, run, hour)

    # --------------------------------------------------------------- dispatch

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        """Single entry point for the agent loop: return the tool result or an error message."""
        if name not in TOOLS:
            return {"error": f"Unknown tool: {name!r}. Tools: {sorted(TOOLS)}"}
        model, _ = TOOLS[name]
        try:
            args = model.model_validate(arguments)
        except ValidationError as exc:
            return {"error": f"Invalid arguments for {name}: {_format_validation_error(exc)}"}
        try:
            return getattr(self, name)(**args.model_dump())
        except ToolError as exc:
            return {"error": str(exc)}


def _format_validation_error(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(x) for x in e['loc']) or 'arguments'}: {e['msg']}" for e in exc.errors())


def _keys(node: Any) -> list[str]:
    return sorted(node) if isinstance(node, dict) else []


# ------------------------------------------------------------------ aggregation


def _by_technology(run: Run) -> dict[str, float]:
    out: dict[str, float] = {}
    for unit, a in (run.generation | run.renewable_used).items():
        tech = run.technologies[unit]
        out[tech] = out.get(tech, 0.0) + a.sum() / 1e3
    out["storage_net"] = sum((run.discharge[s] - run.charge[s]).sum() for s in run.charge) / 1e3
    return {k: _r(v) for k, v in out.items()}


def summarize(run: Run) -> dict[str, Any]:
    """Aggregated summary of a run, in readable units (M€, GWh, kt, €/MWh)."""
    prices = {}
    for z, pr in run.prices.items():
        load = run.demand[z]
        prices[z] = {
            "mean": _r(pr.mean()),
            "load_weighted": _r((pr * load).sum() / load.sum()),
            "min": _r(pr.min()),
            "max": _r(pr.max()),
            "max_at": hour_label(int(pr.argmax())),
        }
    curtailed = sum((run.renewable_available[r] - run.renewable_used[r]).sum() for r in run.renewable_used)
    return {
        "total_cost_meur": _r(run.total_cost / 1e6, 2),
        "generation_cost_meur": _r((run.total_cost - run.unserved_cost) / 1e6, 2),
        "unserved_energy_cost_meur": _r(run.unserved_cost / 1e6, 2),
        "emissions_kt": _r(run.emissions / 1e3),
        "prices_eur_per_mwh": prices,
        "generation_gwh": _by_technology(run),
        "curtailment_gwh": _r(curtailed / 1e3),
        "unserved_energy_mwh": {z: _r(a.sum()) for z, a in run.shedding.items()},
        "congested_hours": {l: int((s > TOL).sum()) for l, s in run.line_shadow.items()},
        "additional_constraints": [{**c, "shadow_price": _r(c["shadow_price"], 2)} for c in run.constraint_duals],
        "warnings": _warnings(run),
    }


def _warnings(run: Run) -> list[str]:
    warnings = []
    for z, a in run.shedding.items():
        if a.sum() > 1e-3:
            hours = np.flatnonzero(a > 1e-3)
            warnings.append(
                f"Unserved energy in zone {z}: {_r(a.sum())} MWh over {hours.size} hours "
                f"(first: {hour_label(int(hours[0]))}). The price there reaches the value of lost load."
            )
    return warnings


def _diff(a: Any, b: Any) -> Any:
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: _diff(a[k], b[k]) for k in a if k in b and _diff(a[k], b[k]) is not None}
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return {"before": a, "after": b, "delta": _r(b - a, 2)}
    return None


# --------------------------------------------------------- price explanation


def _coupled_zones(params: dict[str, Any], run: Run, t: int) -> dict[str, set[str]]:
    """Zones linked by uncongested interconnections at hour t: they share one price."""
    group = {z: {z} for z in ZONES}
    for l, lp in params["lines"].items():
        if run.line_shadow[l][t] <= TOL and lp["capacity"] > 0:
            merged = group[lp["from"]] | group[lp["to"]]
            for z in merged:
                group[z] = merged
    return group


def _units(params: dict[str, Any], run: Run, z: str, t: int) -> list[dict[str, Any]]:
    units = []
    for g, g_params in params["generators"].items():
        if g_params["zone"] != z:
            continue
        cap = g_params["capacity"] * g_params["availability"]
        out = float(run.generation[g][t])
        state = "at capacity" if out >= cap - 1e-3 and cap > 0 else "off" if out <= 1e-3 else "partial"
        units.append(
            {
                "unit": g,
                "zone": z,
                "output_mw": _r(out, 0),
                "capacity_mw": _r(cap, 0),
                "marginal_cost": _r(run.marginal_costs[g]),
                "state": state,
                "scarcity_rent": _r(run.capacity_shadow[g][t]),
            }
        )
    return units


def explain_hour(params: dict[str, Any], run: Run, t: int) -> dict[str, Any]:
    """Price of each zone at hour t and what sets it."""
    groups = _coupled_zones(params, run, t)
    units = {z: _units(params, run, z, t) for z in ZONES}
    zones = {}
    for z in ZONES:
        zones[z] = {
            "price": _r(run.prices[z][t]),
            "demand_mw": _r(run.demand[z][t], 0),
            "unserved_mw": _r(run.shedding[z][t], 0),
            "coupled_with": sorted(groups[z] - {z}),
            "price_setter": _price_setter(params, run, units, groups[z], z, t),
            "thermal_units": units[z],
            "renewables_mw": {
                r: _r(run.renewable_used[r][t], 0) for r, v in params["renewables"].items() if v["zone"] == z
            },
            "curtailed_mw": _r(
                sum(
                    run.renewable_available[r][t] - run.renewable_used[r][t]
                    for r, v in params["renewables"].items()
                    if v["zone"] == z
                ),
                0,
            ),
            "storage_mw": {
                s: _r(run.discharge[s][t] - run.charge[s][t], 0) for s, v in params["storage"].items() if v["zone"] == z
            },
        }
    lines = {}
    for l, lp in params["lines"].items():
        flow = float(run.flows[l][t])
        lines[l] = {
            "flow_mw": _r(flow, 0),
            "direction": f"{lp['from']} -> {lp['to']}" if flow >= 0 else f"{lp['to']} -> {lp['from']}",
            "capacity_mw": lp["capacity"],
            "congested": bool(run.line_shadow[l][t] > TOL),
            "price_spread": _r(run.prices[lp["to"]][t] - run.prices[lp["from"]][t]),
        }
    binding = [c for c in run.constraint_duals if c["shadow_price"] > TOL]
    return {"hour": hour_label(t), "zones": zones, "lines": lines, "binding_additional_constraints": binding}


def _price_setter(
    params: dict[str, Any], run: Run, units: dict[str, list[dict[str, Any]]], group: set[str], z: str, t: int
) -> str:
    price = float(run.prices[z][t])

    def where(zone: str) -> str:
        return "in this zone" if zone == z else f"in zone {zone}, price passed on through uncongested interconnections"

    for zone in sorted(group):
        if run.shedding[zone][t] > 1e-3:
            return (
                f"scarcity {where(zone)}: demand is not fully served, "
                f"the price reaches the value of lost load ({params['voll']} €/MWh)"
            )
    for zone in sorted(group):
        for u in units[zone]:
            if u["state"] == "partial" and abs(u["marginal_cost"] - price) < 0.5:
                return f"{u['unit']} is the marginal unit {where(zone)} (marginal cost {u['marginal_cost']} €/MWh)"
    if abs(price) < 0.05:
        return "renewable surplus: zero-cost generation exceeds demand and part of it is curtailed"
    if any(v["zone"] in group for v in params["storage"].values()):
        # Storage carries the cost of a marginal unit at another hour over to this hour.
        for dt in range(1, HOURS):
            for h in (t - dt, t + dt):
                if not 0 <= h < HOURS:
                    continue
                for g, mc in run.marginal_costs.items():
                    g_zone = params["generators"][g]["zone"]
                    cap = params["generators"][g]["capacity"] * params["generators"][g]["availability"]
                    if g_zone in group and abs(mc - price) < 0.5 and 1e-3 < run.generation[g][h] < cap - 1e-3:
                        return (
                            "storage: no unit is marginal at this hour; "
                            f"storage carries over the cost of {g} ({_r(mc)} €/MWh), marginal at {hour_label(h)}"
                        )
        return "storage: the price reflects the value of stored energy, arbitraged against other hours"
    return "no marginal unit identified; check the binding additional constraints"


def explain_week(run: Run) -> dict[str, Any]:
    """Weekly summary: congestion, scarcity rents, binding additional constraints."""
    congestion = {}
    for l, s in run.line_shadow.items():
        hours = np.flatnonzero(s > TOL)
        congestion[l] = {
            "congested_hours": int(hours.size),
            "mean_shadow_price": _r(s[hours].mean()) if hours.size else 0.0,
            "congestion_value_keur": _r((s * np.abs(run.flows[l])).sum() / 1e3),
        }
    scarcity = {
        g: {"hours_at_capacity": int((s > TOL).sum()), "mean_rent": _r(s[s > TOL].mean())}
        for g, s in run.capacity_shadow.items()
        if (s > TOL).any()
    }
    peak_hours = {z: hour_label(int(run.prices[z].argmax())) for z in ZONES}
    return {
        "peak_price_hours": peak_hours,
        "line_congestion": congestion,
        "units_with_scarcity_rent": scarcity,
        "additional_constraints": [{**c, "shadow_price": _r(c["shadow_price"], 2)} for c in run.constraint_duals],
    }


def constraint_catalog() -> dict[str, dict[str, str]]:
    """Predefined constraint types and their required fields, for the LLM's tool descriptions."""
    return CONSTRAINT_TYPES
