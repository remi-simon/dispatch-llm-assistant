"""Pydantic models of the tool arguments.

They validate what the LLM sends and generate the JSON schemas given to the LLM, so that the
tool descriptions and the validation never drift apart.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .data import HOURS


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------- additional constraints


class Co2Cap(_Args):
    """Cap total CO2 emissions over the week."""

    type: Literal["co2_cap"]
    max_tonnes: float = Field(ge=0, description="Emission cap over the week, in tCO2")


class MinRenewableShare(_Args):
    """Require a minimum share of total demand to be met by wind and solar."""

    type: Literal["min_renewable_share"]
    share: float = Field(ge=0, le=1, description="Minimum renewable share of total demand, between 0 and 1")


class MaxNetImport(_Args):
    """Limit the net import of a zone in every hour."""

    type: Literal["max_net_import"]
    zone: str = Field(description="Zone: A, B or C")
    max_mw: float = Field(description="Maximum net import in every hour, in MW (negative to force exports)")


class MustRun(_Args):
    """Force a thermal unit to produce at least a given output in every hour."""

    type: Literal["must_run"]
    unit: str = Field(description="Thermal unit name, e.g. C_coal")
    min_mw: float = Field(ge=0, description="Minimum output in every hour, in MW")


Constraint = Annotated[Co2Cap | MinRenewableShare | MaxNetImport | MustRun, Field(discriminator="type")]


# ---------------------------------------------------------------- tool arguments


class GetDataArgs(_Args):
    path: str = Field(
        default="",
        description=(
            "Dotted path into the scenario parameters, e.g. 'fuel_prices.gas' or 'generators.B_nuclear'. "
            "Leave empty for an overview of the whole model."
        ),
    )


class SetParameterArgs(_Args):
    path: str = Field(
        description=(
            "Dotted path of an existing numeric parameter, e.g. 'fuel_prices.gas', 'co2_price', "
            "'generators.B_nuclear.capacity', 'generators.A_ccgt.availability', 'lines.A-B.capacity', "
            "'demand.C.peak', 'renewables.B_wind.capacity', 'storage.B_battery.energy'."
        )
    )
    value: float = Field(ge=0, description="New value, in the parameter's unit")


class AddConstraintArgs(_Args):
    constraint: Constraint


class ResetArgs(_Args):
    pass


class SolveArgs(_Args):
    description: str = Field(default="", description="Short label of the scenario, e.g. 'gas price x2'")


class CompareRunsArgs(_Args):
    run_a: str = Field(description="Reference run id, usually 'run_0' (the base case)")
    run_b: str = Field(description="Run id to compare with the reference")


class ExplainDualsArgs(_Args):
    run_id: str = Field(description="Run id to explain")
    hour: int | None = Field(
        default=None,
        ge=0,
        le=HOURS - 1,
        description=(
            "Hour of the week, 0 to 167: Monday 00:00 is 0, so day d (Monday = 0) at h o'clock is 24 * d + h. "
            "Omit for a summary over the week."
        ),
    )


TOOLS: dict[str, tuple[type[BaseModel], str]] = {
    "get_data": (GetDataArgs, "Read the parameters of the current scenario: an overview, or the value at a path."),
    "set_parameter": (
        SetParameterArgs,
        "Change an existing numeric parameter of the current scenario. Changes accumulate until reset.",
    ),
    "add_constraint": (
        AddConstraintArgs,
        "Add a predefined constraint to the current scenario: co2_cap, min_renewable_share, max_net_import "
        "or must_run. Its shadow price is reported after solving.",
    ),
    "reset": (ResetArgs, "Restore the base scenario. Previous runs stay available."),
    "solve": (
        SolveArgs,
        "Solve the current scenario. Returns a run id, cost, emissions, prices, generation by technology, "
        "congestion and warnings, or the reason why there is no solution.",
    ),
    "compare_runs": (CompareRunsArgs, "Differences from run_a to run_b on every summary figure."),
    "explain_duals": (
        ExplainDualsArgs,
        "Explain price formation from the duals. With an hour: each zone's price and what sets it (marginal "
        "unit, coupling with other zones, congestion, storage, scarcity). Without: congestion and scarcity "
        "rents over the week.",
    ),
}


def _inline(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline $ref definitions and keep the subset of JSON Schema that all providers accept."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            out = {}
            for key, value in node.items():
                if key in ("$defs", "title", "discriminator"):
                    continue
                if key == "const":
                    out["enum"] = [value]
                else:
                    out["anyOf" if key == "oneOf" else key] = walk(value)
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    result: dict[str, Any] = walk(schema)
    return result


def tool_specs() -> list[dict[str, Any]]:
    """Tool definitions in the OpenAI-compatible function-calling format."""
    return [
        {
            "type": "function",
            "function": {"name": name, "description": description, "parameters": _inline(model.model_json_schema())},
        }
        for name, (model, description) in TOOLS.items()
    ]
