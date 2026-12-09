"""Test case data: three interconnected zones over one week at hourly resolution.

Scalar parameters (prices, capacities, efficiencies...) live in a nested dictionary that can
be read and modified by dotted path (e.g. ``fuel_prices.gas``). Hourly profiles (demand
shape, renewable capacity factors) are generated deterministically and can only be changed
through scaling parameters such as the zonal peak demand.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

HOURS = 168
ZONES = ("A", "B", "C")


@dataclass
class Scenario:
    """Model inputs: scalar parameters, hourly profiles and additional constraints."""

    params: dict[str, Any]
    demand_shapes: dict[str, np.ndarray]
    capacity_factors: dict[str, np.ndarray]
    constraints: list[dict[str, Any]] = field(default_factory=list)

    def copy(self) -> Scenario:
        return copy.deepcopy(self)

    def demand(self, zone: str) -> np.ndarray:
        """Hourly demand of the zone, in MW."""
        return float(self.params["demand"][zone]["peak"]) * self.demand_shapes[zone]


def marginal_cost(params: dict[str, Any], unit: str) -> float:
    """Marginal cost of a thermal unit, in €/MWh of electricity."""
    g = params["generators"][unit]
    fuel = g["fuel"]
    fuel_cost = params["fuel_prices"][fuel]
    co2_cost = params["co2_price"] * params["emission_factors"][fuel]
    return float((fuel_cost + co2_cost) / g["efficiency"] + g["vom"])


def emission_rate(params: dict[str, Any], unit: str) -> float:
    """Emission rate of a thermal unit, in tCO2/MWh of electricity."""
    g = params["generators"][unit]
    return float(params["emission_factors"][g["fuel"]] / g["efficiency"])


def _thermal(zone: str, technology: str, fuel: str, capacity: float, efficiency: float, vom: float) -> dict[str, Any]:
    return {
        "zone": zone,
        "technology": technology,
        "fuel": fuel,
        "capacity": capacity,
        "efficiency": efficiency,
        "vom": vom,
        "availability": 1.0,
    }


def base_params() -> dict[str, Any]:
    return {
        "co2_price": 80.0,  # €/t
        "voll": 3000.0,  # €/MWh, value of lost load
        "fuel_prices": {"gas": 35.0, "coal": 12.0, "uranium": 3.0},  # €/MWh thermal
        "emission_factors": {"gas": 0.202, "coal": 0.341, "uranium": 0.0},  # t/MWh thermal
        "generators": {
            "A_nuclear": _thermal("A", "nuclear", "uranium", 12000, 0.33, 2.0),
            "A_ccgt": _thermal("A", "ccgt", "gas", 3000, 0.55, 3.0),
            "A_ocgt": _thermal("A", "ocgt", "gas", 2000, 0.38, 5.0),
            "B_nuclear": _thermal("B", "nuclear", "uranium", 5000, 0.33, 2.0),
            "B_ccgt": _thermal("B", "ccgt", "gas", 5000, 0.55, 3.0),
            "B_ocgt": _thermal("B", "ocgt", "gas", 2000, 0.38, 5.0),
            "C_coal": _thermal("C", "coal", "coal", 6000, 0.40, 4.0),
            "C_ccgt": _thermal("C", "ccgt", "gas", 3000, 0.55, 3.0),
            "C_ocgt": _thermal("C", "ocgt", "gas", 1500, 0.38, 5.0),
        },
        "renewables": {
            "A_wind": {"zone": "A", "kind": "wind", "capacity": 5000},
            "A_solar": {"zone": "A", "kind": "solar", "capacity": 4000},
            "B_wind": {"zone": "B", "kind": "wind", "capacity": 14000},
            "B_solar": {"zone": "B", "kind": "solar", "capacity": 6000},
            "C_wind": {"zone": "C", "kind": "wind", "capacity": 3000},
            "C_solar": {"zone": "C", "kind": "solar", "capacity": 10000},
        },
        "storage": {
            "A_pumped_hydro": {"zone": "A", "power": 1500, "energy": 6000, "efficiency": 0.75},
            "B_battery": {"zone": "B", "power": 2000, "energy": 4000, "efficiency": 0.90},
            "C_battery": {"zone": "C", "power": 1000, "energy": 2000, "efficiency": 0.90},
        },
        "lines": {
            "A-B": {"from": "A", "to": "B", "capacity": 3000},
            "B-C": {"from": "B", "to": "C", "capacity": 2500},
        },
        "demand": {zone: {"peak": peak} for zone, peak in zip(ZONES, (16000, 14500, 13000), strict=True)},
    }


def _demand_shape(rng: np.random.Generator) -> np.ndarray:
    h = np.arange(HOURS)
    hod, day = h % 24, h // 24
    daily = (
        0.70
        + 0.12 * np.exp(-(((hod - 8.5) / 2.5) ** 2))
        + 0.25 * np.exp(-(((hod - 19.0) / 2.2) ** 2))
        - 0.12 * np.exp(-(((hod - 3.5) / 3.0) ** 2))
    )
    weekend = np.where(day >= 5, 0.90, 1.0)
    shape = daily * weekend * (1 + 0.02 * rng.standard_normal(HOURS))
    return shape / shape.max()


def _solar_cf(rng: np.random.Generator) -> np.ndarray:
    hod = np.arange(HOURS) % 24
    clear_sky = np.clip(np.sin(np.pi * (hod - 6) / 14), 0, None)
    cloudiness = np.repeat(rng.uniform(0.5, 1.0, HOURS // 24), 24)
    return 0.75 * clear_sky * cloudiness


def _ar1(rng: np.random.Generator, phi: float = 0.97) -> np.ndarray:
    """Stationary AR(1) process with unit variance."""
    x = np.empty(HOURS)
    x[0] = rng.standard_normal()
    noise = np.sqrt(1 - phi**2) * rng.standard_normal(HOURS)
    for t in range(1, HOURS):
        x[t] = phi * x[t - 1] + noise[t]
    return x


def base_scenario(seed: int = 42) -> Scenario:
    rng = np.random.default_rng(seed)
    params = base_params()
    demand_shapes = {zone: _demand_shape(rng) for zone in ZONES}

    # Wind is correlated across zones: a common component plus a local one.
    common = _ar1(rng)
    capacity_factors: dict[str, np.ndarray] = {}
    for name, unit in params["renewables"].items():
        if unit["kind"] == "wind":
            x = 0.7 * common + np.sqrt(1 - 0.7**2) * _ar1(rng)
            capacity_factors[name] = np.clip(0.32 + 0.22 * x, 0.02, 0.95)
        else:
            capacity_factors[name] = _solar_cf(rng)
    return Scenario(params, demand_shapes, capacity_factors)
