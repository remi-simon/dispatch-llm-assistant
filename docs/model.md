# Model formulation

The dispatch model is a linear program that minimises the cost of meeting hourly demand in three interconnected zones
over one week. It is implemented in [`model.py`](../src/dispatch_assistant/model.py) with Pyomo and solved with HiGHS.

## Sets

| Symbol | Meaning |
|---|---|
| $z \in Z$ | zones (A, B, C) |
| $t \in T = \{0, \dots, 167\}$ | hours, from Monday 00:00 to Sunday 23:00 |
| $g \in G$, $G_z$ | thermal units, those located in zone $z$ |
| $r \in R$, $R_z$ | wind and solar units, those located in zone $z$ |
| $s \in S$, $S_z$ | storage units, those located in zone $z$ |
| $l \in L$ | interconnections, each from zone $o(l)$ to zone $d(l)$ |

## Parameters

| Symbol | Meaning | Unit |
|---|---|---|
| $D_{z,t}$ | demand | MW |
| $\bar P_g$, $a_g$ | capacity and availability of thermal unit $g$ | MW, – |
| $c_g$ | marginal cost of thermal unit $g$ | €/MWh |
| $e_g$ | emission rate of thermal unit $g$ | tCO2/MWh |
| $\bar P_r$, $f_{r,t}$ | capacity and hourly capacity factor of renewable unit $r$ | MW, – |
| $\bar P_s$, $\bar E_s$, $\eta_s^{rt}$ | power, energy capacity and round-trip efficiency of storage $s$ | MW, MWh, – |
| $\bar F_l$ | transfer capacity of line $l$ | MW |
| $V$ | value of lost load | €/MWh |

The marginal cost and emission rate of a thermal unit follow from its fuel $k$, its efficiency $\eta_g$ and its
variable O&M cost $o_g$, with fuel price $\pi_k$, fuel emission factor $\varepsilon_k$ and CO2 price $\pi_{CO2}$:

$$
c_g = \frac{\pi_k + \pi_{CO2}\,\varepsilon_k}{\eta_g} + o_g,
\qquad
e_g = \frac{\varepsilon_k}{\eta_g}
$$

Storage losses are split evenly between charge and discharge: $\eta_s = \sqrt{\eta_s^{rt}}$.

## Variables

All variables are hourly and non-negative, except flows.

| Symbol | Meaning |
|---|---|
| $p_{g,t}$ | output of thermal unit $g$ |
| $q_{r,t}$ | output of renewable unit $r$ (the rest of the available energy is curtailed) |
| $p^{ch}_{s,t}$, $p^{dis}_{s,t}$, $e_{s,t}$ | charge, discharge and state of charge of storage $s$ |
| $f_{l,t} \in \mathbb{R}$ | flow on line $l$, positive from $o(l)$ to $d(l)$ |
| $u_{z,t}$ | unserved demand in zone $z$ |

## Objective

$$
\min \; \sum_{t \in T} \Big( \sum_{g \in G} c_g\, p_{g,t} + V \sum_{z \in Z} u_{z,t} \Big)
$$

## Constraints

Each constraint is listed with the name of its dual variable.

**Power balance**, dual $\lambda_{z,t}$:

$$
\sum_{g \in G_z} p_{g,t} + \sum_{r \in R_z} q_{r,t} + \sum_{s \in S_z} \big(p^{dis}_{s,t} - p^{ch}_{s,t}\big)
+ \sum_{l : d(l) = z} f_{l,t} - \sum_{l : o(l) = z} f_{l,t} + u_{z,t} = D_{z,t}
$$

**Thermal capacity**, dual $\mu_{g,t} \ge 0$:

$$
p_{g,t} \le a_g\, \bar P_g
$$

**Renewable availability:**

$$
q_{r,t} \le f_{r,t}\, \bar P_r
$$

**Transfer capacity**, duals $\phi^+_{l,t}, \phi^-_{l,t} \ge 0$:

$$
f_{l,t} \le \bar F_l, \qquad -f_{l,t} \le \bar F_l
$$

**Storage**, with dual $\sigma_{s,t}$ on the state-of-charge balance. The state of charge is cyclic: the hour before
$t = 0$ is $t = 167$.

$$
e_{s,t} = e_{s,t-1} + \eta_s\, p^{ch}_{s,t} - \frac{p^{dis}_{s,t}}{\eta_s},
\qquad p^{ch}_{s,t} \le \bar P_s,
\qquad p^{dis}_{s,t} \le \bar P_s,
\qquad e_{s,t} \le \bar E_s
$$

## Additional constraints

The LLM can add the following constraints through the `add_constraint` tool. Each one reports its shadow price.

| Type | Constraint | Meaning of the dual |
|---|---|---|
| `co2_cap` | $\sum_{t} \sum_{g} e_g\, p_{g,t} \le \bar C$ | implicit CO2 price, €/t |
| `min_renewable_share` | $\sum_{t} \sum_{r} q_{r,t} \ge \alpha \sum_{t} \sum_{z} D_{z,t}$ | cost of one more MWh of renewables, €/MWh |
| `max_net_import` | $\sum_{l : d(l) = z} f_{l,t} - \sum_{l : o(l) = z} f_{l,t} \le \bar I_z \quad \forall t$ | value of one more MW of import capacity |
| `must_run` | $p_{g,t} \ge \underline P_g \quad \forall t$ | cost of forcing the unit on |

## Reading the duals

The duals are what the assistant uses to explain results, rather than only comparing scenarios before and after.

**Zonal price.** $\lambda_{z,t}$ is the cost of serving one more MWh in zone $z$ at hour $t$: the zone's marginal price.

**Scarcity rent.** For a thermal unit, the optimality conditions give $c_g - \lambda_{z,t} + \mu_{g,t} = 0$ when the unit
runs. A unit running below capacity has $\mu_{g,t} = 0$ and sets the price: $\lambda_{z,t} = c_g$. A unit at capacity
earns the rent $\mu_{g,t} = \lambda_{z,t} - c_g$.

**Congestion.** On an uncongested line, $\phi^\pm_{l,t} = 0$ and both zones share the same price. On a congested line,
the shadow price equals the price spread, $\phi_{l,t} = |\lambda_{d(l),t} - \lambda_{o(l),t}|$: the value of one more MW
of transfer capacity.

**Storage.** $\sigma_{s,t}$ is the value of one MWh held in storage. When the storage charges, $\lambda_{z,t} =
\eta_s\,\sigma_{s,t}$; when it discharges, $\lambda_{z,t} = \sigma_{s,t} / \eta_s$. Storage therefore carries prices
across hours, up to round-trip losses. This is why a zone can have a price equal to the marginal cost of a unit that
is not running at that hour.

**Unserved energy.** When demand cannot be met, $u_{z,t} > 0$ and the price rises to the value of lost load $V$.
