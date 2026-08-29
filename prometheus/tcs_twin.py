"""TCS digital twin: battery-node temperature.

Core ODE, per the mission spec:

    dT/dt = (Q_solar + Q_internal - Q_radiated) / (m * Cp)

Radiation uses Stefan-Boltzmann, so heat rejection rises steeply with
temperature and the node settles at a genuine equilibrium rather than drifting
without limit. That is what lets an already-hot battery be pushed over its
limit by extra heater power while the same heater is harmless when cold.

Parameters are engineering design assumptions for a representative smallsat
battery assembly, not measurements from the NASA dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from scipy.integrate import odeint

STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m^2 K^4)
KELVIN_OFFSET = 273.15


@dataclass(frozen=True)
class TcsParameters:
    mass_kg: float = 2.2
    specific_heat_j_per_kg_k: float = 900.0  # Li-ion cell pack, approx
    absorptivity: float = 0.30
    absorbing_area_m2: float = 0.06
    emissivity: float = 0.85
    # Sized for the worst-case hot case, as a real radiator is: sunlit, heaters off,
    # quiescent dissipation only, the pack settles near 20 C and so has genuine
    # margin to its 35 C limit. Sized any smaller - it was 0.08 m2 - a completely
    # healthy spacecraft sits at 31.5 C, three degrees from its limit, which leaves
    # no room for a fault to be caught before it becomes a breach and means almost
    # nothing is recoverable once one is.
    radiating_area_m2: float = 0.104
    solar_flux_w_per_m2: float = 1361.0
    space_temperature_k: float = 2.7
    # Quiescent electronics dissipation reaching the battery node.
    base_dissipation_w: float = 12.0


@dataclass(frozen=True)
class TcsInputs:
    """Conditions held constant across one integration step."""

    heater_w: float
    internal_heat_w: float
    eclipse: bool


@dataclass(frozen=True)
class TcsState:
    temperature_c: float

    @property
    def temperature_k(self) -> float:
        return self.temperature_c + KELVIN_OFFSET


def solar_heat_w(inputs: TcsInputs, params: TcsParameters) -> float:
    if inputs.eclipse:
        return 0.0
    return params.absorptivity * params.absorbing_area_m2 * params.solar_flux_w_per_m2


def internal_heat_w(inputs: TcsInputs, params: TcsParameters) -> float:
    return max(0.0, params.base_dissipation_w + inputs.internal_heat_w + inputs.heater_w)


def radiated_heat_w(temperature_k: float, params: TcsParameters) -> float:
    return (
        params.emissivity
        * STEFAN_BOLTZMANN
        * params.radiating_area_m2
        * (temperature_k**4 - params.space_temperature_k**4)
    )


def temperature_derivative(temp_vector, _t, inputs: TcsInputs, params: TcsParameters):
    """dT/dt in K/s, for odeint."""
    temperature_k = max(1.0, float(temp_vector[0]))
    net_w = (
        solar_heat_w(inputs, params)
        + internal_heat_w(inputs, params)
        - radiated_heat_w(temperature_k, params)
    )
    thermal_mass = params.mass_kg * params.specific_heat_j_per_kg_k
    return [net_w / thermal_mass]


def step(
    state: TcsState, inputs: TcsInputs, params: TcsParameters, dt: float
) -> TcsState:
    solution = odeint(
        temperature_derivative,
        [state.temperature_k],
        [0.0, dt],
        args=(inputs, params),
        mxstep=5000,
    )
    temperature_k = float(solution[-1][0])
    return replace(state, temperature_c=temperature_k - KELVIN_OFFSET)


def equilibrium_temperature_c(inputs: TcsInputs, params: TcsParameters) -> float:
    """Temperature at which heat in equals heat out, for reporting margins."""
    heat_in = solar_heat_w(inputs, params) + internal_heat_w(inputs, params)
    denominator = params.emissivity * STEFAN_BOLTZMANN * params.radiating_area_m2
    temperature_k = (
        heat_in / denominator + params.space_temperature_k**4
    ) ** 0.25
    return temperature_k - KELVIN_OFFSET
