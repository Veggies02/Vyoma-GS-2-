"""EPS digital twin: battery state of charge, terminal voltage, power balance.

Core ODE, per the mission spec:

    dSoC/dt = (I_solar - I_load) / C_battery

Terminal voltage comes from an open-circuit curve plus an internal-resistance
drop, which is what makes an undervoltage trip physically reachable: a heavy
load on a partly-depleted pack sags the bus even before the charge runs out.

Parameters are engineering design assumptions for a representative ~50 kg
smallsat. They are not measurements from the NASA dataset, whose telemetry is
anonymised and normalised to [-1, 1] and therefore carries no physical units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from scipy.integrate import odeint


@dataclass(frozen=True)
class EpsParameters:
    capacity_ah: float = 8.0
    # 8-series Li-ion: 3.00 V/cell empty, 3.675 V/cell full.
    v_oc_empty_v: float = 24.0
    v_oc_full_v: float = 29.4
    r_internal_ohm: float = 0.20
    solar_array_voltage_v: float = 28.0
    # Below this the pack cannot supply the demanded power at any current.
    collapse_floor_v: float = 12.0


@dataclass(frozen=True)
class EpsInputs:
    """Conditions held constant across one integration step."""

    load_w: float
    solar_current_a: float
    eclipse: bool


@dataclass(frozen=True)
class EpsState:
    soc: float


def open_circuit_voltage(soc: float, params: EpsParameters) -> float:
    soc = min(max(soc, 0.0), 1.0)
    return params.v_oc_empty_v + (params.v_oc_full_v - params.v_oc_empty_v) * soc


def solar_power_w(inputs: EpsInputs, params: EpsParameters) -> float:
    if inputs.eclipse:
        return 0.0
    return max(0.0, inputs.solar_current_a) * params.solar_array_voltage_v


def power_deficit_w(inputs: EpsInputs, params: EpsParameters) -> float:
    """Load the array cannot cover. Positive means the battery is carrying it."""
    return inputs.load_w - solar_power_w(inputs, params)


def terminal_voltage(soc: float, inputs: EpsInputs, params: EpsParameters) -> float:
    """Bus voltage under load, from V = V_oc - I*R with I = P/V.

    Solving the resulting quadratic gives the loaded bus voltage. If no real
    root exists the pack cannot source the demanded power - a voltage collapse,
    reported as the collapse floor so the constraint check trips.
    """
    v_oc = open_circuit_voltage(soc, params)
    net_w = power_deficit_w(inputs, params)

    if abs(net_w) < 1e-9:
        return v_oc
    if net_w > 0.0:  # discharging: V^2 - V_oc*V + P*R = 0
        discriminant = v_oc * v_oc - 4.0 * net_w * params.r_internal_ohm
        if discriminant <= 0.0:
            return params.collapse_floor_v
        voltage = 0.5 * (v_oc + math.sqrt(discriminant))
        return max(params.collapse_floor_v, voltage)
    # charging: the drop reverses, so the measured bus sits above open circuit
    charge_w = -net_w
    return 0.5 * (v_oc + math.sqrt(v_oc * v_oc + 4.0 * charge_w * params.r_internal_ohm))


def battery_current_a(soc: float, inputs: EpsInputs, params: EpsParameters) -> float:
    """Positive discharging, negative charging."""
    voltage = terminal_voltage(soc, inputs, params)
    if voltage <= 0.0:
        return 0.0
    return power_deficit_w(inputs, params) / voltage


def soc_derivative(soc_vector, _t, inputs: EpsInputs, params: EpsParameters):
    """dSoC/dt in units of fraction per second, for odeint."""
    soc = min(max(float(soc_vector[0]), 0.0), 1.0)
    current = battery_current_a(soc, inputs, params)
    capacity_as = params.capacity_ah * 3600.0
    rate = -current / capacity_as
    # Do not integrate past a full or empty pack.
    if (soc <= 0.0 and rate < 0.0) or (soc >= 1.0 and rate > 0.0):
        return [0.0]
    return [rate]


def step(
    state: EpsState, inputs: EpsInputs, params: EpsParameters, dt: float
) -> EpsState:
    solution = odeint(
        soc_derivative, [state.soc], [0.0, dt], args=(inputs, params), mxstep=5000
    )
    soc = float(solution[-1][0])
    return replace(state, soc=min(max(soc, 0.0), 1.0))
