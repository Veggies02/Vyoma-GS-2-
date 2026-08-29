"""ADCS digital twin: pointing error and reaction wheel momentum.

Core ODE, per the mission spec:

    dw/dt = I^-1 * (tau_control - tau_disturbance)

Closed on a PD controller, plus the constraint that actually bites in practice:
a reaction wheel has finite momentum capacity. A wheel already near its rpm
ceiling cannot keep absorbing disturbance momentum, so control authority
vanishes and pointing error diverges. Modelling the wheel is what lets the twin
tell "hold pointing" apart from "hold pointing with a saturated wheel", which
are identical as text and opposite as physics.

Parameters are engineering design assumptions for a representative smallsat,
not measurements from the NASA dataset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from scipy.integrate import odeint

import config

RAD_PER_DEG = math.pi / 180.0
DEG_PER_RAD = 180.0 / math.pi
RPM_PER_RAD_PER_S = 60.0 / (2.0 * math.pi)


@dataclass(frozen=True)
class AdcsParameters:
    inertia_kg_m2: float = 1.2
    wheel_inertia_kg_m2: float = 0.0011
    wheel_max_rpm: float = config.WHEEL_RPM_MAX
    max_wheel_torque_nm: float = 0.02
    # Gravity-gradient plus aerodynamic torque at low altitude.
    disturbance_torque_nm: float = 5.0e-5
    # PD gains: omega_n ~ 0.2 rad/s, damping ratio ~ 0.7.
    kp_nm_per_rad: float = 0.05
    kd_nm_s_per_rad: float = 0.343
    # Magnetorquer momentum offload rate and its residual body torque.
    desaturation_rate_rpm_per_s: float = 0.9
    residual_desaturation_torque_nm: float = 2.0e-5


@dataclass(frozen=True)
class AdcsInputs:
    """Conditions held constant across one integration step."""

    commanded_rate_deg_s: float = 0.0
    desaturate: bool = False
    torque_authority: float = 1.0


@dataclass(frozen=True)
class AdcsState:
    attitude_error_deg: float
    body_rate_deg_s: float
    wheel_rpm: float


def wheel_saturated(wheel_rpm: float, params: AdcsParameters) -> bool:
    return abs(wheel_rpm) >= params.wheel_max_rpm


def torque_limit_nm(wheel_rpm: float, increases_speed: bool, authority: float,
                    params: AdcsParameters) -> float:
    """Torque the wheel can actually deliver at its current speed.

    A reaction wheel is a DC motor: available torque falls off as back-EMF rises
    with speed, reaching zero at maximum rpm. Braking torque stays available at
    any speed. Modelling this as a continuous taper rather than an on/off cliff
    at the rpm limit is both closer to the hardware and far better conditioned
    numerically - a step discontinuity inside the derivative makes the
    integrator thrash at the boundary.
    """
    base = params.max_wheel_torque_nm * max(0.0, min(1.0, authority))
    if not increases_speed:
        return base
    speed_factor = max(0.0, 1.0 - abs(wheel_rpm) / params.wheel_max_rpm)
    return base * speed_factor


def applied_torque_nm(
    state_vector, inputs: AdcsInputs, params: AdcsParameters
) -> float:
    """PD command, limited by torque authority and wheel speed."""
    error_rad = float(state_vector[0]) * RAD_PER_DEG
    rate_error_rad_s = (
        float(state_vector[1]) - inputs.commanded_rate_deg_s
    ) * RAD_PER_DEG
    wheel_rpm = float(state_vector[2])

    demand = -(params.kp_nm_per_rad * error_rad + params.kd_nm_s_per_rad * rate_error_rad_s)

    # Wheel rpm moves opposite to applied torque, so a torque whose sign opposes
    # the current rpm spins the wheel further up.
    increases_speed = demand * wheel_rpm <= 0.0
    limit = torque_limit_nm(wheel_rpm, increases_speed, inputs.torque_authority, params)
    return max(-limit, min(limit, demand))


def derivative(state_vector, _t, inputs: AdcsInputs, params: AdcsParameters):
    """[d(error)/dt, d(body rate)/dt, d(wheel rpm)/dt] in deg, deg/s, rpm."""
    body_rate_deg_s = float(state_vector[1])
    wheel_rpm = float(state_vector[2])

    torque = applied_torque_nm(state_vector, inputs, params)

    disturbance = params.disturbance_torque_nm
    if inputs.desaturate:
        disturbance += params.residual_desaturation_torque_nm

    error_rate = body_rate_deg_s - inputs.commanded_rate_deg_s
    body_accel_deg_s2 = (torque + disturbance) / params.inertia_kg_m2 * DEG_PER_RAD

    wheel_rate_rpm_s = -torque / params.wheel_inertia_kg_m2 * RPM_PER_RAD_PER_S
    if inputs.desaturate and abs(wheel_rpm) > 0.0:
        bleed = math.copysign(params.desaturation_rate_rpm_per_s, wheel_rpm)
        wheel_rate_rpm_s -= bleed

    return [error_rate, body_accel_deg_s2, wheel_rate_rpm_s]


def step(
    state: AdcsState, inputs: AdcsInputs, params: AdcsParameters, dt: float
) -> AdcsState:
    initial = [state.attitude_error_deg, state.body_rate_deg_s, state.wheel_rpm]
    solution = odeint(
        derivative, initial, [0.0, dt], args=(inputs, params), mxstep=5000
    )
    error, rate, wheel_rpm = (float(v) for v in solution[-1])
    wheel_rpm = max(-params.wheel_max_rpm, min(params.wheel_max_rpm, wheel_rpm))
    return replace(
        state,
        attitude_error_deg=error,
        body_rate_deg_s=rate,
        wheel_rpm=wheel_rpm,
    )
