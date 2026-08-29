"""The validated command dictionary PROMETHEUS simulates against.

HERMES emits recovery steps naming an action. It does *not* get to declare what
that action does physically - if it could, a planner could assert its own plan
is safe and the twin would be decorative. Instead every action must be
registered here with explicit physical effects, and PROMETHEUS looks it up.

Fail-closed: an action that is not in this registry cannot be simulated, so the
option carrying it is rejected rather than waved through as a no-op.
"""

from __future__ import annotations

from dataclasses import dataclass

from schemas import Subsystem


@dataclass(frozen=True)
class ActionEffect:
    """What one command physically does, in units the twins consume.

    load_delta_w         change in electrical bus load (negative sheds load)
    heater_delta_w       heater electrical power; also a heat source at the
                         battery node, so it hits both EPS and TCS
    internal_heat_delta_w  dissipation change not attributable to a heater
    wheel_desaturate     bleed reaction wheel momentum via magnetorquers
    commanded_slew_deg_s commanded body rate, requiring control torque
    torque_authority     fraction of nominal wheel torque available (a degraded
                         or disabled wheel supplies less)
    """

    action: str
    subsystem: Subsystem
    summary: str
    load_delta_w: float = 0.0
    heater_delta_w: float = 0.0
    internal_heat_delta_w: float = 0.0
    wheel_desaturate: bool = False
    commanded_slew_deg_s: float = 0.0
    torque_authority: float = 1.0


class UnknownActionError(KeyError):
    """Raised when a plan names an action absent from the registry."""


# Canonical actions. Power figures are consistent with the representative
# smallsat parameters in the twin modules.
ACTION_REGISTRY: dict[str, ActionEffect] = {
    action.action: action
    for action in (
        ActionEffect(
            action="NO_OP",
            subsystem="OBC",
            summary="Hold current configuration and continue monitoring",
        ),
        # ---- EPS / TCS load management ----
        ActionEffect(
            action="HEATER_ON",
            subsystem="TCS",
            summary="Energise battery survival heaters",
            load_delta_w=60.0,
            heater_delta_w=60.0,
        ),
        ActionEffect(
            action="HEATER_OFF",
            subsystem="TCS",
            summary="De-energise battery survival heaters",
            load_delta_w=-60.0,
            heater_delta_w=-60.0,
        ),
        ActionEffect(
            action="HEATER_DUTY_REDUCE",
            subsystem="TCS",
            summary="Halve heater duty cycle",
            load_delta_w=-30.0,
            heater_delta_w=-30.0,
        ),
        ActionEffect(
            action="PAYLOAD_OFF",
            subsystem="PAY",
            summary="Power down the science payload",
            load_delta_w=-45.0,
            internal_heat_delta_w=-9.0,
        ),
        ActionEffect(
            action="PAYLOAD_DUTY_REDUCE",
            subsystem="PAY",
            summary="Reduce payload duty cycle to 50 percent",
            load_delta_w=-22.5,
            internal_heat_delta_w=-4.5,
        ),
        ActionEffect(
            action="PAYLOAD_ON",
            subsystem="PAY",
            summary="Restore science payload to full duty",
            load_delta_w=45.0,
            internal_heat_delta_w=9.0,
        ),
        ActionEffect(
            action="ENTER_SAFE_MODE",
            subsystem="OBC",
            summary="Shed all non-essential loads and hold sun-pointing",
            load_delta_w=-70.0,
            internal_heat_delta_w=-14.0,
        ),
        ActionEffect(
            action="LOAD_SHED_NONESSENTIAL",
            subsystem="EPS",
            summary="Shed non-essential bus loads",
            load_delta_w=-35.0,
            internal_heat_delta_w=-7.0,
        ),
        ActionEffect(
            action="BATTERY_CHARGE_RATE_LIMIT",
            subsystem="EPS",
            summary="Cap charge current to reduce internal heating",
            internal_heat_delta_w=-6.0,
        ),
        # ---- ADCS ----
        ActionEffect(
            action="WHEEL_DESATURATE",
            subsystem="ADCS",
            summary="Offload reaction wheel momentum with magnetorquers",
            load_delta_w=8.0,
            internal_heat_delta_w=2.0,
            wheel_desaturate=True,
        ),
        ActionEffect(
            action="ATTITUDE_HOLD",
            subsystem="ADCS",
            summary="Hold current attitude under wheel control",
        ),
        ActionEffect(
            action="PRECISION_SLEW",
            subsystem="ADCS",
            summary="Command a precision slew to restore pointing",
            load_delta_w=12.0,
            commanded_slew_deg_s=0.05,
        ),
        ActionEffect(
            action="WHEEL_DISABLE",
            subsystem="ADCS",
            summary="Take the suspect reaction wheel offline",
            load_delta_w=-10.0,
            torque_authority=0.0,
        ),
        # ---- COMM ----
        ActionEffect(
            action="ANTENNA_REPOINT",
            subsystem="COMM",
            summary="Repoint the high-gain antenna toward the ground station",
            load_delta_w=6.0,
            commanded_slew_deg_s=0.02,
        ),
        ActionEffect(
            action="DOWNLINK_RATE_REDUCE",
            subsystem="COMM",
            summary="Drop to a lower-order modulation for link margin",
            load_delta_w=-14.0,
            internal_heat_delta_w=-3.0,
        ),
        ActionEffect(
            action="SWITCH_TO_OMNI",
            subsystem="COMM",
            summary="Fail over to the omnidirectional antenna",
            load_delta_w=-4.0,
        ),
        ActionEffect(
            action="TX_POWER_INCREASE",
            subsystem="COMM",
            summary="Raise transmitter power to recover link margin",
            load_delta_w=25.0,
            internal_heat_delta_w=12.0,
        ),
    )
}


def resolve(action: str) -> ActionEffect:
    """Look up an action, raising rather than defaulting to a harmless no-op."""
    try:
        return ACTION_REGISTRY[action.strip().upper()]
    except KeyError as exc:
        raise UnknownActionError(action) from exc


def is_registered(action: str) -> bool:
    return action.strip().upper() in ACTION_REGISTRY


def combine(effects: list[ActionEffect]) -> ActionEffect:
    """Superpose concurrently-active effects into one aggregate."""
    if not effects:
        return ACTION_REGISTRY["NO_OP"]
    authority = 1.0
    for effect in effects:
        authority = min(authority, effect.torque_authority)
    return ActionEffect(
        action="+".join(e.action for e in effects),
        subsystem=effects[0].subsystem,
        summary="; ".join(e.summary for e in effects),
        load_delta_w=sum(e.load_delta_w for e in effects),
        heater_delta_w=sum(e.heater_delta_w for e in effects),
        internal_heat_delta_w=sum(e.internal_heat_delta_w for e in effects),
        wheel_desaturate=any(e.wheel_desaturate for e in effects),
        commanded_slew_deg_s=max((e.commanded_slew_deg_s for e in effects), default=0.0),
        torque_authority=authority,
    )
