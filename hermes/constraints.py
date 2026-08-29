"""Static checks HERMES runs while planning, before any twin is involved.

These are the observations the planning loop reasons against: propose a step,
check it, keep it or drop it. They are deliberately *not* a second copy of
PROMETHEUS. The division:

    HERMES      cheap algebra on the commanded configuration - is this plan
                self-contradictory, does it act on the failed component, does
                the steady-state power balance close, is the heat going the
                right way
    PROMETHEUS  integrates the coupled ODEs over the full horizon and checks
                every hard limit at every step

The distinction that matters is time. Nothing here integrates anything, so
nothing here can see a transient: a battery that creeps past 35 C at t=182 s, or
a pointing error that peaks at t=117 s, are invisible to every check in this
file and are exactly what the twin is for. So these checks can reject a plan,
but they can never certify one. PROMETHEUS remains the only authority on safety,
and the demo deliberately shows it rejecting plans that pass everything here.

Where a check needs battery algebra it calls the EPS twin's own steady-state
functions rather than restating them, so the two components cannot drift into
disagreeing about the same physics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from prometheus import actions, eps_twin
from prometheus.agent import SpacecraftState

Severity = Literal["BLOCKING", "ADVISORY"]

# Planning floor for battery temperature. An engineering assumption, not a
# mission requirement: charging lithium-ion below freezing plates lithium on the
# anode, so a plan that removes heater power from a near-freezing pack is refused
# even though nothing in the twin's limits forbids it. See check_thermal_floor.
BATTERY_COLD_GUARD_C = 5.0

# How close to the maximum battery temperature counts as "must not add heat".
# Planning margin, again an assumption: at the limit itself it is already too late
# for a plan whose net effect is to warm the pack.
COOLING_REQUIRED_MARGIN_C = 7.0

# Commands that cannot sensibly be in the same plan. Ordered pairs are stored
# unordered - a plan containing both in either order is contradictory.
CONTRADICTIONS: tuple[tuple[str, str, str], ...] = (
    ("HEATER_ON", "HEATER_OFF", "commands the same heater string both on and off"),
    (
        "HEATER_ON",
        "HEATER_DUTY_REDUCE",
        "raises and lowers heater power in the same plan",
    ),
    ("PAYLOAD_ON", "PAYLOAD_OFF", "commands the payload both on and off"),
    (
        "PAYLOAD_ON",
        "PAYLOAD_DUTY_REDUCE",
        "restores and derates the payload in the same plan",
    ),
    (
        "PAYLOAD_OFF",
        "PAYLOAD_DUTY_REDUCE",
        "derating a payload that the same plan powers down is wasted uplink",
    ),
    (
        "WHEEL_DISABLE",
        "PRECISION_SLEW",
        "commands a precision slew with the wheel it just took offline",
    ),
    (
        "WHEEL_DISABLE",
        "WHEEL_DESATURATE",
        "offloads momentum through a wheel the same plan disables",
    ),
    (
        "SWITCH_TO_OMNI",
        "ANTENNA_REPOINT",
        "repoints the high-gain antenna after failing over away from it",
    ),
    (
        "SWITCH_TO_OMNI",
        "TX_POWER_INCREASE",
        "raises high-gain transmit power after switching to the omni",
    ),
    (
        "ENTER_SAFE_MODE",
        "PAYLOAD_ON",
        "restores the payload while entering a posture that sheds it",
    ),
    # Safe mode already sheds the loads below. Commanding it *and* them adds their
    # effects twice, which would let a plan claim savings it has not made - the
    # registry's -70 W for safe mode is the aggregate, not an extra.
    (
        "ENTER_SAFE_MODE",
        "LOAD_SHED_NONESSENTIAL",
        "safe mode already sheds non-essential loads, so commanding both counts "
        "the same watts twice",
    ),
    (
        "ENTER_SAFE_MODE",
        "PAYLOAD_OFF",
        "safe mode already powers the payload down, so commanding both counts the "
        "same watts twice",
    ),
    (
        "ENTER_SAFE_MODE",
        "PAYLOAD_DUTY_REDUCE",
        "safe mode already sheds the payload entirely",
    ),
    (
        "ENTER_SAFE_MODE",
        "DOWNLINK_RATE_REDUCE",
        "safe mode already drops the downlink to its minimum posture",
    ),
    (
        "ENTER_SAFE_MODE",
        "PRECISION_SLEW",
        "commands a precision slew while entering sun-pointing safe mode",
    ),
    (
        "ENTER_SAFE_MODE",
        "TX_POWER_INCREASE",
        "raises transmit power while shedding non-essential loads",
    ),
)


@dataclass(frozen=True)
class Finding:
    """One thing wrong, or worth saying, about a candidate plan.

    BLOCKING means the planner must not keep the step that caused it. ADVISORY
    is recorded and shown to the operator but does not stop the plan: a plan can
    be worth offering while still carrying a cost worth knowing about.
    """

    check: str
    severity: Severity
    detail: str
    observed: float = 0.0
    limit: float = 0.0

    @property
    def blocking(self) -> bool:
        return self.severity == "BLOCKING"


def _aggregate(action_names: list[str]) -> actions.ActionEffect:
    return actions.combine([actions.resolve(name) for name in action_names])


def commanded_load_w(action_names: list[str], state: SpacecraftState) -> float:
    """Total electrical load once these commands are in force.

    Heater power is bounded by installed capacity, so the heater share of a load
    delta is recomputed from the change actually achieved. This mirrors what
    PROMETHEUS does per step, deliberately: if the two disagreed about the load a
    plan commands, the pre-check would be screening a different plan from the one
    the twin simulates.
    """
    effect = _aggregate(action_names)
    heater_w = min(
        state.heater_capacity_w, max(0.0, state.heater_w + effect.heater_delta_w)
    )
    achieved_heater_delta = heater_w - state.heater_w
    non_heater_delta = effect.load_delta_w - effect.heater_delta_w
    return max(0.0, state.total_load_w + non_heater_delta + achieved_heater_delta)


def check_registered(action_names: list[str]) -> list[Finding]:
    """Every action must be in PROMETHEUS's command dictionary.

    First check for a reason: an unregistered action cannot be simulated, so a
    plan carrying one can never be validated. HERMES refuses it at source rather
    than emitting a plan it knows the twin will reject.
    """
    return [
        Finding(
            check="unregistered_action",
            severity="BLOCKING",
            detail=(
                f"{name} is not in the validated command dictionary, so no twin "
                "can simulate it"
            ),
        )
        for name in action_names
        if not actions.is_registered(name)
    ]


def check_contradictions(action_names: list[str]) -> list[Finding]:
    """No plan may command a thing and its opposite."""
    present = {name.strip().upper() for name in action_names}
    return [
        Finding(
            check="contradictory_actions",
            severity="BLOCKING",
            detail=f"{first} with {second}: {reason}",
        )
        for first, second, reason in CONTRADICTIONS
        if first in present and second in present
    ]


def check_effective(action_names: list[str], state: SpacecraftState) -> list[Finding]:
    """Drop steps that cannot change anything in the current configuration.

    A plan that commands heaters off when they are already off looks like a
    response and achieves nothing; worse, it will validate cleanly, because doing
    nothing is safe. Advisory rather than blocking only where the step is merely
    redundant.
    """
    present = {name.strip().upper() for name in action_names}
    findings: list[Finding] = []

    if state.heater_w <= 0.0:
        for name in ("HEATER_OFF", "HEATER_DUTY_REDUCE"):
            if name in present:
                findings.append(
                    Finding(
                        check="ineffective_action",
                        severity="BLOCKING",
                        detail=(
                            f"{name} cannot help: heater power is already 0.0 W, so "
                            "this step would validate cleanly while changing nothing"
                        ),
                        observed=state.heater_w,
                    )
                )
    if state.heater_w >= state.heater_capacity_w and "HEATER_ON" in present:
        findings.append(
            Finding(
                check="ineffective_action",
                severity="BLOCKING",
                detail=(
                    f"HEATER_ON cannot help: heaters are already at their installed "
                    f"capacity of {state.heater_capacity_w:.0f} W"
                ),
                observed=state.heater_w,
                limit=state.heater_capacity_w,
            )
        )
    if "WHEEL_DESATURATE" in present and abs(state.wheel_rpm) < 100.0:
        findings.append(
            Finding(
                check="ineffective_action",
                severity="ADVISORY",
                detail=(
                    f"WHEEL_DESATURATE has little to offload at "
                    f"{state.wheel_rpm:.0f} rpm"
                ),
                observed=abs(state.wheel_rpm),
                limit=100.0,
            )
        )
    return findings


def check_power_balance(
    action_names: list[str],
    state: SpacecraftState,
    params: eps_twin.EpsParameters | None = None,
) -> list[Finding]:
    """Does the steady-state power balance close under this configuration?

    Uses the EPS twin's own algebra at the *current* state of charge, with no
    integration. That catches a plan whose commanded load the array cannot cover
    while sunlit, or that sags the bus the moment it is applied. It cannot catch
    a bus that sags later as the pack drains - that needs the twin.
    """
    params = params or eps_twin.EpsParameters()
    load_w = commanded_load_w(action_names, state)

    inputs = eps_twin.EpsInputs(
        load_w=load_w, solar_current_a=state.solar_current_a, eclipse=state.eclipse
    )
    baseline_inputs = eps_twin.EpsInputs(
        load_w=state.total_load_w,
        solar_current_a=state.solar_current_a,
        eclipse=state.eclipse,
    )
    findings: list[Finding] = []

    deficit = eps_twin.power_deficit_w(inputs, params)
    baseline_deficit = eps_twin.power_deficit_w(baseline_inputs, params)
    if not state.eclipse and deficit > 0.0:
        # A deficit that already exists is frequently the anomaly being recovered
        # from, so refusing every plan that fails to erase it would refuse all
        # partial progress. What is not acceptable is a plan that makes it worse.
        worsens = deficit > baseline_deficit + 1e-9
        findings.append(
            Finding(
                check="sunlit_power_deficit",
                severity="BLOCKING" if worsens else "ADVISORY",
                detail=(
                    f"commanded load of {load_w:.1f} W exceeds array output of "
                    f"{eps_twin.solar_power_w(inputs, params):.1f} W while sunlit"
                    + (
                        f", widening the existing {baseline_deficit:.1f} W deficit"
                        if worsens
                        else f"; the {baseline_deficit:.1f} W deficit already present "
                        "is not fully closed by this plan"
                    )
                ),
                observed=deficit,
                limit=baseline_deficit if worsens else 0.0,
            )
        )

    voltage = eps_twin.terminal_voltage(state.battery_soc, inputs, params)
    if voltage < config_battery_voltage_min():
        findings.append(
            Finding(
                check="immediate_undervoltage",
                severity="BLOCKING",
                detail=(
                    f"bus sags to {voltage:.2f} V on application at "
                    f"{state.battery_soc:.0%} state of charge"
                ),
                observed=voltage,
                limit=config_battery_voltage_min(),
            )
        )
    return findings


def config_battery_voltage_min() -> float:
    """Read the limit from config at call time, not import time.

    PROMETHEUS's limit and this one must be the same number; importing it lazily
    keeps a test free to patch config without import order deciding whether the
    patch took effect.
    """
    import config

    return config.BATTERY_VOLTAGE_MIN_V


def check_thermal_direction(
    action_names: list[str], state: SpacecraftState, cooling_required: bool
) -> list[Finding]:
    """For an over-temperature fault, the net heat must go the right way.

    A sign check, not a temperature prediction. Whether the plan cools *enough*
    is a question about a 300-second trajectory, which only the twin can answer.
    """
    if not cooling_required:
        return []
    effect = _aggregate(action_names)
    net_heat_delta = effect.heater_delta_w + effect.internal_heat_delta_w
    if net_heat_delta > 0.0:
        return [
            Finding(
                check="thermal_direction",
                severity="BLOCKING",
                detail=(
                    f"plan adds {net_heat_delta:.1f} W of heat while the battery is "
                    f"at {state.battery_temp_c:.1f} C and needs to cool"
                ),
                observed=net_heat_delta,
                limit=0.0,
            )
        ]
    return []


def check_thermal_floor(
    action_names: list[str], state: SpacecraftState
) -> list[Finding]:
    """Do not take heat away from an already-cold battery.

    This check exists because the planner is strongly drawn to heater power: it
    is the cheapest watts on the spacecraft in both load and mission impact, so a
    search optimising cost-effectiveness will reach for it first every time.

    It has to live here rather than in the twin. PROMETHEUS enforces the four
    limits in the mission requirements, and those include a maximum battery
    temperature but no minimum, so a plan that cold-soaks the pack passes the
    twin cleanly. Until a lower limit is specified, HERMES declining the tactic
    is the only thing standing in the way, and that is worth stating plainly
    rather than relying on a check that does not exist.
    """
    present = {name.strip().upper() for name in action_names}
    reducing = present & {"HEATER_OFF", "HEATER_DUTY_REDUCE"}
    if reducing and state.battery_temp_c <= BATTERY_COLD_GUARD_C:
        return [
            Finding(
                check="battery_cold_guard",
                severity="BLOCKING",
                detail=(
                    f"{sorted(reducing)[0]} would remove heat from a pack already at "
                    f"{state.battery_temp_c:.1f} C, at or below the "
                    f"{BATTERY_COLD_GUARD_C:.1f} C planning floor"
                ),
                observed=state.battery_temp_c,
                limit=BATTERY_COLD_GUARD_C,
            )
        ]
    return []


def check_control_authority(action_names: list[str]) -> list[Finding]:
    """Do not demand attitude control the plan itself has given away."""
    effect = _aggregate(action_names)
    if effect.commanded_slew_deg_s > 0.0 and effect.torque_authority <= 0.0:
        return [
            Finding(
                check="no_control_authority",
                severity="BLOCKING",
                detail=(
                    f"plan commands a {effect.commanded_slew_deg_s:.3f} deg/s slew "
                    "with zero remaining wheel torque authority"
                ),
                observed=effect.torque_authority,
                limit=0.0,
            )
        ]
    return []


def check_all(
    action_names: list[str],
    state: SpacecraftState,
    cooling_required: bool = False,
    params: eps_twin.EpsParameters | None = None,
) -> list[Finding]:
    """Run every static check over a candidate step list.

    Registration is checked first and short-circuits: the later checks resolve
    actions through the registry and would raise on an unknown one.
    """
    unregistered = check_registered(action_names)
    if unregistered:
        return unregistered

    return [
        *check_contradictions(action_names),
        *check_effective(action_names, state),
        *check_power_balance(action_names, state, params),
        *check_thermal_direction(action_names, state, cooling_required),
        *check_thermal_floor(action_names, state),
        *check_control_authority(action_names),
    ]


def cooling_required(state: SpacecraftState) -> bool:
    """Whether a plan for this state must not add net heat.

    Derived from the measured pack temperature rather than from the anomaly
    label. The label says what ARGUS called the event; the temperature says
    whether heat is currently the problem, and those come apart - the eclipse
    power-deficit scenario is reported as BATT_THERMAL while the pack sits at
    14 C, where adding heat is not the hazard.
    """
    import config

    return state.battery_temp_c >= config.BATTERY_TEMP_MAX_C - COOLING_REQUIRED_MARGIN_C


def blocking(findings: list[Finding]) -> list[Finding]:
    return [finding for finding in findings if finding.blocking]
