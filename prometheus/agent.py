"""PROMETHEUS - validate recovery options against digital-twin physics.

Each option from HERMES is simulated forward across the full horizon at
1-second resolution through all three twins simultaneously, because the
subsystems are coupled: a heater is an electrical load *and* a heat source, and
a wheel desaturation costs power. The four hard limits are evaluated at every
single step, not just at the end, so a transient excursion cannot hide between
samples.

Two rules make this gate real rather than decorative:

1. Any option that violates a limit at any step is UNSAFE, and
   ``safe_options`` excludes it from what the operator is ever shown.
2. An action absent from the validated command dictionary cannot be simulated,
   so it is rejected rather than treated as a harmless no-op. The gate fails
   closed.

PROMETHEUS never edits an option to make it pass, and never re-ranks. It
answers exactly one question per option: does the physics hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import config
from prometheus import actions, adcs_twin, eps_twin, tcs_twin
from schemas import ConstraintViolation, RecoveryOption, ValidatedOption

CONSTRAINT_UNDERVOLTAGE = "battery_voltage_min_v"
CONSTRAINT_OVERTEMP = "battery_temp_max_c"
CONSTRAINT_ATTITUDE = "attitude_error_max_deg"
CONSTRAINT_POWER_DEFICIT = "sunlit_power_deficit_w"
CONSTRAINT_UNREGISTERED = "unregistered_action"


@dataclass(frozen=True)
class SpacecraftState:
    """Physical condition at the moment validation is requested.

    Populated from live telemetry. ``total_load_w`` is the whole electrical
    load including any heater power, and ``heater_w`` is the heater portion of
    it, so an action that turns heaters off can debit both correctly.
    """

    battery_soc: float
    battery_temp_c: float
    attitude_error_deg: float
    body_rate_deg_s: float
    wheel_rpm: float
    total_load_w: float
    heater_w: float
    solar_current_a: float
    eclipse: bool
    # Installed heater capacity. Commanding heaters on when they are already at
    # capacity adds nothing, just as commanding them off when already off does.
    heater_capacity_w: float = 60.0


@dataclass(frozen=True)
class TwinLimits:
    battery_voltage_min_v: float = config.BATTERY_VOLTAGE_MIN_V
    battery_temp_max_c: float = config.BATTERY_TEMP_MAX_C
    attitude_error_max_deg: float = config.ATTITUDE_ERROR_MAX_DEG
    power_deficit_max_w: float = config.POWER_DEFICIT_MAX_W


@dataclass
class Trajectory:
    """Per-step history, kept for margins, plots and runbook evidence."""

    time_s: list[float] = field(default_factory=list)
    battery_voltage_v: list[float] = field(default_factory=list)
    battery_soc: list[float] = field(default_factory=list)
    battery_temp_c: list[float] = field(default_factory=list)
    attitude_error_deg: list[float] = field(default_factory=list)
    wheel_rpm: list[float] = field(default_factory=list)
    load_w: list[float] = field(default_factory=list)
    power_deficit_w: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.time_s)


@dataclass
class ValidationResult:
    option: RecoveryOption
    verdict: str
    violations: list[ConstraintViolation]
    margins: dict[str, float]
    twin_summary: str
    trajectory: Trajectory

    @property
    def is_safe(self) -> bool:
        return self.verdict == "TWIN_OK"

    def to_schema(self) -> ValidatedOption:
        return ValidatedOption(
            option=self.option,
            verdict="TWIN_OK" if self.is_safe else "UNSAFE",
            violations=self.violations,
            margins=self.margins,
            twin_summary=self.twin_summary,
        )


def _effect_schedule(
    option: RecoveryOption, horizon_steps: int
) -> list[actions.ActionEffect]:
    """Cumulative effect active at each step.

    A recovery option is a command sequence: its steps are uplinked in order and
    their effects persist once commanded, so by the final interval every step is
    in force. Steps divide the horizon evenly.
    """
    if not option.steps:
        return [actions.ACTION_REGISTRY["NO_OP"]] * horizon_steps

    resolved = [actions.resolve(step.action) for step in option.steps]
    per_step = max(1, horizon_steps // len(resolved))

    schedule: list[actions.ActionEffect] = []
    for index in range(horizon_steps):
        active = min(len(resolved), index // per_step + 1)
        schedule.append(actions.combine(resolved[:active]))
    return schedule


def validate_option(
    option: RecoveryOption,
    state: SpacecraftState,
    limits: TwinLimits | None = None,
    horizon_steps: int = config.TWIN_SIM_STEPS,
    dt: float = config.TWIN_SIM_DT_S,
    eps_params: eps_twin.EpsParameters | None = None,
    tcs_params: tcs_twin.TcsParameters | None = None,
    adcs_params: adcs_twin.AdcsParameters | None = None,
) -> ValidationResult:
    """Simulate one option forward and check every hard limit at every step."""
    limits = limits or TwinLimits()
    eps_params = eps_params or eps_twin.EpsParameters()
    tcs_params = tcs_params or tcs_twin.TcsParameters()
    adcs_params = adcs_params or adcs_twin.AdcsParameters()

    # Fail closed on anything the command dictionary does not describe.
    unregistered = [
        step.action for step in option.steps if not actions.is_registered(step.action)
    ]
    if unregistered:
        violations = [
            ConstraintViolation(
                constraint=CONSTRAINT_UNREGISTERED, limit=0.0, observed=1.0, step_index=0
            )
        ]
        return ValidationResult(
            option=option,
            verdict="UNSAFE",
            violations=violations,
            margins={},
            twin_summary=(
                "Cannot be simulated: action(s) "
                + ", ".join(sorted(set(unregistered)))
                + " are not in the validated command dictionary. Rejected rather "
                "than assumed harmless."
            ),
            trajectory=Trajectory(),
        )

    schedule = _effect_schedule(option, horizon_steps)

    eps_state = eps_twin.EpsState(soc=state.battery_soc)
    tcs_state = tcs_twin.TcsState(temperature_c=state.battery_temp_c)
    adcs_state = adcs_twin.AdcsState(
        attitude_error_deg=state.attitude_error_deg,
        body_rate_deg_s=state.body_rate_deg_s,
        wheel_rpm=state.wheel_rpm,
    )

    trajectory = Trajectory()
    violations: list[ConstraintViolation] = []
    seen_constraints: set[str] = set()

    def record(constraint: str, limit: float, observed: float, index: int) -> None:
        """Keep the first excursion per constraint; that is the actionable one."""
        if constraint in seen_constraints:
            return
        seen_constraints.add(constraint)
        violations.append(
            ConstraintViolation(
                constraint=constraint, limit=limit, observed=observed, step_index=index
            )
        )

    for index in range(horizon_steps):
        effect = schedule[index]

        # Heater power is bounded by what is physically installed, so commanding
        # a heater off that is already off changes nothing. The heater portion of
        # the load delta is therefore recomputed from the achieved heater change
        # rather than taken at face value.
        heater_w = min(
            state.heater_capacity_w, max(0.0, state.heater_w + effect.heater_delta_w)
        )
        achieved_heater_delta = heater_w - state.heater_w
        non_heater_delta = effect.load_delta_w - effect.heater_delta_w
        load_w = max(0.0, state.total_load_w + non_heater_delta + achieved_heater_delta)

        eps_inputs = eps_twin.EpsInputs(
            load_w=load_w,
            solar_current_a=state.solar_current_a,
            eclipse=state.eclipse,
        )
        tcs_inputs = tcs_twin.TcsInputs(
            heater_w=heater_w,
            internal_heat_w=effect.internal_heat_delta_w,
            eclipse=state.eclipse,
        )
        adcs_inputs = adcs_twin.AdcsInputs(
            commanded_rate_deg_s=effect.commanded_slew_deg_s,
            desaturate=effect.wheel_desaturate,
            torque_authority=effect.torque_authority,
        )

        eps_state = eps_twin.step(eps_state, eps_inputs, eps_params, dt)
        tcs_state = tcs_twin.step(tcs_state, tcs_inputs, tcs_params, dt)
        adcs_state = adcs_twin.step(adcs_state, adcs_inputs, adcs_params, dt)

        voltage = eps_twin.terminal_voltage(eps_state.soc, eps_inputs, eps_params)
        deficit = eps_twin.power_deficit_w(eps_inputs, eps_params)
        attitude_error = abs(adcs_state.attitude_error_deg)

        trajectory.time_s.append((index + 1) * dt)
        trajectory.battery_voltage_v.append(voltage)
        trajectory.battery_soc.append(eps_state.soc)
        trajectory.battery_temp_c.append(tcs_state.temperature_c)
        trajectory.attitude_error_deg.append(attitude_error)
        trajectory.wheel_rpm.append(adcs_state.wheel_rpm)
        trajectory.load_w.append(load_w)
        trajectory.power_deficit_w.append(deficit)

        if voltage < limits.battery_voltage_min_v:
            record(CONSTRAINT_UNDERVOLTAGE, limits.battery_voltage_min_v, voltage, index)
        if tcs_state.temperature_c > limits.battery_temp_max_c:
            record(
                CONSTRAINT_OVERTEMP,
                limits.battery_temp_max_c,
                tcs_state.temperature_c,
                index,
            )
        if attitude_error > limits.attitude_error_max_deg:
            record(
                CONSTRAINT_ATTITUDE,
                limits.attitude_error_max_deg,
                attitude_error,
                index,
            )
        # In eclipse the battery is expected to carry the load; a deficit only
        # indicates an unrecoverable energy balance while the array is lit.
        if not state.eclipse and deficit > limits.power_deficit_max_w:
            record(
                CONSTRAINT_POWER_DEFICIT, limits.power_deficit_max_w, deficit, index
            )

    margins = {
        "min_battery_voltage_v": min(trajectory.battery_voltage_v),
        "battery_voltage_margin_v": min(trajectory.battery_voltage_v)
        - limits.battery_voltage_min_v,
        "max_battery_temp_c": max(trajectory.battery_temp_c),
        "battery_temp_margin_c": limits.battery_temp_max_c
        - max(trajectory.battery_temp_c),
        "max_attitude_error_deg": max(trajectory.attitude_error_deg),
        "attitude_error_margin_deg": limits.attitude_error_max_deg
        - max(trajectory.attitude_error_deg),
        "final_battery_soc": trajectory.battery_soc[-1],
        "max_wheel_rpm": max(abs(rpm) for rpm in trajectory.wheel_rpm),
        "peak_load_w": max(trajectory.load_w),
    }

    verdict = "UNSAFE" if violations else "TWIN_OK"
    horizon_s = horizon_steps * dt

    if violations:
        first = min(violations, key=lambda v: v.step_index)
        summary = (
            f"UNSAFE: {first.constraint} breached at t={first.step_index * dt:.0f}s "
            f"(observed {first.observed:.2f} against limit {first.limit:.2f}). "
            f"{len(violations)} constraint(s) violated over a {horizon_s:.0f}s horizon."
        )
    else:
        summary = (
            f"TWIN_OK across {horizon_steps} steps ({horizon_s:.0f}s): "
            f"battery held at or above {margins['min_battery_voltage_v']:.2f}V "
            f"(margin {margins['battery_voltage_margin_v']:.2f}V), peaked at "
            f"{margins['max_battery_temp_c']:.2f}C "
            f"(margin {margins['battery_temp_margin_c']:.2f}C), pointing error "
            f"within {margins['max_attitude_error_deg']:.3f}deg "
            f"(margin {margins['attitude_error_margin_deg']:.3f}deg)."
        )

    return ValidationResult(
        option=option,
        verdict=verdict,
        violations=violations,
        margins=margins,
        twin_summary=summary,
        trajectory=trajectory,
    )


def validate_options(
    options: list[RecoveryOption], state: SpacecraftState, **kwargs
) -> list[ValidationResult]:
    """Validate every option independently, preserving the order received."""
    return [validate_option(option, state, **kwargs) for option in options]


def safe_options(results: list[ValidationResult]) -> list[ValidatedOption]:
    """Only TWIN_OK options, in schema form, for the human approval gate.

    UNSAFE options are absent here by construction - they are never offered to
    an operator. They remain in the full result list so CHRONICLE can document
    what was considered and why it was rejected.
    """
    return [result.to_schema() for result in results if result.is_safe]


def rejected_options(results: list[ValidationResult]) -> list[ValidatedOption]:
    """UNSAFE options, for the audit trail only - never for the approval gate."""
    return [result.to_schema() for result in results if not result.is_safe]
