"""ARES: execute an approved recovery option, and refuse to execute anything else.

    report = execute(option_id, approval, validated_options, uplink)

This is the only component that can change the spacecraft, so almost all of it is
refusal. Five conditions are checked before a single command is sent, and each one
exists because skipping it produces a specific bad outcome:

    an approval record must exist                  - or nothing authorised this
    it must name the option being executed         - or consent was for something else
    the option must be in the validated set        - or the twin never saw it
    its verdict must be TWIN_OK                    - or the twin rejected it
    every command must be in the registry          - or nothing could simulate it

There is no force flag, no dry-run bypass, and no default-allow branch. The
approval check is not a parameter.

After the sequence, ARES measures. An acknowledgement is not proof: a stuck heater
relay acknowledges a command it cannot honour, so the ack and the effect are
checked separately and the incident is only closed when the post-execution
parameters are actually within limits. An execution that acks cleanly and leaves
the spacecraft out of limits is reported as a failure, because that is what it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import config
import schemas
from ares import uplink as uplink_mod
from prometheus import actions


class ExecutionRefused(RuntimeError):
    """Raised when the preconditions for execution are not met.

    An exception rather than a return value on purpose: a caller that forgets to
    inspect a status field would proceed, and the failure mode of proceeding here
    is commanding a spacecraft without authorisation.
    """


@dataclass
class ExecutionReport:
    option_id: str
    records: list[schemas.ExecutionRecord] = field(default_factory=list)
    commands_sent: list[str] = field(default_factory=list)
    telemetry_before: dict[str, float] = field(default_factory=dict)
    telemetry_after: dict[str, float] = field(default_factory=dict)
    limit_checks: dict[str, dict[str, float | bool]] = field(default_factory=dict)
    succeeded: bool = False
    aborted_at: str | None = None
    summary: str = ""

    @property
    def status(self) -> schemas.IncidentStatus:
        return "CLOSED" if self.succeeded else "EXECUTING"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _record(
    step: schemas.ExecutionStepName,
    status: str,
    log: str,
    clock: Callable[[], str],
) -> schemas.ExecutionRecord:
    return schemas.ExecutionRecord(
        step=step,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        log=log,
        timestamp=clock(),
    )


def authorise(
    option_id: str | None,
    approval: schemas.ApprovalRecord | None,
    validated_options: list[schemas.ValidatedOption],
) -> schemas.ValidatedOption:
    """Return the option ARES is permitted to execute, or refuse.

    Separated from ``execute`` so the authorisation rules can be read, and tested,
    without a transport in the way.
    """
    if approval is None:
        raise ExecutionRefused(
            "no approval record: execution requires explicit human approval and "
            "there is no bypass in this system"
        )
    if not option_id:
        raise ExecutionRefused("no option identified for execution")
    if approval.option_id != option_id:
        raise ExecutionRefused(
            f"approval is for {approval.option_id} but execution was requested for "
            f"{option_id}; consent does not transfer between options"
        )
    if not approval.operator.strip():
        raise ExecutionRefused("approval record names no operator, so it is not attributable")

    match = next(
        (item for item in validated_options if item.option.option_id == option_id), None
    )
    if match is None:
        raise ExecutionRefused(
            f"{option_id} is not in the validated set, so PROMETHEUS never simulated "
            "it; an unvalidated option cannot be executed"
        )
    if match.verdict != "TWIN_OK":
        breached = ", ".join(sorted({v.constraint for v in match.violations})) or "unknown"
        raise ExecutionRefused(
            f"{option_id} was rejected by the twin ({breached}); an UNSAFE option is "
            "never executed regardless of who approved it"
        )
    unregistered = [
        step.action for step in match.option.steps if not actions.is_registered(step.action)
    ]
    if unregistered:
        raise ExecutionRefused(
            "option contains command(s) absent from the validated command "
            f"dictionary: {', '.join(sorted(set(unregistered)))}"
        )
    if not match.option.steps:
        raise ExecutionRefused(f"{option_id} contains no steps, so there is nothing to execute")
    return match


def check_limits(telemetry: uplink_mod.Telemetry) -> dict[str, dict[str, float | bool]]:
    """Post-execution parameter check against the same limits the twin enforces.

    Uses config directly so ARES cannot drift from PROMETHEUS about what counts as
    in-limits, which would let an execution be declared nominal against a
    different standard from the one the plan was validated to.
    """
    checks = {
        "battery_voltage_v": {
            "observed": round(telemetry.battery_voltage_v, 3),
            "limit": config.BATTERY_VOLTAGE_MIN_V,
            "within": telemetry.battery_voltage_v >= config.BATTERY_VOLTAGE_MIN_V,
        },
        "battery_temp_c": {
            "observed": round(telemetry.battery_temp_c, 3),
            "limit": config.BATTERY_TEMP_MAX_C,
            "within": telemetry.battery_temp_c <= config.BATTERY_TEMP_MAX_C,
        },
        "attitude_error_deg": {
            "observed": round(telemetry.attitude_error_deg, 4),
            "limit": config.ATTITUDE_ERROR_MAX_DEG,
            "within": telemetry.attitude_error_deg <= config.ATTITUDE_ERROR_MAX_DEG,
        },
    }
    return checks


def execute(
    option_id: str | None,
    approval: schemas.ApprovalRecord | None,
    validated_options: list[schemas.ValidatedOption],
    uplink: uplink_mod.Uplink,
    clock: Callable[[], str] = _now,
) -> ExecutionReport:
    """Uplink an approved option and confirm the spacecraft afterwards."""
    validated = authorise(option_id, approval, validated_options)
    option = validated.option
    report = ExecutionReport(option_id=option.option_id)

    before = uplink.telemetry()
    report.telemetry_before = before.as_dict()
    report.records.append(
        _record(
            "SEQUENCE_INIT",
            "OK",
            (
                f"Sequence for {option.option_id} authorised by {approval.operator} "  # type: ignore[union-attr]
                f"at {approval.timestamp}; {len(option.steps)} command(s), twin "  # type: ignore[union-attr]
                f"verdict {validated.verdict}"
            ),
            clock,
        )
    )

    for step in option.steps:
        report.records.append(
            _record(
                "UPLINK_TX",
                "RUNNING",
                f"{step.step_id} transmitting {step.action} to {step.target_subsystem}",
                clock,
            )
        )
        result = uplink.send(step.action)
        report.commands_sent.append(result.command)

        if not result.accepted:
            report.records.append(
                _record(
                    "CMD_ACK",
                    "FAILED",
                    f"{step.step_id} {step.action} not accepted: {result.detail}",
                    clock,
                )
            )
            report.aborted_at = step.step_id
            report.succeeded = False
            report.telemetry_after = uplink.telemetry().as_dict()
            report.limit_checks = check_limits(uplink.telemetry())
            report.summary = (
                f"Aborted at {step.step_id}: {step.action} was not accepted "
                f"({result.detail}). Remaining commands were not sent, because a "
                "sequence that has already diverged from the validated plan is no "
                "longer the plan the twin approved."
            )
            return report

        report.records.append(
            _record(
                "CMD_ACK",
                "OK",
                f"{step.step_id} {step.action} {result.detail}; expected: "
                f"{step.expected_response}",
                clock,
            )
        )

    after = uplink.telemetry()
    report.telemetry_after = after.as_dict()
    report.limit_checks = check_limits(after)

    report.records.append(
        _record(
            "EXEC_MONITOR",
            "OK",
            (
                "Post-sequence telemetry: "
                f"{after.battery_voltage_v:.2f} V, {after.battery_temp_c:.2f} C, "
                f"{after.attitude_error_deg:.3f} deg, {after.wheel_rpm:.0f} rpm, "
                f"load {after.load_w:.0f} W"
            ),
            clock,
        )
    )

    breaches = [name for name, check in report.limit_checks.items() if not check["within"]]
    if breaches:
        report.records.append(
            _record(
                "PARAM_NOMINAL",
                "FAILED",
                (
                    "Parameters outside limits after execution: "
                    + ", ".join(
                        f"{name} at {report.limit_checks[name]['observed']} against "
                        f"limit {report.limit_checks[name]['limit']}"
                        for name in breaches
                    )
                ),
                clock,
            )
        )
        report.succeeded = False
        report.summary = (
            f"All {len(option.steps)} command(s) acknowledged, but the spacecraft is "
            f"still outside limits on {', '.join(breaches)}. The incident stays open: "
            "an acknowledgement is not a recovery, and closing here would record a "
            "success that did not happen."
        )
        return report

    report.records.append(
        _record(
            "PARAM_NOMINAL",
            "OK",
            "All monitored parameters within mission limits after execution",
            clock,
        )
    )
    report.records.append(
        _record(
            "INCIDENT_CLOSED",
            "OK",
            f"{option.option_id} executed and confirmed; incident closed",
            clock,
        )
    )
    report.succeeded = True
    report.summary = (
        f"Executed {len(option.steps)} command(s) for {option.option_id} "
        f"({' -> '.join(step.action for step in option.steps)}), approved by "
        f"{approval.operator}. "  # type: ignore[union-attr]
        f"Battery {before.battery_temp_c:.1f} C -> {after.battery_temp_c:.1f} C, "
        f"bus {before.battery_voltage_v:.2f} V -> {after.battery_voltage_v:.2f} V, "
        f"pointing {before.attitude_error_deg:.3f} -> {after.attitude_error_deg:.3f} deg. "
        "All monitored parameters within limits."
    )
    return report
