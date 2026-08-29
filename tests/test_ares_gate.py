"""Gate tests for ARES.

ARES is the only component that can change the spacecraft, so what is pinned here
is mostly what it refuses:

    no approval record, no execution - and there is no flag that changes this
    an approval for one option does not authorise a different one
    an option the twin never saw cannot be executed
    an option the twin rejected cannot be executed, whoever approved it
    a command outside the registry cannot be executed
    a rejected command aborts the sequence instead of continuing
    an acknowledged command that had no effect is reported as a failure

The last one is the one that matters most. Ack and effect are different things: a
stuck relay acknowledges the command it cannot honour, and a system that treated
the ack as proof would close an incident on a spacecraft that is still too hot.
"""

from __future__ import annotations

import pytest

import config
import schemas
from ares import agent, uplink
from prometheus import actions
from prometheus import agent as prometheus_agent
from prometheus.agent import SpacecraftState

OPERATOR = "fc.patil"


def _hot_state(**overrides) -> SpacecraftState:
    base = dict(
        battery_temp_c=31.5,
        battery_soc=0.62,
        heater_w=45.0,
        heater_capacity_w=60.0,
        total_load_w=195.0,
        solar_current_a=9.0,
        eclipse=False,
        attitude_error_deg=0.05,
        body_rate_deg_s=0.01,
        wheel_rpm=1800.0,
    )
    base.update(overrides)
    return SpacecraftState(**base)


def _option(
    option_id: str = "OPT-TEST",
    commands: tuple[str, ...] = ("HEATER_OFF",),
    risk: str = "LOW",
) -> schemas.RecoveryOption:
    return schemas.RecoveryOption(
        option_id=option_id,
        name="test option",
        steps=[
            schemas.RecoveryStep(
                step_id=f"S{index + 1}",
                action=command,
                target_subsystem="TCS",
                expected_response="expected",
            )
            for index, command in enumerate(commands)
        ],
        estimated_time=60.0,
        risk_level=risk,  # type: ignore[arg-type]
        subsystems_affected=["TCS"],
        rationale="test",
    )


def _validated(
    option: schemas.RecoveryOption, verdict: str = "TWIN_OK"
) -> schemas.ValidatedOption:
    return schemas.ValidatedOption(
        option=option,
        verdict=verdict,  # type: ignore[arg-type]
        violations=[]
        if verdict == "TWIN_OK"
        else [
            schemas.ConstraintViolation(
                constraint="battery_voltage",
                limit=config.BATTERY_VOLTAGE_MIN_V,
                observed=20.0,
                step_index=0,
            )
        ],
        margins={},
        twin_summary="test verdict",
    )


def _approval(option_id: str, operator: str = OPERATOR) -> schemas.ApprovalRecord:
    return schemas.ApprovalRecord(
        operator=operator, option_id=option_id, timestamp="2026-03-01T00:00:00Z"
    )


# --------------------------------------------------------------------------
# Authorisation: everything ARES refuses
# --------------------------------------------------------------------------
def test_no_approval_means_no_execution() -> None:
    option = _option()
    with pytest.raises(agent.ExecutionRefused, match="no approval record"):
        agent.execute(
            option.option_id,
            None,
            [_validated(option)],
            uplink.SimulatedUplink(state=_hot_state()),
        )


def test_execute_takes_no_argument_that_can_skip_the_approval_check() -> None:
    """The gate is structural, not a default that a caller can override.

    A ``force`` or ``dry_run`` parameter would be the obvious way for this to rot
    later, so the signature itself is pinned.
    """
    import inspect

    names = set(inspect.signature(agent.execute).parameters)
    assert names == {"option_id", "approval", "validated_options", "uplink", "clock"}
    for forbidden in ("force", "skip_approval", "override", "unsafe", "dry_run"):
        assert forbidden not in names


def test_approval_for_one_option_does_not_authorise_another() -> None:
    approved = _option("OPT-A")
    other = _option("OPT-B", commands=("PAYLOAD_OFF",))
    with pytest.raises(agent.ExecutionRefused, match="consent does not transfer"):
        agent.execute(
            "OPT-B",
            _approval("OPT-A"),
            [_validated(approved), _validated(other)],
            uplink.SimulatedUplink(state=_hot_state()),
        )


def test_an_option_the_twin_never_saw_cannot_be_executed() -> None:
    option = _option("OPT-GHOST")
    with pytest.raises(agent.ExecutionRefused, match="never simulated it"):
        agent.execute(
            "OPT-GHOST",
            _approval("OPT-GHOST"),
            [],
            uplink.SimulatedUplink(state=_hot_state()),
        )


def test_an_option_the_twin_rejected_cannot_be_executed_even_when_approved() -> None:
    """Human approval does not overrule physics.

    An operator under pressure can approve the wrong thing; the twin's rejection is
    the check that survives that, so it has to be the stronger of the two.
    """
    option = _option("OPT-UNSAFE")
    with pytest.raises(agent.ExecutionRefused, match="rejected by the twin"):
        agent.execute(
            "OPT-UNSAFE",
            _approval("OPT-UNSAFE"),
            [_validated(option, verdict="UNSAFE")],
            uplink.SimulatedUplink(state=_hot_state()),
        )


def test_an_unregistered_command_cannot_be_executed() -> None:
    """A command nothing can simulate is a command nothing validated."""
    option = _option("OPT-INVENTED", commands=("VENT_COOLANT",))
    assert not actions.is_registered("VENT_COOLANT")
    with pytest.raises(agent.ExecutionRefused, match="command dictionary"):
        agent.execute(
            "OPT-INVENTED",
            _approval("OPT-INVENTED"),
            [_validated(option)],
            uplink.SimulatedUplink(state=_hot_state()),
        )


def test_an_unattributable_approval_is_refused() -> None:
    option = _option()
    with pytest.raises(agent.ExecutionRefused, match="names no operator"):
        agent.execute(
            option.option_id,
            _approval(option.option_id, operator="   "),
            [_validated(option)],
            uplink.SimulatedUplink(state=_hot_state()),
        )


def test_an_empty_option_is_refused() -> None:
    option = schemas.RecoveryOption(
        option_id="OPT-EMPTY",
        name="nothing",
        steps=[],
        estimated_time=0.0,
        risk_level="LOW",
        subsystems_affected=[],
        rationale="",
    )
    with pytest.raises(agent.ExecutionRefused, match="no steps"):
        agent.execute(
            "OPT-EMPTY",
            _approval("OPT-EMPTY"),
            [_validated(option)],
            uplink.SimulatedUplink(state=_hot_state()),
        )


def test_refusal_sends_nothing() -> None:
    """A refusal must not have already touched the uplink."""
    option = _option("OPT-UNSAFE")
    transport = uplink.SimulatedUplink(state=_hot_state())
    with pytest.raises(agent.ExecutionRefused):
        agent.execute(
            "OPT-UNSAFE",
            _approval("OPT-UNSAFE"),
            [_validated(option, verdict="UNSAFE")],
            transport,
        )
    assert transport.sent == []


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def test_an_approved_option_executes_and_closes_the_incident() -> None:
    option = _option("OPT-MIN", commands=("HEATER_OFF",))
    state = _hot_state()
    transport = uplink.SimulatedUplink(state=state)
    report = agent.execute(
        "OPT-MIN", _approval("OPT-MIN"), [_validated(option)], transport
    )

    assert report.succeeded
    assert report.status == "CLOSED"
    assert transport.sent == ["HEATER_OFF"]

    # Compared against taking no action rather than against the starting
    # temperature: sunlit with a 150 W bus load the battery drifts up either way,
    # so "cooler than it started" is not what the command achieves. What it
    # achieves is a cooler outcome than doing nothing, and that is the claim.
    idle = uplink.SimulatedUplink(state=state)
    idle._integrate()
    assert report.telemetry_after["battery_temp"] < idle.telemetry().battery_temp_c

    steps = [record.step for record in report.records]
    assert steps[0] == "SEQUENCE_INIT"
    assert steps[-1] == "INCIDENT_CLOSED"
    assert "PARAM_NOMINAL" in steps


def test_the_record_names_the_operator_and_the_twin_verdict() -> None:
    """The audit trail has to answer "who authorised this" without another source."""
    option = _option("OPT-MIN")
    report = agent.execute(
        "OPT-MIN",
        _approval("OPT-MIN"),
        [_validated(option)],
        uplink.SimulatedUplink(state=_hot_state()),
    )
    init = report.records[0].log
    assert OPERATOR in init
    assert "TWIN_OK" in init


def test_every_command_produces_a_transmit_and_an_acknowledgement_record() -> None:
    option = _option("OPT-MULTI", commands=("HEATER_OFF", "PAYLOAD_DUTY_REDUCE"))
    report = agent.execute(
        "OPT-MULTI",
        _approval("OPT-MULTI"),
        [_validated(option)],
        uplink.SimulatedUplink(state=_hot_state()),
    )
    assert sum(1 for r in report.records if r.step == "UPLINK_TX") == 2
    assert sum(1 for r in report.records if r.step == "CMD_ACK") == 2
    assert report.commands_sent == ["HEATER_OFF", "PAYLOAD_DUTY_REDUCE"]


def test_a_rejected_command_aborts_the_sequence_instead_of_continuing() -> None:
    """Half a validated plan is not a validated plan.

    Once the sequence diverges from what the twin simulated, the remaining commands
    are being sent into a state nobody checked, so ARES stops.
    """
    option = _option("OPT-MULTI", commands=("HEATER_OFF", "PAYLOAD_DUTY_REDUCE"))
    transport = uplink.SimulatedUplink(
        state=_hot_state(), reject=frozenset({"HEATER_OFF"})
    )
    report = agent.execute(
        "OPT-MULTI", _approval("OPT-MULTI"), [_validated(option)], transport
    )

    assert not report.succeeded
    assert report.aborted_at == "S1"
    assert transport.sent == ["HEATER_OFF"]
    assert "PAYLOAD_DUTY_REDUCE" not in transport.sent
    assert any(r.step == "CMD_ACK" and r.status == "FAILED" for r in report.records)
    assert not any(r.step == "INCIDENT_CLOSED" for r in report.records)


def test_no_uplink_at_all_is_reported_rather_than_retried_silently() -> None:
    option = _option("OPT-MIN")
    transport = uplink.RefusingUplink(state=_hot_state())
    report = agent.execute(
        "OPT-MIN", _approval("OPT-MIN"), [_validated(option)], transport
    )
    assert not report.succeeded
    assert "ground station handover" in report.summary


def test_an_acknowledged_command_with_no_effect_is_a_failure_not_a_success() -> None:
    """The stuck-relay case: accepted, honoured by nothing, spacecraft still hot.

    This is the single most important execution check. If an ack were treated as
    proof, this incident would close with the battery above its limit.
    """
    option = _option("OPT-MIN", commands=("HEATER_OFF",))
    transport = uplink.SimulatedUplink(
        state=_hot_state(battery_temp_c=44.0),
        accept_without_effect=frozenset({"HEATER_OFF"}),
    )
    report = agent.execute(
        "OPT-MIN", _approval("OPT-MIN"), [_validated(option)], transport
    )

    assert all(r.status != "FAILED" for r in report.records if r.step == "CMD_ACK")
    assert not report.succeeded
    assert report.status != "CLOSED"
    assert not report.limit_checks["battery_temp_c"]["within"]
    assert any(r.step == "PARAM_NOMINAL" and r.status == "FAILED" for r in report.records)
    assert "not a recovery" in report.summary


def test_the_limits_ares_checks_are_the_limits_the_twin_enforces() -> None:
    """ARES must not be able to declare nominal against its own softer standard."""
    checks = agent.check_limits(
        uplink.SimulatedUplink(state=_hot_state()).telemetry()
    )
    assert checks["battery_voltage_v"]["limit"] == config.BATTERY_VOLTAGE_MIN_V
    assert checks["battery_temp_c"]["limit"] == config.BATTERY_TEMP_MAX_C
    assert checks["attitude_error_deg"]["limit"] == config.ATTITUDE_ERROR_MAX_DEG


def test_execution_is_deterministic() -> None:
    option = _option("OPT-MIN")

    def run() -> list[tuple[str, str]]:
        report = agent.execute(
            "OPT-MIN",
            _approval("OPT-MIN"),
            [_validated(option)],
            uplink.SimulatedUplink(state=_hot_state()),
            clock=lambda: "2026-03-01T00:00:00Z",
        )
        return [(r.step, r.status) for r in report.records]

    assert run() == run()


def test_the_simulated_uplink_moves_the_same_physics_prometheus_validated() -> None:
    """The transport is the twin, not a mock that returns success.

    Without this the whole post-execution check would be theatre: ARES would be
    verifying a number some test helper chose.
    """
    state = _hot_state()
    option = _option("OPT-MIN", commands=("HEATER_OFF",))
    validation = prometheus_agent.validate_option(option, state)
    assert validation.verdict == "TWIN_OK"

    report = agent.execute(
        "OPT-MIN", _approval("OPT-MIN"), [_validated(option)], uplink.SimulatedUplink(state=state)
    )

    # Same models over the same horizon, so the temperature ARES observes has to
    # sit at or below the peak the twin predicted. A transport that faked success
    # would not track this.
    predicted_peak = validation.margins["max_battery_temp_c"]
    assert report.telemetry_after["battery_temp"] <= predicted_peak + 0.5
    assert report.telemetry_after["battery_voltage"] >= (
        validation.margins["min_battery_voltage_v"] - 0.5
    )
