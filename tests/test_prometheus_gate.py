"""PROMETHEUS gate test - the most important test in the project.

The requirement is not that a twin exists, but that it can actually reject a
plan. These tests assert both directions:

  * a physically unsafe option is rejected, and never reaches the operator
  * a comparable safe option still passes, so the gate is not simply refusing
    everything

They also assert the properties that make the rejection trustworthy: limits are
evaluated at every step rather than only at the end, unmodellable commands fail
closed, and the ODE integration completes without numerical warnings.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from prometheus import actions, agent, scenarios  # noqa: E402
from schemas import RecoveryOption, RecoveryStep  # noqa: E402

pytestmark = pytest.mark.gate

ALL_SCENARIOS = scenarios.all_scenarios()
SCENARIO_IDS = [s.scenario_id for s in ALL_SCENARIOS]


@pytest.fixture(scope="module")
def validated() -> dict[str, list[agent.ValidationResult]]:
    """Validate every scenario once; these are real ODE integrations."""
    return {s.scenario_id: agent.validate_options(s.options, s.state) for s in ALL_SCENARIOS}


def _result(validated, scenario_id: str, option_id: str) -> agent.ValidationResult:
    return next(r for r in validated[scenario_id] if r.option.option_id == option_id)


# ---------------------------------------------------------------------------
# The core requirement: unsafe options are rejected on the expected physics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scenario", ALL_SCENARIOS, ids=SCENARIO_IDS)
def test_unsafe_options_are_rejected_on_the_expected_constraint(scenario, validated):
    for option_id, expected_constraint in scenario.expected_unsafe.items():
        result = _result(validated, scenario.scenario_id, option_id)
        assert not result.is_safe, (
            f"{option_id} is physically unsafe but the twin passed it"
        )
        breached = {v.constraint for v in result.violations}
        assert expected_constraint in breached, (
            f"{option_id} was rejected on {sorted(breached)}, expected {expected_constraint}"
        )


@pytest.mark.parametrize("scenario", ALL_SCENARIOS, ids=SCENARIO_IDS)
def test_unsafe_options_never_reach_the_operator(scenario, validated):
    """UNSAFE options must be absent from the approval payload, not flagged in it."""
    offered = {o.option.option_id for o in agent.safe_options(validated[scenario.scenario_id])}
    for option_id in scenario.expected_unsafe:
        assert option_id not in offered, (
            f"{option_id} is UNSAFE yet was offered to the operator"
        )


@pytest.mark.parametrize("scenario", ALL_SCENARIOS, ids=SCENARIO_IDS)
def test_gate_still_passes_something(scenario, validated):
    """A twin that rejects everything is as useless as one that rejects nothing."""
    offered = agent.safe_options(validated[scenario.scenario_id])
    assert offered, f"{scenario.scenario_id}: no option survived validation"


@pytest.mark.parametrize("scenario", ALL_SCENARIOS, ids=SCENARIO_IDS)
def test_every_option_is_accounted_for(scenario, validated):
    results = validated[scenario.scenario_id]
    offered = agent.safe_options(results)
    rejected = agent.rejected_options(results)
    assert len(offered) + len(rejected) == len(scenario.options)
    # Rejected options survive for the audit trail even though they are withheld.
    assert {o.option.option_id for o in rejected} == {
        r.option.option_id for r in results if not r.is_safe
    }


# ---------------------------------------------------------------------------
# Why the rejection can be trusted
# ---------------------------------------------------------------------------
def test_limits_are_checked_at_every_step_not_just_the_end():
    """A transient excursion that recovers must still be caught.

    Heaters are commanded on while the pack is depleted, then off again. The bus
    sags below its floor during the first half and recovers by the end, so an
    end-state-only check would call this safe.
    """
    state = scenarios.depleted_bus_scenario().state
    transient = RecoveryOption(
        option_id="TR-A",
        name="Warm the pack briefly, then shed the heater",
        steps=[
            RecoveryStep(
                step_id="TC-STEP-001",
                action="HEATER_ON",
                target_subsystem="TCS",
                expected_response="Battery temperature rises",
            ),
            RecoveryStep(
                step_id="TC-STEP-002",
                action="HEATER_OFF",
                target_subsystem="TCS",
                expected_response="Heater current returns to zero",
            ),
        ],
        estimated_time=120.0,
        risk_level="MEDIUM",
        subsystems_affected=["TCS", "EPS"],
    )

    result = agent.validate_option(transient, state)

    final_voltage = result.trajectory.battery_voltage_v[-1]
    assert final_voltage >= config.BATTERY_VOLTAGE_MIN_V, (
        "test premise broken: the excursion should have recovered by the final step"
    )
    assert not result.is_safe, "a transient undervoltage excursion was missed"
    violation = next(
        v for v in result.violations if v.constraint == agent.CONSTRAINT_UNDERVOLTAGE
    )
    assert violation.step_index < len(result.trajectory) - 1


def test_unregistered_action_fails_closed():
    """An action with no physical model must be rejected, not treated as no-op."""
    state = scenarios.unregistered_action_scenario().state
    option = RecoveryOption(
        option_id="X-1",
        name="Perform an undefined corrective procedure",
        steps=[
            RecoveryStep(
                step_id="TC-STEP-001",
                action="TOTALLY_MADE_UP_COMMAND",
                target_subsystem="EPS",
                expected_response="Anomaly clears",
            )
        ],
        estimated_time=30.0,
        risk_level="LOW",
        subsystems_affected=["EPS"],
    )
    result = agent.validate_option(option, state)
    assert not result.is_safe
    assert result.violations[0].constraint == agent.CONSTRAINT_UNREGISTERED
    assert result.option.option_id not in {
        o.option.option_id for o in agent.safe_options([result])
    }


def test_action_registry_refuses_to_invent_effects():
    with pytest.raises(actions.UnknownActionError):
        actions.resolve("NOT_A_REAL_COMMAND")


def test_simulation_runs_without_numerical_warnings():
    """Regression guard: the wheel torque-speed taper replaced a hard cliff that
    made odeint report excess work, which made that trajectory untrustworthy."""
    scenario = scenarios.wheel_saturation_scenario()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        agent.validate_options(scenario.options, scenario.state)


def test_horizon_matches_the_specified_resolution():
    scenario = scenarios.battery_thermal_scenario()
    result = agent.validate_option(scenario.options[0], scenario.state)
    assert len(result.trajectory) == config.TWIN_SIM_STEPS == 300
    assert result.trajectory.time_s[-1] == pytest.approx(
        config.TWIN_SIM_STEPS * config.TWIN_SIM_DT_S
    )


def test_limits_are_the_mission_limits():
    limits = agent.TwinLimits()
    assert limits.battery_voltage_min_v == 23.5
    assert limits.battery_temp_max_c == 35.0
    assert limits.attitude_error_max_deg == 0.5
    assert limits.power_deficit_max_w == 0.0


def test_validation_is_deterministic():
    """The same option and state must always produce the same verdict."""
    scenario = scenarios.wheel_saturation_scenario()
    first = agent.validate_options(scenario.options, scenario.state)
    second = agent.validate_options(scenario.options, scenario.state)
    assert [r.verdict for r in first] == [r.verdict for r in second]
    assert [v.step_index for r in first for v in r.violations] == [
        v.step_index for r in second for v in r.violations
    ]


def test_prometheus_does_not_mutate_the_planners_options():
    """PROMETHEUS validates; it must never quietly edit a plan to make it pass."""
    scenario = scenarios.battery_thermal_scenario()
    before = [option.model_dump() for option in scenario.options]
    agent.validate_options(scenario.options, scenario.state)
    after = [option.model_dump() for option in scenario.options]
    assert before == after


# ---------------------------------------------------------------------------
# Twin-level physics sanity
# ---------------------------------------------------------------------------
def test_hot_battery_with_heaters_exceeds_limit_while_cold_one_does_not():
    """The same command is safe or unsafe depending only on physical state."""
    scenario = scenarios.battery_thermal_scenario()
    heaters_on = next(o for o in scenario.options if o.option_id == "BT-B")

    hot = agent.validate_option(heaters_on, scenario.state)
    from dataclasses import replace

    cold = agent.validate_option(heaters_on, replace(scenario.state, battery_temp_c=-5.0))

    assert not hot.is_safe, "heaters on an already-hot battery should breach the limit"
    assert cold.is_safe, "the identical command on a cold battery should be fine"
