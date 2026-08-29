"""Gate tests for HERMES.

The claims being pinned, in the order they matter:

    a plan can only ever name commands PROMETHEUS is able to simulate
    an undiagnosed anomaly, or a root cause with no tactics, produces no plan
    a step that cannot change anything in the current state is refused
    options are materially different from each other, not one plan relabelled
    the plan follows the diagnosis, including across a subsystem boundary
    the static checks do not pretend to be the twin - the twin still rejects
    the same inputs always produce the same plan

Most of these need no database: the planner takes a diagnosis object, so a
diagnosis can be constructed directly. Only the tests that check HERMES against
CASSANDRA's real output need Neo4j, and they are marked accordingly.
"""

from __future__ import annotations

import pytest

import schemas
from cassandra import agent as cassandra_agent
from cassandra.graph import CausalGraph, GraphError
from hermes import agent, constraints, playbook, scenarios
from prometheus import actions
from prometheus import agent as prometheus_agent


@pytest.fixture(scope="module")
def graph() -> CausalGraph:
    try:
        connection = CausalGraph.from_env()
    except GraphError as exc:
        pytest.skip(f"Neo4j unavailable: {exc}")
    connection.seed()
    yield connection
    connection.close()


def _diagnosis(
    root_cause: str,
    anomaly_type: str = "BATT_THERMAL",
    diagnosed: bool = True,
) -> schemas.CassandraDiagnosis:
    """A minimal diagnosis carrying just what HERMES reads from one.

    Built directly rather than through the graph so that planning can be tested
    for a chosen root cause without a database, and so a test can construct the
    undiagnosed case that the schema's closed anomaly-type Literal otherwise
    makes hard to reach.
    """
    chain = [
        schemas.CausalLink(
            source=root_cause, relation="CAUSES", target="S_TEST", subsystem="EPS"
        )
    ]
    candidate = schemas.RootCauseCandidate(
        root_cause=root_cause,
        description="constructed for test",
        subsystem="EPS",
        component="battery",
        confidence=0.8,
        score=0.5,
        causal_chain=chain,
        symptom="S_TEST",
        channel="battery_temp",
        hops=1,
        recovery_hint="test hint",
    )
    return schemas.CassandraDiagnosis(
        satellite_id="VYOMA-1",
        anomaly_type=anomaly_type,  # type: ignore[arg-type]
        timestamp="2026-03-01T00:00:00Z",
        candidates=[candidate] if diagnosed else [],
        causal_chain=chain if diagnosed else [],
        event_log_evidence=[],
        similar_incidents=[],
        root_cause_summary="constructed",
        diagnosed=diagnosed,
        graph_paths_considered=1 if diagnosed else 0,
    )


# --------------------------------------------------------------------------
# The playbook cannot drift from the command registry
# --------------------------------------------------------------------------
def test_playbook_is_consistent_with_the_command_registry() -> None:
    assert playbook.validate() == []


@pytest.mark.gate
def test_every_tactic_is_a_simulatable_command() -> None:
    """The central safety property: HERMES cannot invent a command.

    If this fails, a plan could reach an operator naming something no twin can
    evaluate, and the approval gate would be asking for consent to an unknown.
    """
    for name, book in playbook.PLAYBOOKS.items():
        for tactic in book.tactics:
            assert actions.is_registered(tactic.action), f"{name}: {tactic.action}"


@pytest.mark.gate
def test_every_registered_command_has_an_operational_cost() -> None:
    """A command added to the registry cannot be planned with as if it were free."""
    assert set(playbook.PROFILES) == set(actions.ACTION_REGISTRY)


@pytest.mark.gate
def test_all_thirteen_root_causes_are_plannable() -> None:
    """Every root cause CASSANDRA can name must have tactics.

    Otherwise diagnosis succeeds and planning dead-ends, which is a worse
    failure than either component failing on its own.
    """
    from cassandra import ontology

    modelled = {cause.name for cause in ontology.ROOT_CAUSES}
    assert modelled <= set(playbook.PLAYBOOKS), (
        f"root causes with no tactics: {sorted(modelled - set(playbook.PLAYBOOKS))}"
    )


# --------------------------------------------------------------------------
# Failing closed
# --------------------------------------------------------------------------
@pytest.mark.gate
def test_undiagnosed_anomaly_produces_no_plan() -> None:
    state = scenarios.HOT_BATTERY_HEATERS_ON.state
    result = agent.plan(_diagnosis("RC_ANYTHING", diagnosed=False), state)
    assert result.planned is False
    assert result.options == []
    assert "undiagnosed" in result.reason.lower()


@pytest.mark.gate
def test_root_cause_without_tactics_produces_no_plan() -> None:
    """An unknown root cause must not be improvised around."""
    state = scenarios.HOT_BATTERY_HEATERS_ON.state
    result = agent.plan(_diagnosis("RC_NOT_IN_THE_PLAYBOOK"), state)
    assert result.planned is False
    assert result.options == []
    assert "hermes/playbook.py" in result.reason


# --------------------------------------------------------------------------
# The current state has to matter
# --------------------------------------------------------------------------
@pytest.mark.gate
def test_a_step_that_cannot_change_anything_is_refused() -> None:
    """Commanding heaters off when they are already off is not a recovery.

    It is worse than useless: it would pass every twin check precisely because it
    does nothing, and so arrive at the approval gate looking like a validated
    fix.
    """
    scenario = scenarios.HOT_BATTERY_HEATERS_ALREADY_OFF
    result = agent.plan(_diagnosis("RC_HEATER_RELAY_STUCK_CLOSED"), scenario.state)

    for plan in result.plans:
        assert "HEATER_OFF" not in plan.step_actions
        assert "HEATER_DUTY_REDUCE" not in plan.step_actions

    dropped = {action for plan in result.plans for action, _ in plan.dropped}
    assert "HEATER_OFF" in dropped, "the tactic must be considered and recorded, not hidden"


@pytest.mark.gate
def test_the_same_diagnosis_plans_differently_in_a_different_state() -> None:
    """State, not just diagnosis, decides the plan."""
    diagnosis = _diagnosis("RC_HEATER_RELAY_STUCK_CLOSED")
    heaters_on = agent.plan(diagnosis, scenarios.HOT_BATTERY_HEATERS_ON.state)
    heaters_off = agent.plan(diagnosis, scenarios.HOT_BATTERY_HEATERS_ALREADY_OFF.state)

    assert heaters_on.plans[0].step_actions != heaters_off.plans[0].step_actions


@pytest.mark.gate
def test_a_plan_that_falls_short_says_so() -> None:
    """A containment-only plan must be labelled, in its name and its rationale.

    Offering partial mitigation is right - a pack climbing through 33 C is not
    helped by silence - but presenting it as a fix would be a lie the operator
    acts on.
    """
    scenario = scenarios.HOT_BATTERY_HEATERS_ALREADY_OFF
    result = agent.plan(_diagnosis("RC_HEATER_RELAY_STUCK_CLOSED"), scenario.state)

    assert result.shortfall is True
    plan = result.plans[0]
    assert plan.objective_met is False
    assert plan.objective_achieved < plan.objective_target
    assert "containment only" in plan.option.name.lower()
    assert "CONTAINMENT ONLY" in plan.option.rationale
    assert "shortfall" in plan.option.rationale.lower()


@pytest.mark.gate
def test_cold_battery_is_not_stripped_of_heater_power() -> None:
    """The planner's cheapest lever must not be pulled on a freezing pack.

    Heater power is the least disruptive load on the spacecraft, so a search
    ranking tactics by cost-effectiveness reaches for it first every time. The
    twin will not stop it - the mission limits set a maximum battery temperature
    and no minimum - so this check is the only thing that does.
    """
    cold = prometheus_agent.SpacecraftState(
        battery_soc=0.5,
        battery_temp_c=1.0,
        attitude_error_deg=0.05,
        body_rate_deg_s=0.0,
        wheel_rpm=1000.0,
        total_load_w=140.0,
        heater_w=45.0,
        solar_current_a=0.0,
        eclipse=True,
    )
    result = agent.plan(_diagnosis("RC_ECLIPSE_POWER_DEFICIT"), cold)
    for plan in result.plans:
        assert "HEATER_OFF" not in plan.step_actions
        assert "HEATER_DUTY_REDUCE" not in plan.step_actions


# --------------------------------------------------------------------------
# Options must be a real choice
# --------------------------------------------------------------------------
@pytest.mark.gate
def test_options_are_distinct_and_ordered_by_disruption() -> None:
    """No duplicate step lists, and more protective postures cost more.

    Padding the option count with the same plan under three names would fake a
    choice the operator does not have.
    """
    offered_multiple = 0
    for scenario in scenarios.ALL_SCENARIOS:
        result = agent.plan(_leading_diagnosis_for(scenario), scenario.state)
        if not result.planned:
            continue
        signatures = [tuple(plan.step_actions) for plan in result.plans]
        assert len(signatures) == len(set(signatures)), scenario.key
        if len(signatures) > 1:
            offered_multiple += 1
            # Postures are generated in increasing order of what they are willing
            # to give up, so a later option must not be cheaper than an earlier.
            impacts = [
                max(playbook.profile(action).mission_impact for action in plan.step_actions)
                for plan in result.plans
            ]
            assert impacts == sorted(impacts), f"{scenario.key}: {impacts}"
    assert offered_multiple >= 3, "the planner should offer a genuine choice somewhere"


@pytest.mark.gate
def test_irreversible_reconfiguration_is_confined_to_the_highest_posture() -> None:
    """Retiring a wheel cannot be undone by another command, so it is not a
    minimal intervention regardless of how well it scores."""
    for scenario in scenarios.ALL_SCENARIOS:
        result = agent.plan(_leading_diagnosis_for(scenario), scenario.state)
        for plan in result.plans:
            irreversible = [
                action
                for action in plan.step_actions
                if not playbook.profile(action).reversible
            ]
            if irreversible:
                assert plan.posture.allow_irreversible, (
                    f"{scenario.key}: {plan.posture.key} offered {irreversible}"
                )
                assert plan.option.risk_level == "HIGH"


@pytest.mark.gate
def test_risk_level_reflects_mission_cost_not_spacecraft_safety() -> None:
    """The risk field means operational cost to the mission, and follows the steps.

    Safe mode is the safest thing this system can command for the spacecraft and
    must still score HIGH, because it stops the mission for its duration.
    Conflating the two meanings would let a planner advertise a plan as low risk
    on the grounds that it protects the vehicle.
    """
    seen = set()
    for scenario in scenarios.ALL_SCENARIOS:
        result = agent.plan(_leading_diagnosis_for(scenario), scenario.state)
        for plan in result.plans:
            profiles = [playbook.profile(action) for action in plan.step_actions]
            impact = max(profile.mission_impact for profile in profiles)
            irreversible = any(not profile.reversible for profile in profiles)
            level = plan.option.risk_level
            seen.add(level)

            if irreversible or impact >= 0.7:
                assert level == "HIGH", f"{scenario.key}: {plan.step_actions}"
            elif impact >= 0.3:
                assert level == "MEDIUM", f"{scenario.key}: {plan.step_actions}"
            else:
                assert level == "LOW", f"{scenario.key}: {plan.step_actions}"

            if "ENTER_SAFE_MODE" in plan.step_actions:
                assert level == "HIGH"
    # A ladder that only ever emits one level is not a ladder.
    assert len(seen) >= 3, f"only {sorted(seen)} produced across every scenario"


# --------------------------------------------------------------------------
# Auditability
# --------------------------------------------------------------------------
@pytest.mark.gate
def test_every_plan_carries_a_trace_that_explains_its_steps() -> None:
    """Each accepted step must appear in the trace, with what it was worth."""
    for scenario in scenarios.ALL_SCENARIOS:
        result = agent.plan(_leading_diagnosis_for(scenario), scenario.state)
        for plan in result.plans:
            accepted = [entry.tried for entry in plan.trace if entry.accepted]
            assert accepted == plan.step_actions, scenario.key
            for entry in plan.trace:
                assert entry.thought and entry.observation


@pytest.mark.gate
def test_steps_declare_a_response_drawn_from_the_registry() -> None:
    """A step cannot advertise an effect the twin will not reproduce."""
    for scenario in scenarios.ALL_SCENARIOS:
        result = agent.plan(_leading_diagnosis_for(scenario), scenario.state)
        for plan in result.plans:
            for step in plan.option.steps:
                effect = actions.resolve(step.action)
                assert step.target_subsystem == effect.subsystem
                assert step.expected_response
                if effect.load_delta_w:
                    assert f"{abs(effect.load_delta_w):.0f} W" in step.expected_response


@pytest.mark.gate
def test_planning_is_deterministic() -> None:
    scenario = scenarios.ECLIPSE_POWER_DEFICIT
    diagnosis = _leading_diagnosis_for(scenario)
    first = agent.plan(diagnosis, scenario.state)
    second = agent.plan(diagnosis, scenario.state)
    assert [plan.option.model_dump() for plan in first.plans] == [
        plan.option.model_dump() for plan in second.plans
    ]
    assert [entry.tried for plan in first.plans for entry in plan.trace] == [
        entry.tried for plan in second.plans for entry in plan.trace
    ]


# --------------------------------------------------------------------------
# HERMES is not the twin
# --------------------------------------------------------------------------
@pytest.mark.gate
def test_the_twin_still_rejects_a_plan_hermes_cannot_fault() -> None:
    """The two layers are not redundant, and this is the proof.

    At 10% state of charge in eclipse the bus holds above its floor at the moment
    the plan is applied, so every static check passes. The pack keeps draining,
    and the twin finds the breach part-way through the horizon - a failure mode
    that no check without time can see.
    """
    scenario = scenarios.DEEP_ECLIPSE_LOW_CHARGE
    result = agent.plan(_leading_diagnosis_for(scenario), scenario.state)
    assert result.planned and result.plans

    for plan in result.plans:
        findings = constraints.check_all(
            plan.step_actions,
            scenario.state,
            constraints.cooling_required(scenario.state),
        )
        assert not constraints.blocking(findings), "HERMES should not fault its own plan"

    results = prometheus_agent.validate_options(result.options, scenario.state)
    assert any(not outcome.is_safe for outcome in results), (
        "the twin found nothing wrong, so this scenario no longer demonstrates "
        "that the twin sees what the static checks cannot"
    )

    rejected = next(outcome for outcome in results if not outcome.is_safe)
    breach = rejected.violations[0]
    assert breach.constraint == "battery_voltage_min_v"
    # The whole point: the breach is not at t=0, or a static check would have it.
    assert breach.step_index > 0
    assert prometheus_agent.safe_options(results) == []


@pytest.mark.gate
def test_options_that_pass_hermes_are_still_sent_to_the_twin_individually() -> None:
    """Every option is validated; none is waved through on a sibling's verdict."""
    scenario = scenarios.ECLIPSE_POWER_DEFICIT
    result = agent.plan(_leading_diagnosis_for(scenario), scenario.state)
    outcomes = prometheus_agent.validate_options(result.options, scenario.state)
    assert len(outcomes) == len(result.options)
    for outcome, option in zip(outcomes, result.options):
        assert outcome.option.option_id == option.option_id
        assert outcome.twin_summary


# --------------------------------------------------------------------------
# Against CASSANDRA's real output
# --------------------------------------------------------------------------
def _leading_diagnosis_for(
    scenario: scenarios.PlanningScenario,
) -> schemas.CassandraDiagnosis:
    """The diagnosis a scenario expects, without needing the database.

    The graph-backed equivalence is checked by
    ``test_plans_match_the_live_diagnosis``; using a constructed diagnosis here
    keeps most of the suite runnable offline.
    """
    return _diagnosis(
        EXPECTED_ROOT_CAUSE[scenario.key], anomaly_type=scenario.diagnosis.detection.anomaly_type
    )


EXPECTED_ROOT_CAUSE = {
    "hot_battery_heaters_on": "RC_HEATER_RELAY_STUCK_CLOSED",
    "hot_battery_heaters_already_off": "RC_HEATER_RELAY_STUCK_CLOSED",
    "eclipse_power_deficit": "RC_ECLIPSE_POWER_DEFICIT",
    "deep_eclipse_low_charge": "RC_ECLIPSE_POWER_DEFICIT",
    "wheel_near_saturation": "RC_WHEEL_BEARING_DEGRADATION",
    "comms_from_adcs": "RC_STAR_TRACKER_BLINDING",
    "comms_pointing": "RC_ANTENNA_POINTING_ERROR",
}


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_plans_match_the_live_diagnosis(graph: CausalGraph) -> None:
    """The root cause these tests plan against is the one CASSANDRA actually names.

    Without this, the offline tests above could be planning for a fault the
    diagnosis stage never reports.
    """
    for scenario in scenarios.ALL_SCENARIOS:
        diagnosis = graph_diagnosis(scenario, graph)
        assert diagnosis.candidates[0].root_cause == EXPECTED_ROOT_CAUSE[scenario.key], (
            scenario.key
        )


def graph_diagnosis(
    scenario: scenarios.PlanningScenario, graph: CausalGraph
) -> schemas.CassandraDiagnosis:
    return cassandra_agent.diagnose(
        scenario.diagnosis.detection, list(scenario.diagnosis.event_log), graph
    )


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_plan_follows_the_diagnosis_across_a_subsystem_boundary(
    graph: CausalGraph,
) -> None:
    """A COMM anomaly diagnosed as an ADCS fault must get an ADCS plan.

    Two scenarios with the same telemetry and different event logs get different
    diagnoses; the plans must differ accordingly. Planning the symptom rather
    than the cause would waste everything CASSANDRA did.
    """
    from_adcs = scenarios.COMMS_FROM_ADCS
    from_comm = scenarios.COMMS_POINTING
    assert (
        from_adcs.diagnosis.detection.channel_errors
        == from_comm.diagnosis.detection.channel_errors
    )

    adcs_plan = agent.plan(graph_diagnosis(from_adcs, graph), from_adcs.state)
    comm_plan = agent.plan(graph_diagnosis(from_comm, graph), from_comm.state)

    assert adcs_plan.root_cause == "RC_STAR_TRACKER_BLINDING"
    assert comm_plan.root_cause == "RC_ANTENNA_POINTING_ERROR"

    assert adcs_plan.plans[0].option.subsystems_affected == ["ADCS"]
    assert "COMM" in comm_plan.plans[0].option.subsystems_affected
    assert adcs_plan.plans[0].step_actions != comm_plan.plans[0].step_actions


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_end_to_end_chain_produces_approvable_options(graph: CausalGraph) -> None:
    """Detection through diagnosis, planning and validation, on the live graph.

    At least one scenario must reach the approval gate with something on it, or
    the pipeline is a sequence of components that never actually connects.
    """
    approvable = 0
    for scenario in scenarios.ALL_SCENARIOS:
        diagnosis = graph_diagnosis(scenario, graph)
        result = agent.plan(diagnosis, scenario.state)
        if not result.planned:
            continue
        outcomes = prometheus_agent.validate_options(result.options, scenario.state)
        approvable += len(prometheus_agent.safe_options(outcomes))
    assert approvable > 0
