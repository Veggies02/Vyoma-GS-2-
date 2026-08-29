"""Gate tests for the pipeline and the human approval gate.

This is the file that pins the central safety claim of the whole system: no path
through the graph reaches the uplink without an operator having approved a specific
option in a separate call.

    starting a run stops at the gate with nothing commanded
    the gate is structural - the execute node is behind interrupt_before
    approving resumes and executes exactly the approved option
    rejecting closes the incident out without commanding anything
    approving an option the twin rejected is refused at execution
    when nothing survives the twin, the run finishes instead of waiting for
        consent that could not be given
    a runbook is written on every path, including the ones that failed
    the whole chain fits inside the mission time budget

The tests use the real agents and the real twins. Only Neo4j is external, so the
tests that need a diagnosis are marked and skip cleanly when it is not up.
"""

from __future__ import annotations

import time
from dataclasses import replace

import pytest

import config
import schemas
from ares import uplink as ares_uplink
from cassandra.graph import CausalGraph, GraphError
from chronicle import store as chronicle_store
from hermes import scenarios as hermes_scenarios
from orchestration import pipeline
from orchestration.graph import PipelineRunner
from orchestration.pipeline import Dependencies, Incident

OPERATOR = "fc.patil"


@pytest.fixture(scope="module")
def graph() -> CausalGraph:
    try:
        connection = CausalGraph.from_env()
    except GraphError as exc:
        pytest.skip(f"Neo4j unavailable: {exc}")
    connection.seed()
    yield connection
    connection.close()


@pytest.fixture
def runner(graph: CausalGraph, tmp_path) -> PipelineRunner:
    """A runner whose runbooks land in a temporary database.

    Isolated per test so the persistence assertions cannot pass because of a row
    some earlier test left behind.
    """
    return PipelineRunner(
        deps=Dependencies(graph=graph, runbook_db=tmp_path / "runbooks.sqlite3")
    )


def _incident(scenario) -> Incident:
    return Incident(
        detection=scenario.diagnosis.detection,
        state=scenario.state,
        event_log=list(scenario.diagnosis.event_log),
    )


def _thermal() -> Incident:
    return _incident(hermes_scenarios.HOT_BATTERY_HEATERS_ON)


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------
def test_a_run_stops_at_the_gate_with_nothing_commanded(runner: PipelineRunner) -> None:
    result = runner.start(_thermal(), thread_id="t-gate")

    assert result.awaiting_approval
    assert result.safe_options, "expected at least one option to reach the operator"
    assert not result.state.get("commands_sent")
    assert not result.state.get("execution_log")
    assert result.state.get("approval") is None


def test_the_gate_is_structural_not_a_check_inside_a_function(
    runner: PipelineRunner,
) -> None:
    """Execution is a separate node behind an interrupt, so the run *ends* at the gate.

    Pinned at the graph level because a check inside the execute function could be
    bypassed by a caller with the wrong arguments, whereas an uncompiled edge
    cannot be traversed at all.
    """
    from orchestration import graph as graph_mod

    built = graph_mod.build_graph(_thermal(), runner.deps)
    config_arg = {"configurable": {"thread_id": "t-structural"}}
    built.invoke({"satellite_id": config.DEFAULT_SATELLITE_ID}, config_arg)
    snapshot = built.get_state(config_arg)
    # The run has paused with execution as the next step, rather than having run it.
    assert pipeline.EXECUTE_NODE in snapshot.next
    assert not snapshot.values.get("commands_sent")


def test_approving_resumes_the_run_and_executes_the_approved_option(
    runner: PipelineRunner,
) -> None:
    result = runner.start(_thermal(), thread_id="t-approve")
    chosen = result.safe_options[0]["option"]["option_id"]
    expected = [
        step["action"] for step in result.safe_options[0]["option"]["steps"]
    ]

    result = runner.approve("t-approve", operator=OPERATOR, option_id=chosen)

    assert result.state["approved_option_id"] == chosen
    assert result.state["commands_sent"] == expected
    assert result.state["approval"]["operator"] == OPERATOR
    assert result.status == "CLOSED"
    assert all(check["within"] for check in result.state["limit_checks"].values())


def test_approving_does_not_rerun_the_earlier_stages(runner: PipelineRunner) -> None:
    """Resuming continues from the checkpoint, so consent applies to what was shown.

    If approval restarted the graph, the options could be regenerated between being
    displayed and being executed, and the operator would have approved a list that
    no longer exists.
    """
    result = runner.start(_thermal(), thread_id="t-resume")
    shown = [item["option"]["option_id"] for item in result.safe_options]
    detections_before = result.stage_log.count("ARGUS: BATT_THERMAL at 0.90")

    result = runner.approve("t-resume", operator=OPERATOR, option_id=shown[0])

    assert result.stage_log.count("ARGUS: BATT_THERMAL at 0.90") == detections_before
    assert [item["option"]["option_id"] for item in result.safe_options] == shown


def test_rejecting_closes_the_incident_out_without_commanding_anything(
    runner: PipelineRunner,
) -> None:
    runner.start(_thermal(), thread_id="t-reject")
    result = runner.reject("t-reject", operator=OPERATOR, reason="holding for next pass")

    assert not result.state.get("commands_sent")
    assert not result.state.get("execution_log")
    assert result.runbook_id, "a declined incident is still worth a record"
    residual = " ".join(result.state["runbook"]["residual_actions"])
    assert "declined" in residual
    assert "holding for next pass" in residual


def test_a_rejection_is_recorded_as_a_decision_not_as_a_malfunction(
    runner: PipelineRunner,
) -> None:
    runner.start(_thermal(), thread_id="t-reject-log")
    result = runner.reject("t-reject-log", operator=OPERATOR, reason="no")

    ares_lines = [line for line in result.stage_log if line.startswith("ARES:")]
    assert ares_lines == ["ARES: not invoked, operator declined all options"]
    assert not any("refused" in line for line in ares_lines)


def test_approving_an_option_the_twin_rejected_is_refused_at_execution(
    graph: CausalGraph,
) -> None:
    """The last line of defence, if approval ever names an option the twin failed.

    Driven against the execute stage directly with a hand-built state rather than
    through a scenario, because whether a given scenario happens to produce a
    twin-rejected option is incidental - and a test that skips when it does not is
    a test that stops guarding the thing it was written for.
    """
    unsafe = {
        "option": {
            "option_id": "OPT-UNSAFE",
            "name": "rejected by the twin",
            "steps": [
                {
                    "step_id": "S1",
                    "action": "HEATER_OFF",
                    "target_subsystem": "TCS",
                    "expected_response": "heater load drops",
                }
            ],
            "estimated_time": 30.0,
            "risk_level": "LOW",
            "subsystems_affected": ["TCS"],
            "rationale": "test",
        },
        "verdict": "UNSAFE",
        "violations": [
            {
                "constraint": "battery_voltage",
                "limit": config.BATTERY_VOLTAGE_MIN_V,
                "observed": 21.4,
                "step_index": 0,
            }
        ],
        "margins": {},
        "twin_summary": "Bus voltage falls below the floor.",
    }
    state: schemas.VyomaState = {
        "validated_options": [unsafe],
        "approved_option_id": "OPT-UNSAFE",
        "approval": {
            "operator": OPERATOR,
            "option_id": "OPT-UNSAFE",
            "timestamp": "2026-03-01T00:00:00Z",
        },
    }
    incident = _thermal()
    result = pipeline.stage_execute(state, incident, Dependencies(graph=graph))

    assert result["execution_log"] == []
    assert "rejected by the twin" in result["execution_summary"]
    assert result["incident_status"] == "AWAITING_APPROVAL"


def test_approving_an_option_that_was_never_offered_is_refused(
    runner: PipelineRunner,
) -> None:
    runner.start(_thermal(), thread_id="t-ghost")
    result = runner.approve("t-ghost", operator=OPERATOR, option_id="OPT-DOES-NOT-EXIST")
    assert not result.state.get("commands_sent")
    assert "refused" in result.state["execution_summary"].lower()


def test_when_nothing_survives_the_twin_the_run_finishes_instead_of_waiting(
    runner: PipelineRunner,
) -> None:
    """Waiting for consent that cannot be given would strand the incident.

    The deep eclipse case is planned but every option breaches the voltage floor in
    simulation, so there is nothing to approve and the run should route straight to
    the record.
    """
    result = runner.start(
        _incident(hermes_scenarios.DEEP_ECLIPSE_LOW_CHARGE), thread_id="t-nosafe"
    )

    assert result.safe_options == []
    assert not result.awaiting_approval
    assert not result.state.get("commands_sent")
    assert result.runbook_id
    residual = " ".join(result.state["runbook"]["residual_actions"])
    assert "rejected by the digital twin" in residual


# --------------------------------------------------------------------------
# Stage honesty
# --------------------------------------------------------------------------
def test_every_stage_that_ran_appears_in_the_log(runner: PipelineRunner) -> None:
    result = runner.start(_thermal(), thread_id="t-log")
    result = runner.approve(
        "t-log", operator=OPERATOR, option_id=result.safe_options[0]["option"]["option_id"]
    )
    prefixes = [line.split(":")[0] for line in result.stage_log]
    assert prefixes == [
        "ARGUS",
        "CASSANDRA",
        "HERMES",
        "PROMETHEUS",
        "APPROVAL",
        "ARES",
        "CHRONICLE",
    ]


def test_the_twin_verdict_for_every_option_is_carried_not_just_the_safe_ones(
    runner: PipelineRunner,
) -> None:
    """The rejected options are the evidence the gate discriminates."""
    result = runner.start(_thermal(), thread_id="t-verdicts")
    validated = result.state["validated_options"]
    assert validated
    assert all(item["verdict"] in {"TWIN_OK", "UNSAFE"} for item in validated)
    assert len(validated) >= len(result.safe_options)


def test_a_runbook_is_written_on_every_path(runner: PipelineRunner, tmp_path) -> None:
    db = tmp_path / "runbooks.sqlite3"
    runner.deps.runbook_db = db

    result = runner.start(_thermal(), thread_id="t-book-a")
    runner.approve(
        "t-book-a",
        operator=OPERATOR,
        option_id=result.safe_options[0]["option"]["option_id"],
    )
    runner.start(_incident(hermes_scenarios.DEEP_ECLIPSE_LOW_CHARGE), thread_id="t-book-b")

    rows = chronicle_store.recent(path=db)
    assert len(rows) >= 2
    assert {row["closed"] for row in rows} == {0, 1}


def test_an_execution_that_acked_but_did_not_work_leaves_the_incident_open(
    graph: CausalGraph, tmp_path
) -> None:
    """The stuck-relay case, all the way through the pipeline to the runbook."""
    deps = Dependencies(
        graph=graph,
        runbook_db=tmp_path / "runbooks.sqlite3",
        uplink_factory=lambda state: ares_uplink.SimulatedUplink(
            state=state, accept_without_effect=frozenset({"HEATER_OFF"})
        ),
    )
    runner = PipelineRunner(deps=deps)

    # 34 C is the window where a stuck relay is genuinely dangerous: switching the
    # heaters off keeps the battery inside its 35 C limit, so the twin accepts the
    # plan, while leaving them energised carries it past. The plan is sound and the
    # execution is not, which is precisely the case an ack cannot detect.
    scenario = hermes_scenarios.HOT_BATTERY_HEATERS_ON
    hot = Incident(
        detection=scenario.diagnosis.detection,
        state=replace(scenario.state, battery_temp_c=34.0),
        event_log=list(scenario.diagnosis.event_log),
    )

    result = runner.start(hot, thread_id="t-stuck")
    assert result.safe_options, "expected switching the heaters off to pass the twin"

    result = runner.approve(
        "t-stuck", operator=OPERATOR, option_id=result.safe_options[0]["option"]["option_id"]
    )

    assert result.status != "CLOSED"
    assert result.state["commands_sent"], "the command was sent and acknowledged"
    assert not result.state["runbook"]["verification"]["closed"]
    assert any(
        "remains outside limits" in item
        for item in result.state["runbook"]["residual_actions"]
    )


def test_the_pipeline_is_deterministic(runner: PipelineRunner) -> None:
    def run(thread: str) -> tuple:
        result = runner.start(_thermal(), thread_id=thread)
        chosen = result.safe_options[0]["option"]["option_id"]
        result = runner.approve(thread, operator=OPERATOR, option_id=chosen)
        return (
            tuple(result.state["commands_sent"]),
            result.status,
            result.runbook_id,
            tuple(result.stage_log),
        )

    assert run("t-det-1") == run("t-det-2")


def test_approving_an_unknown_thread_is_an_error_not_a_silent_no_op(
    runner: PipelineRunner,
) -> None:
    with pytest.raises(KeyError, match="no run in progress"):
        runner.approve("never-started", operator=OPERATOR, option_id="OPT-MINIMAL")


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------
def test_detection_to_runbook_fits_the_mission_time_budget(
    runner: PipelineRunner,
) -> None:
    """The requirement is a runbook within the budget, excluding human thinking time.

    Measured as the two machine halves - detection through validation, then
    execution through the runbook - because the wait at the gate is the operator's
    and is not the pipeline's to spend.
    """
    started = time.perf_counter()
    result = runner.start(_thermal(), thread_id="t-budget")
    to_gate = time.perf_counter() - started

    resumed = time.perf_counter()
    result = runner.approve(
        "t-budget",
        operator=OPERATOR,
        option_id=result.safe_options[0]["option"]["option_id"],
    )
    after_gate = time.perf_counter() - resumed

    assert result.runbook_id
    assert to_gate + after_gate < config.PIPELINE_BUDGET_S, (
        f"machine time {to_gate + after_gate:.2f}s exceeded the "
        f"{config.PIPELINE_BUDGET_S:.0f}s budget"
    )
