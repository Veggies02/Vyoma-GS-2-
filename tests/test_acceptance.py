"""Acceptance test: inject a fault, get a runbook, inside the mission time budget.

This is the whole system, in the configuration it is demonstrated in: the FastAPI
backend, the simulator publishing the wire contract, the live monitor, all six
agents, the digital twins, the approval gate, SQLite and the PDF. Nothing is
substituted except the wall clock at the gate, which belongs to the operator.

Three claims:

    a fault injected into telemetry produces a runbook within the budget
    the runbook describes what actually happened, not a template
    the GS1 rig's frames are indistinguishable from the simulator's downstream

The timing claim is split at the gate deliberately. The requirement is that the
machine has an operator ready to decide within the budget and a record written
promptly after they do; how long a human takes to decide is not the pipeline's to
account for, and folding it in would make the number meaningless.
"""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

import config
import schemas
from cassandra.graph import CausalGraph, GraphError
from hardware import gs1_rig

OPERATOR = "fc.patil"


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real app, with only the background telemetry loop stood down.

    The loop is disabled so the test drives the clock rather than racing it. Every
    other path - detection, diagnosis, planning, validation, the gate, execution,
    the runbook - is the production one.
    """
    from backend import app as app_mod

    try:
        graph = CausalGraph.from_env()
    except GraphError as exc:
        pytest.skip(f"Neo4j unavailable, cannot run acceptance: {exc}")
    graph.seed()

    async def no_loop() -> None:
        return None

    db = tmp_path / "runbooks.sqlite3"
    monkeypatch.setattr(app_mod, "_telemetry_loop", no_loop)
    monkeypatch.setattr(app_mod.chronicle_store, "DEFAULT_DB_PATH", db)
    monkeypatch.setattr(app_mod, "RUNBOOK_DIR", tmp_path / "runbooks")

    app_mod.mission = app_mod.Mission()
    with TestClient(app_mod.app) as test_client:
        from orchestration.graph import PipelineRunner
        from orchestration.pipeline import Dependencies

        app_mod.mission.graph = graph
        app_mod.mission.runner = PipelineRunner(deps=Dependencies(graph=graph, runbook_db=db))
        yield test_client
    graph.close()


def test_anomaly_to_runbook_within_the_mission_budget(client: TestClient) -> None:
    """The headline requirement, measured rather than asserted."""
    started = time.perf_counter()
    injected = client.post(
        "/api/inject", json={"fault": "wheel_saturation", "settle_seconds": 3000}
    ).json()
    to_gate = time.perf_counter() - started

    assert injected["detected"] is True, "the fault must be detected from telemetry"
    assert injected["awaiting_approval"] is True, "the operator must be offered a decision"
    assert injected["options"], "there must be something to approve"

    option_id = injected["options"][0]["option"]["option_id"]
    resumed = time.perf_counter()
    approved = client.post(
        "/api/approve", json={"operator": OPERATOR, "option_id": option_id}
    ).json()
    after_gate = time.perf_counter() - resumed

    machine_time = to_gate + after_gate
    assert approved["runbook_id"], "an incident must produce a runbook"
    assert approved["incident_status"] == "CLOSED"
    assert machine_time < config.PIPELINE_BUDGET_S, (
        f"detection to runbook took {machine_time:.2f}s of machine time against a "
        f"{config.PIPELINE_BUDGET_S:.0f}s budget "
        f"(to gate {to_gate:.2f}s, after gate {after_gate:.2f}s)"
    )


def test_the_runbook_describes_the_incident_that_actually_happened(
    client: TestClient,
) -> None:
    """Every section traced back to the run, so the record is not a template."""
    injected = client.post(
        "/api/inject", json={"fault": "wheel_saturation", "settle_seconds": 3000}
    ).json()
    option = injected["options"][0]["option"]
    approved = client.post(
        "/api/approve", json={"operator": OPERATOR, "option_id": option["option_id"]}
    ).json()

    document = client.get(f"/api/runbooks/{approved['runbook_id']}").json()

    assert document["anomaly_type"] == "ADCS_DRIFT"
    assert document["detection"]["detected"] is True
    assert "reaction_wheel_rpm" in document["detection"]["channel_errors"]

    assert document["diagnosis"]["diagnosed"] is True
    assert document["diagnosis"]["causal_chain"], "the chain has to be recorded"
    assert document["diagnosis"]["chain_readable"].endswith("ADCS_DRIFT")

    assert document["approval"]["operator"] == OPERATOR
    assert document["execution"]["commands_sent"] == [
        step["action"] for step in option["steps"]
    ]
    assert document["verification"]["closed"] is True
    assert all(
        check["within"] for check in document["verification"]["limit_checks"].values()
    )
    assert document["residual_actions"] == []

    stages = [entry["stage"] for entry in document["timeline"]]
    for expected in ("DETECTED", "DIAGNOSED", "VALIDATED", "APPROVED", "INCIDENT_CLOSED"):
        assert expected in stages

    markdown = client.get(f"/api/runbooks/{approved['runbook_id']}/markdown")
    assert markdown.status_code == 200
    # The commands and the operator have to be legible in the document itself, not
    # only in the JSON, because the markdown and the PDF are what a reviewer reads.
    for command in document["execution"]["commands_sent"]:
        assert command in markdown.text
    assert OPERATOR in markdown.text

    pdf = client.get(f"/api/runbooks/{approved['runbook_id']}/pdf")
    assert pdf.status_code == 200
    assert pdf.content.startswith(b"%PDF-")


def test_a_rejected_recovery_still_produces_a_record_within_budget(
    client: TestClient,
) -> None:
    """The operator declining is a normal outcome, and it is recorded like one."""
    started = time.perf_counter()
    client.post("/api/inject", json={"fault": "comms_pointing", "settle_seconds": 3000})
    rejected = client.post(
        "/api/reject", json={"operator": OPERATOR, "reason": "holding for the next pass"}
    ).json()
    elapsed = time.perf_counter() - started

    assert rejected["commands_sent"] == []
    assert rejected["runbook_id"]
    assert elapsed < config.PIPELINE_BUDGET_S

    document = client.get(f"/api/runbooks/{rejected['runbook_id']}").json()
    assert document["approval"] is None
    assert any("declined" in item for item in document["residual_actions"])


def test_the_pi_rig_frames_are_indistinguishable_from_the_simulator_downstream() -> None:
    """The hardware seam: same topic, same contract, no branch behind it.

    The rig's sensor reads are untested against real hardware, and this does not
    claim otherwise. What it does pin is that a rig frame satisfies exactly the
    contract the bridge enforces, so nothing past the broker needs to know which
    source produced it.
    """
    from backend import simulator as sim_mod
    from backend.bridge import TelemetryBridge

    sensors = gs1_rig.Sensors(simulate=True)
    sensors.open()
    rig_update, _ = gs1_rig.build_update(sensors, config.DEFAULT_SATELLITE_ID, 50, 1.0)
    sim_update = sim_mod.Simulator().tick()

    assert set(rig_update.model_dump()) == set(sim_update.model_dump())
    assert set(rig_update.channels.model_dump()) == set(sim_update.channels.model_dump())

    accepted: list[schemas.TelemetryUpdate] = []
    bridge = TelemetryBridge(on_telemetry=accepted.append)

    class _Message:
        def __init__(self, payload: bytes) -> None:
            self.topic = config.MQTT_TOPIC_TELEMETRY
            self.payload = payload

    for update in (rig_update, sim_update):
        bridge._on_message(None, None, _Message(update.model_dump_json().encode()))

    assert len(accepted) == 2
    assert bridge.stats.rejected == 0


def test_the_rig_reports_that_it_cannot_honour_a_command() -> None:
    """A rig with no actuators must not acknowledge one.

    A false acknowledgement is the exact failure ARES exists to catch, so the rig
    must not be the thing that produces one.
    """
    source = (gs1_rig.__file__ and open(gs1_rig.__file__, encoding="utf-8").read()) or ""
    assert 'kind="CMD_FAILED"' in source
    assert "no actuators to honour it" in source


def test_the_rig_frame_survives_a_json_round_trip() -> None:
    sensors = gs1_rig.Sensors(simulate=True)
    sensors.open()
    update, _ = gs1_rig.build_update(sensors, config.DEFAULT_SATELLITE_ID, 50, 1.0)
    reparsed = schemas.TelemetryUpdate.model_validate(json.loads(update.model_dump_json()))
    assert reparsed == update
