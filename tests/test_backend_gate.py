"""Gate tests for the backend, the simulator and the live monitor.

What is pinned:

    the simulator emits the locked wire contract, identical to the rig's
    an injected fault develops in the physics rather than replaying a curve
    a stuck relay accepts the command and does not honour it
    the monitor detects from the telemetry, and warns before a limit is reached
    the live monitor does not claim to be the trained forecaster
    the API refuses to approve an option it did not offer
    the API refuses to approve when no incident is waiting
    the bridge rejects malformed telemetry instead of passing it on
    approval is the only route that can command, and it is attributable

The API tests drive the app through FastAPI's test client with the telemetry loop
disabled, so the assertions are about the routes rather than about timing.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import config
import schemas
from backend import monitor as monitor_mod
from backend import simulator as sim_mod
from backend.bridge import TelemetryBridge
from cassandra.graph import CausalGraph, GraphError


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------
def test_the_simulator_emits_the_locked_wire_contract() -> None:
    """Round-tripped through JSON, because that is how it reaches the bridge."""
    update = sim_mod.Simulator().tick()
    reparsed = schemas.TelemetryUpdate.model_validate(json.loads(update.model_dump_json()))
    assert reparsed.type == "TELEMETRY_UPDATE"
    assert set(reparsed.channels.model_dump()) == set(config.TELEMETRY_CHANNELS)


def test_the_simulator_is_reproducible() -> None:
    """A seeded run makes an acceptance test able to assert on a number."""
    a = sim_mod.settle(sim_mod.Simulator(seed=7), 30)
    b = sim_mod.settle(sim_mod.Simulator(seed=7), 30)
    assert a.model_dump() == b.model_dump()


def test_an_injected_fault_moves_the_physics_not_a_recorded_curve() -> None:
    """The thermal fault has to actually heat the battery over time."""
    nominal = sim_mod.Simulator(seed=11)
    faulted = sim_mod.Simulator(seed=11)
    faulted.inject("heater_relay_stuck")

    clean = sim_mod.settle(nominal, 300).channels.battery_temp
    hot = sim_mod.settle(faulted, 300).channels.battery_temp
    assert hot > clean + 2.0


def test_injecting_a_fault_records_an_event_an_operator_could_read() -> None:
    simulator = sim_mod.Simulator()
    simulator.inject("heater_relay_stuck")
    events = simulator.drain_events()
    assert len(events) == 1
    assert events[0].kind == "CMD_FAILED"
    assert "relay" in events[0].detail


def test_a_stuck_relay_accepts_the_command_and_does_not_honour_it() -> None:
    """The distinction between accepted and effective, in the simulator itself."""
    simulator = sim_mod.Simulator()
    simulator.inject("heater_relay_stuck")
    sim_mod.settle(simulator, 60)

    assert simulator.command("HEATER_OFF") is False
    kinds = [event.kind for event in simulator.drain_events()]
    assert "CMD_SENT" in kinds
    assert "CMD_FAILED" in kinds
    assert "CMD_ACK" not in kinds


def test_a_command_the_fault_does_not_block_is_honoured() -> None:
    simulator = sim_mod.Simulator()
    simulator.inject("heater_relay_stuck")
    assert simulator.command("PAYLOAD_OFF") is True
    assert "CMD_ACK" in [event.kind for event in simulator.drain_events()]


def test_an_unregistered_command_is_refused_by_the_simulator_too() -> None:
    simulator = sim_mod.Simulator()
    assert simulator.command("VENT_COOLANT") is False


def test_clearing_a_fault_does_not_undo_what_it_did() -> None:
    """A fault whose consequences vanish with it makes recovery unnecessary."""
    simulator = sim_mod.Simulator()
    simulator.inject("heater_relay_stuck")
    hot = sim_mod.settle(simulator, 400).channels.battery_temp
    simulator.clear()
    assert simulator.tick().channels.battery_temp > hot - 1.0


def test_the_simulator_hands_over_a_state_the_twins_accept() -> None:
    """The seam between live telemetry and planning, with no invented values."""
    from prometheus import agent as prometheus_agent

    simulator = sim_mod.Simulator()
    simulator.inject("heater_relay_stuck")
    sim_mod.settle(simulator, 200)
    state = simulator.spacecraft_state()

    option = schemas.RecoveryOption(
        option_id="OPT-X",
        name="x",
        steps=[
            schemas.RecoveryStep(
                step_id="S1",
                action="PAYLOAD_OFF",
                target_subsystem="PAY",
                expected_response="load drops",
            )
        ],
        estimated_time=30.0,
        risk_level="MEDIUM",
        subsystems_affected=["PAY"],
        rationale="",
    )
    result = prometheus_agent.validate_option(option, state)
    assert result.verdict in {"TWIN_OK", "UNSAFE"}


def test_comms_margin_follows_pointing_rather_than_being_an_independent_channel() -> None:
    """Two channels that could disagree about the same physical cause would be a bug."""
    simulator = sim_mod.Simulator()
    baseline = sim_mod.settle(simulator, 5)
    drifting = sim_mod.Simulator()
    drifting.inject("comms_pointing")
    degraded = sim_mod.settle(drifting, 5)

    assert degraded.channels.attitude_error > baseline.channels.attitude_error
    assert degraded.channels.comms_snr < baseline.channels.comms_snr


# --------------------------------------------------------------------------
# Live monitor
# --------------------------------------------------------------------------
def test_the_monitor_detects_a_developing_fault_from_the_telemetry() -> None:
    simulator = sim_mod.Simulator()
    simulator.inject("heater_relay_stuck")
    monitor = monitor_mod.LiveMonitor()

    detection = None
    for _ in range(900):
        detection = monitor.observe(simulator.tick()).detection
        if detection and not detection.is_early_warning:
            break

    assert detection is not None
    assert detection.anomaly_type == "BATT_THERMAL"
    assert "battery_temp" in detection.channel_errors
    assert detection.severity in {"LOW", "MEDIUM", "HIGH"}


def test_the_monitor_stays_quiet_on_a_healthy_spacecraft() -> None:
    """A detector that fires on nominal telemetry is worse than none.

    Run long enough to cover the battery settling towards its thermal equilibrium,
    which is where the false positive was: extrapolating the early slope of an
    exponential approach crosses the limit, so the monitor projected an
    overtemperature for a battery sitting 2% of the way to it.
    """
    simulator = sim_mod.Simulator()
    monitor = monitor_mod.LiveMonitor()
    readings = [monitor.observe(simulator.tick()) for _ in range(1200)]

    assert not [r for r in readings if r.opens_incident]
    assert not [r for r in readings if r.early_warning], (
        "a healthy spacecraft settling towards equilibrium must not project a breach"
    )


def test_an_early_warning_is_not_treated_as_an_incident() -> None:
    """One rule, in one place, for what justifies committing the pipeline.

    The live loop and the injection endpoint each decided this for themselves once,
    and the loop opened an incident on a projection - asking an operator to approve
    switching off the heaters of a spacecraft that was entirely nominal.
    """
    warning_only = monitor_mod.Reading(
        detection=schemas.ArgusDetection(
            satellite_id="VYOMA-1",
            anomaly_type="BATT_THERMAL",
            confidence=0.36,
            severity="LOW",
            channel_errors={"battery_temp": 0.03},
            timestamp="2026-03-01T00:00:00Z",
            is_early_warning=True,
        )
    )
    assert not warning_only.opens_incident

    hard = monitor_mod.Reading(
        detection=schemas.ArgusDetection(
            satellite_id="VYOMA-1",
            anomaly_type="BATT_THERMAL",
            confidence=0.9,
            severity="HIGH",
            channel_errors={"battery_temp": 0.95},
            timestamp="2026-03-01T00:00:00Z",
            is_early_warning=False,
        )
    )
    assert hard.opens_incident
    assert not monitor_mod.Reading().opens_incident


def test_an_early_warning_needs_the_channel_to_be_genuinely_elevated() -> None:
    """A slope alone is not evidence; a slope on an already-elevated channel is."""
    assert monitor_mod.EARLY_WARNING_MIN_FRACTION > 0.0
    assert monitor_mod.EARLY_WARNING_MIN_FRACTION < monitor_mod.LIMIT_FRACTION


def test_the_monitor_warns_before_a_limit_is_reached() -> None:
    """An early warning with a projected time to breach, not an alarm after the fact."""
    simulator = sim_mod.Simulator()
    simulator.inject("heater_relay_stuck")
    monitor = monitor_mod.LiveMonitor()

    warning = None
    for _ in range(400):
        update = simulator.tick()
        warning = monitor.observe(update).early_warning
        if warning:
            breached = update.channels.battery_temp >= config.BATTERY_TEMP_MAX_C
            assert not breached, "an early warning after the breach is not early"
            break

    assert warning is not None
    assert warning.channel == "battery_temp"
    assert 0 < warning.eta_seconds <= monitor_mod.EARLY_WARNING_HORIZON_S


def test_the_monitor_does_not_repeat_one_fault_on_every_sample() -> None:
    simulator = sim_mod.Simulator()
    simulator.inject("heater_relay_stuck")
    monitor = monitor_mod.LiveMonitor(cooldown_ticks=30)
    readings = [monitor.observe(simulator.tick()) for _ in range(900)]
    hard = [
        r.detection for r in readings if r.detection and not r.detection.is_early_warning
    ]
    assert len(hard) < 40, "one developing fault should not open an incident per second"


def test_the_live_monitor_does_not_claim_to_be_the_trained_forecaster() -> None:
    """The two operate in different units; conflating them would fabricate a scale.

    Pinned as a documentation assertion because the failure is one of claim, not of
    computation: the number is a margin fraction and must not be presented as the
    forecaster's score.
    """
    text = monitor_mod.__doc__ or ""
    assert "not the trained ARGUS model" in text
    assert "no honest mapping" in text


def test_every_monitored_limit_is_the_limit_the_twin_enforces() -> None:
    limits = {limit.channel: limit.limit for limit in monitor_mod.LIMITS}
    assert limits["battery_temp"] == config.BATTERY_TEMP_MAX_C
    assert limits["battery_voltage"] == config.BATTERY_VOLTAGE_MIN_V
    assert limits["attitude_error"] == config.ATTITUDE_ERROR_MAX_DEG
    assert limits["reaction_wheel_rpm"] == config.WHEEL_RPM_MAX


# --------------------------------------------------------------------------
# Bridge
# --------------------------------------------------------------------------
def test_the_bridge_rejects_malformed_telemetry_instead_of_passing_it_on() -> None:
    """Exactly one place is responsible for checking, so downstream can assume."""
    accepted: list[schemas.TelemetryUpdate] = []
    bridge = TelemetryBridge(on_telemetry=accepted.append)

    class _Message:
        def __init__(self, topic: str, payload: bytes) -> None:
            self.topic = topic
            self.payload = payload

    good = sim_mod.Simulator().tick().model_dump_json().encode()
    bridge._on_message(None, None, _Message(config.MQTT_TOPIC_TELEMETRY, good))
    assert len(accepted) == 1

    bridge._on_message(None, None, _Message(config.MQTT_TOPIC_TELEMETRY, b"not json"))
    bridge._on_message(
        None,
        None,
        _Message(config.MQTT_TOPIC_TELEMETRY, json.dumps({"satellite_id": "X"}).encode()),
    )
    bridge._on_message(
        None,
        None,
        _Message(
            config.MQTT_TOPIC_TELEMETRY,
            json.dumps(
                {
                    **json.loads(good),
                    "channels": {**json.loads(good)["channels"], "extra_channel": 1.0},
                }
            ).encode(),
        ),
    )

    assert len(accepted) == 1, "no malformed message may reach a callback"
    assert bridge.stats.rejected == 3
    assert any("not JSON" in reason for reason in bridge.stats.rejections)
    assert any("schema violation" in reason for reason in bridge.stats.rejections)


def test_the_bridge_names_the_field_that_was_wrong() -> None:
    """So a rig author can fix it without guessing."""
    bridge = TelemetryBridge()

    class _Message:
        topic = config.MQTT_TOPIC_EVENTS
        payload = json.dumps(
            {
                "satellite_id": "VYOMA-1",
                "timestamp": "2026-03-01T00:00:00Z",
                "kind": "NOT_A_KIND",
                "detail": "x",
            }
        ).encode()

    bridge._on_message(None, None, _Message())
    assert bridge.stats.rejected == 1
    assert "kind" in bridge.stats.rejections[0]


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    """The app with its telemetry loop disabled and a temporary runbook store."""
    from backend import app as app_mod

    try:
        graph = CausalGraph.from_env()
    except GraphError as exc:
        pytest.skip(f"Neo4j unavailable: {exc}")
    graph.seed()

    async def no_loop() -> None:
        return None

    monkeypatch.setattr(app_mod, "_telemetry_loop", no_loop)
    monkeypatch.setattr(app_mod.chronicle_store, "DEFAULT_DB_PATH", tmp_path / "rb.sqlite3")

    app_mod.mission = app_mod.Mission()
    with TestClient(app_mod.app) as test_client:
        app_mod.mission.graph = graph
        from orchestration.graph import PipelineRunner
        from orchestration.pipeline import Dependencies

        app_mod.mission.runner = PipelineRunner(
            deps=Dependencies(graph=graph, runbook_db=tmp_path / "rb.sqlite3")
        )
        yield test_client
    graph.close()


def test_health_reports_what_is_actually_up(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["neo4j"] == "connected"
    assert body["diagnosis_available"] is True


def test_the_fault_list_matches_what_can_be_injected(client: TestClient) -> None:
    keys = {item["key"] for item in client.get("/api/faults").json()}
    assert keys == set(sim_mod.FAULTS)


def test_injecting_an_unknown_fault_is_a_404(client: TestClient) -> None:
    response = client.post("/api/inject", json={"fault": "solar_flare"})
    assert response.status_code == 404
    assert "unknown fault" in response.json()["detail"]


@pytest.mark.parametrize("fault", sorted(sim_mod.FAULTS))
def test_every_fault_is_detectable_within_its_own_settling_time(fault: str) -> None:
    """A fault the caller has to know the timescale of is a fault that gets missed.

    It was missed. One settling time was shared by every fault, which was ample for a
    saturated wheel - out of limits on the first tick - and far too short for a pack
    that has to physically heat up or discharge. Injecting either slow fault ran the
    simulator, scored it, found nothing, and told the operator the spacecraft was
    healthy.

    So each fault declares its own development time and this asserts the declaration
    is true, per fault, at the point where a change to the thermal model or the
    limits would otherwise break it silently. Run scripts/measure_faults.py to see
    the measured times and re-derive them.
    """
    simulator = sim_mod.Simulator()
    monitor = monitor_mod.LiveMonitor()
    declared = simulator.inject(fault).develops_in_s

    detected_at = None
    for step in range(1, int(declared / simulator.dt) + 1):
        if monitor.observe(simulator.tick()).opens_incident:
            detected_at = step * simulator.dt
            break

    assert detected_at is not None, (
        f"{fault} declares it develops in {declared:.0f}s but nothing was detected in "
        "that time, so injecting it would report a healthy spacecraft"
    )


@pytest.mark.parametrize("fault", sorted(sim_mod.FAULTS))
def test_injecting_a_fault_needs_no_timing_knowledge_from_the_caller(
    client: TestClient, fault: str
) -> None:
    """The default path, which is the one the dashboard uses."""
    body = client.post("/api/inject", json={"fault": fault}).json()
    assert body["detected"] is True, body.get("detail")
    assert body["awaiting_approval"] is True
    assert body["options"], f"{fault} was detected but offered the operator nothing"


def test_injection_runs_the_pipeline_to_the_gate_without_commanding(
    client: TestClient,
) -> None:
    body = client.post(
        "/api/inject", json={"fault": "heater_relay_stuck", "settle_seconds": 600}
    ).json()

    assert body["detected"] is True
    assert body["awaiting_approval"] is True
    assert body["options"], "the operator must be offered something"

    state = client.get("/api/state").json()
    assert state["awaiting_approval"] is True
    assert state["execution_log"] == []


def test_approving_an_option_that_was_not_offered_is_refused(client: TestClient) -> None:
    client.post("/api/inject", json={"fault": "heater_relay_stuck", "settle_seconds": 600})
    response = client.post(
        "/api/approve", json={"operator": "fc.patil", "option_id": "OPT-INVENTED"}
    )
    assert response.status_code == 400
    assert "not offered" in response.json()["detail"]
    assert client.get("/api/state").json()["execution_log"] == []


def test_approving_with_no_incident_open_is_refused(client: TestClient) -> None:
    response = client.post(
        "/api/approve", json={"operator": "fc.patil", "option_id": "OPT-MINIMAL"}
    )
    assert response.status_code == 404


def test_approval_requires_an_operator_name(client: TestClient) -> None:
    """An unattributable approval is not an approval."""
    client.post("/api/inject", json={"fault": "heater_relay_stuck", "settle_seconds": 600})
    response = client.post("/api/approve", json={"operator": "", "option_id": "OPT-MINIMAL"})
    assert response.status_code == 422


def test_a_second_injection_while_an_incident_is_open_is_refused(
    client: TestClient,
) -> None:
    client.post("/api/inject", json={"fault": "heater_relay_stuck", "settle_seconds": 600})
    response = client.post("/api/inject", json={"fault": "wheel_saturation"})
    assert response.status_code == 409


def test_approving_executes_and_produces_a_runbook(client: TestClient) -> None:
    injected = client.post(
        "/api/inject", json={"fault": "heater_relay_stuck", "settle_seconds": 600}
    ).json()
    option_id = injected["options"][0]["option"]["option_id"]

    body = client.post(
        "/api/approve", json={"operator": "fc.patil", "option_id": option_id}
    ).json()

    assert body["approved"] == option_id
    assert body["operator"] == "fc.patil"
    assert body["runbook_id"]

    document = client.get(f"/api/runbooks/{body['runbook_id']}").json()
    assert document["approval"]["operator"] == "fc.patil"

    # Status checked before content: a 404 body quotes the requested id back, so
    # "the id appears in the response" passes against an error page. That is exactly
    # how a shadowed route went unnoticed once already.
    markdown = client.get(f"/api/runbooks/{body['runbook_id']}/markdown")
    assert markdown.status_code == 200
    assert "# Anomaly Runbook" in markdown.text
    assert body["runbook_id"] in markdown.text

    pdf = client.get(f"/api/runbooks/{body['runbook_id']}/pdf")
    assert pdf.status_code == 200
    assert pdf.content.startswith(b"%PDF-")


def test_rejecting_records_the_decision_and_commands_nothing(client: TestClient) -> None:
    client.post("/api/inject", json={"fault": "heater_relay_stuck", "settle_seconds": 600})
    body = client.post(
        "/api/reject", json={"operator": "fc.patil", "reason": "next pass"}
    ).json()

    assert body["commands_sent"] == []
    assert body["runbook_id"]
    document = client.get(f"/api/runbooks/{body['runbook_id']}").json()
    assert any("declined" in item for item in document["residual_actions"])


def test_an_unknown_runbook_is_a_404_not_an_invented_document(client: TestClient) -> None:
    assert client.get("/api/runbooks/RB-00000000-DEADBEEF").status_code == 404


def test_the_websocket_carries_the_incident_events(client: TestClient) -> None:
    """A dashboard connecting mid-incident sees what already happened."""
    from backend import app as app_mod

    client.post("/api/inject", json={"fault": "heater_relay_stuck", "settle_seconds": 600})
    assert app_mod.mission.hub.recent, "events must be buffered for a late joiner"

    with client.websocket_connect("/ws") as socket:
        types = {json.loads(socket.receive_text())["type"] for _ in range(3)}
    assert types & {"AGENT_STATUS", "APPROVAL_REQUIRED", "EVENT_LOG"}


def test_the_dashboard_cannot_command_over_the_websocket(client: TestClient) -> None:
    """Approval goes through the attributed REST route, not the viewer socket."""
    with client.websocket_connect("/ws") as socket:
        socket.send_text(json.dumps({"type": "APPROVE", "option_id": "OPT-MINIMAL"}))
        socket.send_text("HEATER_OFF")
    assert client.get("/api/state").json()["execution_log"] == []


def test_reset_clears_the_incident_but_keeps_the_archive(client: TestClient) -> None:
    injected = client.post(
        "/api/inject", json={"fault": "heater_relay_stuck", "settle_seconds": 600}
    ).json()
    client.post(
        "/api/approve",
        json={"operator": "fc.patil", "option_id": injected["options"][0]["option"]["option_id"]},
    )
    before = client.get("/api/runbooks").json()

    client.post("/api/reset")
    after = client.get("/api/runbooks").json()

    assert len(after) == len(before), "a reset must not erase the record"
    assert client.get("/api/state").json()["incident_status"] == "MONITORING"


def test_all_6_fault_cards_exist_and_match_channels() -> None:
    """All 6 fault cards exist and map to the 6 real telemetry channels."""
    assert len(sim_mod.FAULTS) == 6
    fault_keys = set(sim_mod.FAULTS.keys())
    assert "solar_degrade" in fault_keys
    assert "wheel_speed_fault" in fault_keys
    assert sim_mod.FAULTS["solar_degrade"].label == "Solar Power Fault"
    assert sim_mod.FAULTS["wheel_speed_fault"].label == "Wheel Speed Fault"


def test_solar_degrade_fault_ramps_solar_current() -> None:
    sim = sim_mod.Simulator(seed=1)
    sim.inject("solar_degrade")
    assert sim.tick().channels.solar_current > 8.0
    settled = sim_mod.settle(sim, 15)
    assert settled.channels.solar_current < 3.0


def test_wheel_speed_fault_ramps_reaction_wheel_rpm() -> None:
    sim = sim_mod.Simulator(seed=1)
    sim.inject("wheel_speed_fault")
    assert sim.tick().channels.reaction_wheel_rpm < 2500.0
    settled = sim_mod.settle(sim, 15)
    assert settled.channels.reaction_wheel_rpm >= config.WHEEL_RPM_MAX
