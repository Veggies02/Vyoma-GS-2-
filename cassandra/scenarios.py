"""Diagnosis scenarios for CASSANDRA, used by the demo and the gate test.

Each scenario is a detection plus the event log that accompanied it. They exist to
exercise the behaviours that distinguish a real diagnosis from a lookup table:

* the same telemetry with and without a corroborating event log must not produce
  the same ranking, or the event log is decorative
* an anomaly reported on one subsystem must be attributable to a fault in
  another, or the causal graph is only a per-subsystem rule table
* observation weighting must matter, so that which channel fired changes the
  answer even when the anomaly type does not
"""

from __future__ import annotations

from dataclasses import dataclass, field

import schemas

SATELLITE = "VYOMA-1"
T0 = "2026-08-17T18:00:00Z"


def _event(kind: str, detail: str, timestamp: str = T0) -> schemas.EventLogEntry:
    return schemas.EventLogEntry(
        satellite_id=SATELLITE,
        timestamp=timestamp,
        kind=kind,  # type: ignore[arg-type]
        detail=detail,
    )


@dataclass(frozen=True)
class Scenario:
    name: str
    question: str
    detection: schemas.ArgusDetection
    event_log: list[schemas.EventLogEntry] = field(default_factory=list)
    # What the scenario is built to demonstrate. Not an assertion - the gate test
    # states its own expectations - but it records intent next to the fixture.
    expectation: str = ""


def _detection(
    anomaly_type: str,
    channel_errors: dict[str, float],
    severity: str = "HIGH",
    confidence: float = 0.9,
) -> schemas.ArgusDetection:
    return schemas.ArgusDetection(
        satellite_id=SATELLITE,
        anomaly_type=anomaly_type,  # type: ignore[arg-type]
        confidence=confidence,
        severity=severity,  # type: ignore[arg-type]
        channel_errors=channel_errors,
        timestamp=T0,
    )


HEATER_RELAY_WITH_LOG = Scenario(
    name="battery thermal, heater command rejected",
    question="Does a failed heater command change which cause leads?",
    detection=_detection("BATT_THERMAL", {"battery_temp": 0.94, "battery_voltage": 0.31}),
    event_log=[
        _event("CMD_SENT", "HEATER_OFF issued to battery survival heater string A"),
        _event("CMD_FAILED", "HEATER_OFF rejected: relay position unchanged after 3 s"),
    ],
    expectation="a stuck heater relay should lead once the log corroborates it",
)

HEATER_RELAY_WITHOUT_LOG = Scenario(
    name="battery thermal, identical telemetry, silent log",
    question="With no event log, does the ranking fall back to physics and priors?",
    detection=_detection("BATT_THERMAL", {"battery_temp": 0.94, "battery_voltage": 0.31}),
    event_log=[],
    expectation="same telemetry, but the stuck relay loses its corroboration",
)

ECLIPSE_DEFICIT = Scenario(
    name="battery thermal reported, but voltage and array current lead",
    question="Does which channel fired change the diagnosis?",
    detection=_detection(
        "BATT_THERMAL",
        {"battery_voltage": 0.96, "solar_current": 0.88, "battery_temp": 0.12},
    ),
    event_log=[_event("MODE_CHANGE", "ECLIPSE entry, orbit 4412")],
    expectation="a power deficit should outrank a thermal fault on these channels",
)

WHEEL_BEARING = Scenario(
    name="attitude drift with wheel saturation",
    question="Is a multi-hop mechanical chain recovered end to end?",
    detection=_detection(
        "ADCS_DRIFT", {"reaction_wheel_rpm": 0.97, "attitude_error": 0.72}
    ),
    event_log=[
        _event("CMD_FAILED", "WHEEL_3 torque command rejected, speed at limit"),
        _event("MODE_CHANGE", "MOMENTUM_OFFLOAD to magnetorquers requested"),
    ],
    expectation="bearing wear -> friction rise -> saturation, with the log agreeing",
)

STAR_TRACKER_BLINDING = Scenario(
    name="attitude drift with no wheel involvement",
    question="Does a sensing fault outrank an actuator fault on the same anomaly?",
    detection=_detection("ADCS_DRIFT", {"attitude_error": 0.93}),
    event_log=[_event("MODE_CHANGE", "STAR_TRACKER_A reports SUN_INTRUSION in field of view")],
    expectation="tracker blinding should lead when the wheel channel is quiet",
)

COMMS_POINTING = Scenario(
    name="comms degraded, antenna command rejected",
    question="Does the obvious comms fault lead when the log names it?",
    detection=_detection("COMMS_DEGRADE", {"comms_snr": 0.91}),
    event_log=[_event("CMD_FAILED", "ANTENNA gimbal slew rejected: limit switch active")],
    expectation="antenna pointing should lead",
)

COMMS_CAUSED_BY_ADCS_NO_LOG = Scenario(
    name="comms degraded with attitude anomalous, silent log",
    question="On physics alone, which cause leads a cross-subsystem case?",
    detection=_detection("COMMS_DEGRADE", {"comms_snr": 0.89, "attitude_error": 0.83}),
    event_log=[],
    expectation=(
        "the direct COMM fault should lead: its chain to the symptom is shorter "
        "and stronger than the route in from ADCS"
    ),
)

COMMS_CAUSED_BY_ADCS = Scenario(
    name="comms degraded, but the log implicates the star tracker",
    question="Can corroboration attribute a COMM symptom to an ADCS root cause?",
    detection=_detection("COMMS_DEGRADE", {"comms_snr": 0.89, "attitude_error": 0.83}),
    event_log=[
        _event("MODE_CHANGE", "STAR_TRACKER_A head disabled by fault protection"),
        _event("MODE_CHANGE", "SUN_INTRUSION keep-out cone violated at tracker boresight"),
    ],
    expectation=(
        "two independent log signatures should overturn the direct COMM fault and "
        "surface the three-hop chain attitude knowledge error -> boresight offset "
        "-> SNR loss, which a per-subsystem rule table cannot express at all"
    ),
)

ALL_SCENARIOS: tuple[Scenario, ...] = (
    HEATER_RELAY_WITH_LOG,
    HEATER_RELAY_WITHOUT_LOG,
    ECLIPSE_DEFICIT,
    WHEEL_BEARING,
    STAR_TRACKER_BLINDING,
    COMMS_POINTING,
    COMMS_CAUSED_BY_ADCS_NO_LOG,
    COMMS_CAUSED_BY_ADCS,
)

# Pairs differing only in the event log. Each isolates the contribution of
# evidence fusion: identical telemetry, different corroboration.
EVIDENCE_PAIRS: tuple[tuple[Scenario, Scenario], ...] = (
    (HEATER_RELAY_WITHOUT_LOG, HEATER_RELAY_WITH_LOG),
    (COMMS_CAUSED_BY_ADCS_NO_LOG, COMMS_CAUSED_BY_ADCS),
)
