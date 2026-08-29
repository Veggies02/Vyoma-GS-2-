"""Contract tests for the locked shared schemas.

These run without the dataset, without trained weights and without any external
service, so the wire contract can be verified at any point in the build.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
import schemas  # noqa: E402

VALID_TELEMETRY = {
    "type": "TELEMETRY_UPDATE",
    "satellite_id": "VYOMA-1A",
    "timestamp": "2026-08-17T17:30:00Z",
    "channels": {
        "battery_voltage": 27.4,
        "battery_temp": 22.1,
        "attitude_error": 0.02,
        "comms_snr": -70.0,
        "solar_current": 4.0,
        "reaction_wheel_rpm": 1200.0,
    },
    "eclipse": False,
}


def test_telemetry_roundtrip_matches_the_documented_shape():
    update = schemas.TelemetryUpdate.model_validate(VALID_TELEMETRY)
    assert update.model_dump() == VALID_TELEMETRY


def test_telemetry_channel_names_match_config():
    fields = set(schemas.TelemetryChannels.model_fields)
    assert fields == set(config.TELEMETRY_CHANNELS)


def test_telemetry_rejects_a_missing_channel():
    payload = {**VALID_TELEMETRY, "channels": {"battery_voltage": 27.4}}
    with pytest.raises(ValidationError):
        schemas.TelemetryUpdate.model_validate(payload)


def test_telemetry_rejects_an_unknown_field():
    with pytest.raises(ValidationError):
        schemas.TelemetryUpdate.model_validate({**VALID_TELEMETRY, "spacecraft": "MSL"})


def test_event_log_rejects_an_unknown_kind():
    payload = {
        "type": "EVENT_LOG",
        "satellite_id": "VYOMA-1A",
        "timestamp": "2026-08-17T17:30:00Z",
        "kind": "CMD_EXPLODED",
        "detail": "not a real event kind",
    }
    with pytest.raises(ValidationError):
        schemas.EventLogEntry.model_validate(payload)


def test_argus_detection_confidence_is_bounded():
    base = {
        "satellite_id": "VYOMA-1A",
        "anomaly_type": "BATT_THERMAL",
        "severity": "HIGH",
        "channel_errors": {"battery_temp": 0.87},
        "timestamp": "2026-08-17T17:30:00Z",
    }
    assert schemas.ArgusDetection.model_validate({**base, "confidence": 0.94}).confidence == 0.94
    with pytest.raises(ValidationError):
        schemas.ArgusDetection.model_validate({**base, "confidence": 1.4})


def test_argus_anomaly_types_match_config():
    for anomaly_type in config.ANOMALY_TYPES:
        detection = schemas.ArgusDetection.model_validate(
            {
                "satellite_id": "VYOMA-1A",
                "anomaly_type": anomaly_type,
                "confidence": 0.9,
                "severity": "MEDIUM",
                "channel_errors": {},
                "timestamp": "2026-08-17T17:30:00Z",
            }
        )
        assert detection.anomaly_type == anomaly_type
        assert detection.is_early_warning is False


def test_state_keys_cover_the_documented_pipeline_state():
    required = {
        "satellite_id",
        "timestamp",
        "telemetry_window",
        "anomaly_type",
        "confidence",
        "severity",
        "causal_chain",
        "similar_incidents",
        "root_cause_summary",
        "recovery_options",
        "validated_options",
        "approved_option_id",
        "runbook",
        "runbook_id",
        "execution_log",
        "incident_status",
    }
    assert required <= set(schemas.VyomaState.__annotations__)


def test_execution_sequence_covers_the_ares_steps():
    expected = (
        "SEQUENCE_INIT",
        "UPLINK_TX",
        "CMD_ACK",
        "EXEC_MONITOR",
        "PARAM_NOMINAL",
        "INCIDENT_CLOSED",
    )
    assert set(expected) <= set(schemas.ExecutionStepName.__args__)
