"""Gate tests for CHRONICLE.

A runbook is the artefact somebody trusts months later, when nobody remembers the
event. So what is pinned is fidelity, not formatting:

    every field traces to something the pipeline recorded - nothing is invented
    an option the twin rejected still appears, with the constraint it breached
    an execution that acked everything but left the spacecraft out of limits is
        not written up as closed
    a partial incident produces a record that says which stage did not run
    the id is stable for one incident and different for different incidents
    the store is idempotent, and both markdown and PDF actually render

The invention test matters most. A document that reads well but describes a
slightly different incident than the one that happened is worse than a terse one,
because it will be believed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import config
from chronicle import runbook as chronicle
from chronicle import store


def _closed_state() -> dict[str, Any]:
    """A full incident that went cleanly, end to end."""
    return {
        "satellite_id": "VYOMA-1",
        "timestamp": "2026-03-01T04:12:00Z",
        "anomaly_type": "BATT_THERMAL",
        "severity": "HIGH",
        "confidence": 0.91,
        "channel_errors": {"battery_temp": 0.82, "battery_voltage": 0.31},
        "is_early_warning": False,
        "root_cause_summary": "Heater relay stuck closed at 49.5% confidence.",
        "causal_chain": [
            {
                "source": "RC_HEATER_RELAY_STUCK_CLOSED",
                "relation": "CAUSES",
                "target": "M_CONTINUOUS_HEATING",
                "subsystem": "TCS",
            },
            {
                "source": "M_CONTINUOUS_HEATING",
                "relation": "CAUSES",
                "target": "S_BATTERY_OVERTEMP",
                "subsystem": "TCS",
            },
            {
                "source": "S_BATTERY_OVERTEMP",
                "relation": "INDICATES",
                "target": "BATT_THERMAL",
                "subsystem": "TCS",
            },
        ],
        "event_log_evidence": [
            {
                "timestamp": "2026-03-01T04:10:00Z",
                "kind": "FDIR",
                "detail": "heater relay B commanded off, no state change",
                "matched_keyword": "relay",
                "weight": 1.4,
            }
        ],
        "similar_incidents": [
            {
                "incident_id": "INC-2024-118",
                "resolution": "Switched to redundant heater string B.",
                "similarity": 0.87,
            }
        ],
        "validated_options": [
            {
                "option": {
                    "option_id": "OPT-MINIMAL",
                    "name": "De-energise the stuck heater string",
                    "steps": [
                        {
                            "step_id": "S1",
                            "action": "HEATER_OFF",
                            "target_subsystem": "TCS",
                            "expected_response": "heater load drops 60 W",
                        }
                    ],
                    "estimated_time": 45.0,
                    "risk_level": "LOW",
                    "subsystems_affected": ["TCS"],
                    "rationale": "Removes the heat input driving the overtemperature.",
                },
                "verdict": "TWIN_OK",
                "violations": [],
                "margins": {"battery_temp_peak_c": 28.4},
                "twin_summary": "Peak 28.4 C against a 45 C limit.",
            },
            {
                "option": {
                    "option_id": "OPT-PROTECT",
                    "name": "Enter safe mode",
                    "steps": [
                        {
                            "step_id": "S1",
                            "action": "ENTER_SAFE_MODE",
                            "target_subsystem": "EPS",
                            "expected_response": "non-essential loads shed",
                        }
                    ],
                    "estimated_time": 300.0,
                    "risk_level": "HIGH",
                    "subsystems_affected": ["EPS", "PAYLOAD"],
                    "rationale": "Containment of last resort.",
                },
                "verdict": "UNSAFE",
                "violations": [
                    {
                        "constraint": "battery_voltage",
                        "limit": config.BATTERY_VOLTAGE_MIN_V,
                        "observed": 21.7,
                        "step_index": 0,
                    }
                ],
                "margins": {},
                "twin_summary": "Bus voltage falls to 21.7 V against a 24.0 V floor.",
            },
        ],
        "approved_option_id": "OPT-MINIMAL",
        "approval": {
            "operator": "fc.patil",
            "option_id": "OPT-MINIMAL",
            "timestamp": "2026-03-01T04:13:10Z",
        },
        "execution_log": [
            {
                "step": "SEQUENCE_INIT",
                "status": "OK",
                "log": "authorised by fc.patil",
                "timestamp": "2026-03-01T04:13:11Z",
            },
            {
                "step": "CMD_ACK",
                "status": "OK",
                "log": "HEATER_OFF acknowledged",
                "timestamp": "2026-03-01T04:13:12Z",
            },
            {
                "step": "INCIDENT_CLOSED",
                "status": "OK",
                "log": "confirmed",
                "timestamp": "2026-03-01T04:13:40Z",
            },
        ],
        "commands_sent": ["HEATER_OFF"],
        "execution_summary": "Executed 1 command; battery 31.5 C -> 28.4 C.",
        "telemetry_before": {"battery_temp": 31.5, "battery_voltage": 25.77},
        "telemetry_after": {"battery_temp": 28.4, "battery_voltage": 26.04},
        "limit_checks": {
            "battery_temp_c": {
                "observed": 28.4,
                "limit": config.BATTERY_TEMP_MAX_C,
                "within": True,
            },
            "battery_voltage_v": {
                "observed": 26.04,
                "limit": config.BATTERY_VOLTAGE_MIN_V,
                "within": True,
            },
        },
        "incident_status": "CLOSED",
    }


# --------------------------------------------------------------------------
# Fidelity
# --------------------------------------------------------------------------
def test_the_runbook_reports_only_what_the_pipeline_recorded() -> None:
    """No stage may be described unless it produced evidence.

    The failure mode being blocked is a document that fills a gap with a plausible
    sentence, which is the thing that makes a record untrustworthy.
    """
    state = _closed_state()
    book = chronicle.build(state)

    assert book.anomaly_type == state["anomaly_type"]
    assert book.detection["confidence"] == state["confidence"]
    assert book.detection["channel_errors"] == state["channel_errors"]
    assert book.diagnosis["root_cause_summary"] == state["root_cause_summary"]
    assert book.diagnosis["causal_chain"] == state["causal_chain"]
    assert book.approval == state["approval"]
    assert book.execution["records"] == state["execution_log"]
    assert book.verification["limit_checks"] == state["limit_checks"]


def test_a_rejected_option_is_recorded_with_the_constraint_it_breached() -> None:
    """What was considered, not only what was done.

    A record that lists only the executed option hides the reasoning, and the
    rejected options are the evidence that the safety gate discriminates at all.
    """
    book = chronicle.build(_closed_state())

    assert [o["option_id"] for o in book.options_considered] == ["OPT-MINIMAL"]
    assert [o["option_id"] for o in book.options_rejected] == ["OPT-PROTECT"]

    rejected = book.options_rejected[0]
    assert rejected["verdict"] == "UNSAFE"
    assert rejected["violations"][0]["constraint"] == "battery_voltage"
    assert "21.7" in rejected["twin_summary"]

    markdown = chronicle.render_markdown(book)
    assert "OPT-PROTECT" in markdown
    assert "Rejected by the digital twin" in markdown


def test_an_acknowledged_but_ineffective_execution_is_not_written_up_as_closed() -> None:
    """The stuck-relay case has to survive into the record intact."""
    state = _closed_state()
    state["incident_status"] = "EXECUTING"
    state["limit_checks"] = {
        "battery_temp_c": {
            "observed": 37.2,
            "limit": config.BATTERY_TEMP_MAX_C,
            "within": False,
        }
    }
    state["execution_log"] = state["execution_log"][:2]
    state["execution_summary"] = "Command acknowledged but the battery is still hot."

    book = chronicle.build(state)

    assert not book.verification["closed"]
    assert any("remains outside limits" in item for item in book.residual_actions)
    markdown = chronicle.render_markdown(book)
    assert "Incident NOT closed" in markdown
    assert "37.2" in markdown


def test_an_undiagnosed_incident_says_so_rather_than_guessing() -> None:
    state = _closed_state()
    state["causal_chain"] = []
    state["root_cause_summary"] = ""
    state["event_log_evidence"] = []
    state["similar_incidents"] = []

    book = chronicle.build(state)
    assert not book.diagnosis["diagnosed"]
    assert any("not diagnosed" in item for item in book.residual_actions)
    assert "deliberate refusal" in chronicle.render_markdown(book)


def test_an_unapproved_incident_records_that_nothing_was_sent() -> None:
    state = _closed_state()
    state.pop("approval")
    state.pop("execution_log")
    state["incident_status"] = "AWAITING_APPROVAL"

    book = chronicle.build(state)
    assert book.approval is None
    assert not book.execution["executed"]
    assert any("never approved" in item for item in book.residual_actions)
    assert "no commands were sent" in chronicle.render_markdown(book)


def test_a_declined_incident_is_distinguished_from_one_that_was_never_answered() -> None:
    """An operator saying no is a decision, and the record has to show it as one."""
    state = _closed_state()
    state.pop("approval")
    state.pop("execution_log")
    state["approval_declined"] = True
    state["rejection_reason"] = "fc.patil: holding for the next ground pass"

    book = chronicle.build(state)
    residual = " ".join(book.residual_actions)
    assert "declined" in residual
    assert "holding for the next ground pass" in residual


def test_no_safe_option_is_reported_as_such_rather_than_as_an_unmade_decision() -> None:
    state = _closed_state()
    state.pop("approval")
    state.pop("execution_log")
    state["validated_options"] = [state["validated_options"][1]]  # the UNSAFE one

    book = chronicle.build(state)
    residual = " ".join(book.residual_actions)
    assert "rejected by the digital twin" in residual
    assert "never approved" not in residual


def test_a_containment_only_plan_is_flagged_as_leaving_the_fault_unresolved() -> None:
    state = _closed_state()
    state["shortfall"] = True
    state["definitive_fix"] = "Replace the heater relay on the next servicing mission."

    book = chronicle.build(state)
    residual = " ".join(book.residual_actions)
    assert "containment only" in residual
    assert "servicing mission" in residual


def test_a_clean_incident_has_no_invented_residual_actions() -> None:
    book = chronicle.build(_closed_state())
    assert book.residual_actions == []
    assert "None. The fault was diagnosed" in chronicle.render_markdown(book)


# --------------------------------------------------------------------------
# Structure and identity
# --------------------------------------------------------------------------
def test_the_runbook_has_every_ecss_section() -> None:
    markdown = chronicle.render_markdown(chronicle.build(_closed_state()))
    for heading in (
        "## 1. Identification",
        "## 2. Description",
        "## 3. Analysis",
        "## 4. Options considered",
        "## 5. Actions taken",
        "## 6. Verification",
        "## 7. Residual actions",
        "## 8. Timeline",
    ):
        assert heading in markdown


def test_the_timeline_is_ordered_and_covers_every_stage_that_ran() -> None:
    book = chronicle.build(_closed_state())
    stages = [entry["stage"] for entry in book.timeline]
    assert stages[:4] == ["DETECTED", "DIAGNOSED", "VALIDATED", "APPROVED"]
    assert "INCIDENT_CLOSED" in stages


def test_the_id_is_stable_for_one_incident() -> None:
    state = _closed_state()
    assert chronicle.build(state).runbook_id == chronicle.build(state).runbook_id


def test_different_incidents_at_the_same_instant_get_different_ids() -> None:
    """Two faults reported together must not collide.

    They did: satellite, time and anomaly type were not enough to tell a thermal
    event from a power deficit raised in the same second, and since the store is
    keyed on the id, the second overwrote the first.
    """
    first = _closed_state()
    second = _closed_state()
    second["channel_errors"] = {"battery_voltage": 0.77}
    assert chronicle.build(first).runbook_id != chronicle.build(second).runbook_id


def test_the_same_detection_resolved_two_ways_gets_two_records() -> None:
    """Approved and declined are different events, not one incident written twice.

    They collided too. The archive is keyed on the id, so an operator declining and
    then a later run being approved left only whichever was written last - and the
    one thing a record of a declined recovery is for is being there afterwards.
    """
    approved = _closed_state()
    declined = _closed_state()
    declined.pop("approval", None)
    declined["approval_declined"] = True
    declined["rejection_reason"] = "holding for the next ground pass"
    declined["commands_sent"] = []

    assert chronicle.build(approved).runbook_id != chronicle.build(declined).runbook_id
    # Same outcome twice still lands on one id, which is what the derived id is for.
    assert chronicle.build(declined).runbook_id == chronicle.build(declined).runbook_id


def test_a_partial_incident_still_produces_a_record() -> None:
    """Detected and nothing else: the record must not need a complete pipeline."""
    book = chronicle.build(
        {
            "satellite_id": "VYOMA-1",
            "timestamp": "2026-03-01T04:12:00Z",
            "anomaly_type": "ADCS_DRIFT",
            "confidence": 0.55,
            "channel_errors": {"attitude_error": 0.6},
            "incident_status": "DETECTED",
        }
    )
    assert book.runbook_id.startswith("RB-20260301-")
    assert book.detection["detected"]
    assert not book.diagnosis["diagnosed"]
    assert not book.execution["executed"]
    assert chronicle.render_markdown(book)


# --------------------------------------------------------------------------
# Rendering and persistence
# --------------------------------------------------------------------------
def test_the_pdf_renders_and_is_a_real_pdf(tmp_path: Path) -> None:
    book = chronicle.build(_closed_state())
    path = chronicle.write_pdf(book, tmp_path / "runbook.pdf")
    data = path.read_bytes()
    assert data.startswith(b"%PDF-")
    assert data.rstrip().endswith(b"%%EOF")
    assert len(data) > 2000


def test_markdown_and_json_write_the_same_incident(tmp_path: Path) -> None:
    book = chronicle.build(_closed_state())
    markdown = chronicle.write_markdown(book, tmp_path / "runbook.md").read_text(
        encoding="utf-8"
    )
    document = json.loads(
        chronicle.write_json(book, tmp_path / "runbook.json").read_text(encoding="utf-8")
    )
    assert book.runbook_id in markdown
    assert document["runbook_id"] == book.runbook_id
    assert document["schema_version"] == chronicle.SCHEMA_VERSION


def test_saving_the_same_incident_twice_updates_one_row(tmp_path: Path) -> None:
    """Re-running a pipeline must not leave two near-identical records to tell apart."""
    db = tmp_path / "runbooks.sqlite3"
    book = chronicle.build(_closed_state())

    store.save(book, db)
    store.save(book, db)
    assert store.count(db) == 1

    loaded = store.load(book.runbook_id, db)
    assert loaded is not None
    assert loaded["execution"]["commands_sent"] == ["HEATER_OFF"]


def test_the_store_index_carries_enough_for_a_list_view(tmp_path: Path) -> None:
    db = tmp_path / "runbooks.sqlite3"
    store.save(chronicle.build(_closed_state()), db)

    rows = store.recent(path=db)
    assert len(rows) == 1
    row = rows[0]
    assert row["anomaly_type"] == "BATT_THERMAL"
    assert row["root_cause"] == "RC_HEATER_RELAY_STUCK_CLOSED"
    assert row["closed"] == 1


def test_loading_an_unknown_runbook_returns_nothing_rather_than_inventing_one(
    tmp_path: Path,
) -> None:
    assert store.load("RB-00000000-DEADBEEF", tmp_path / "runbooks.sqlite3") is None
