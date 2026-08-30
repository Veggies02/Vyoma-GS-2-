"""Locked wire and state schemas for VYOMA.

These definitions are the contract between every component: the simulator, the
Raspberry Pi 5 rig, the MQTT bridge, the five agents, the FastAPI backend and
the dashboard. A publisher is either valid against these models or it is
rejected at the boundary - the agents never see a half-checked payload, and
hardware telemetry is indistinguishable from simulated telemetry downstream.

Anything added here must trace to a clause in problem statement SH-DST-01.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

AnomalyType = Literal[
    "BATT_THERMAL", "ADCS_DRIFT", "COMMS_DEGRADE", "SOLAR_DEGRADE", "WHEEL_SATURATION"
]
Severity = Literal["LOW", "MEDIUM", "HIGH"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
Subsystem = Literal["EPS", "TCS", "ADCS", "COMM", "OBC", "PAY"]
EventKind = Literal["CMD_SENT", "CMD_ACK", "CMD_FAILED", "MODE_CHANGE"]
TwinVerdict = Literal["TWIN_OK", "UNSAFE"]
IncidentStatus = Literal[
    "MONITORING",
    "DETECTED",
    "DIAGNOSED",
    "PLANNED",
    "VALIDATED",
    "AWAITING_APPROVAL",
    "EXECUTING",
    "CLOSED",
]


class StrictModel(BaseModel):
    """Rejects unknown fields so schema drift fails loudly at the boundary."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------
# Inbound: telemetry and event logs (simulator or Pi 5 rig, identical shape)
# --------------------------------------------------------------------------
class TelemetryChannels(StrictModel):
    battery_voltage: float
    battery_temp: float
    attitude_error: float
    comms_snr: float
    solar_current: float
    reaction_wheel_rpm: float


class TelemetryUpdate(StrictModel):
    type: Literal["TELEMETRY_UPDATE"] = "TELEMETRY_UPDATE"
    satellite_id: str
    timestamp: str
    channels: TelemetryChannels
    eclipse: bool


class EventLogEntry(StrictModel):
    type: Literal["EVENT_LOG"] = "EVENT_LOG"
    satellite_id: str
    timestamp: str
    kind: EventKind
    detail: str


# --------------------------------------------------------------------------
# ARGUS -> CASSANDRA
# --------------------------------------------------------------------------
class ArgusDetection(StrictModel):
    satellite_id: str
    anomaly_type: AnomalyType
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    severity: Severity
    channel_errors: dict[str, float]
    timestamp: str
    is_early_warning: bool = False


# --------------------------------------------------------------------------
# CASSANDRA -> HERMES
# --------------------------------------------------------------------------
class CausalLink(StrictModel):
    source: str
    relation: str
    target: str
    subsystem: Subsystem | None = None


class EventLogEvidence(StrictModel):
    """An event log entry that corroborates the graph-derived causal chain."""

    timestamp: str
    kind: EventKind
    detail: str
    matched_keyword: str


class SimilarIncident(StrictModel):
    incident_id: str
    anomaly_type: AnomalyType
    resolution: str
    similarity: Annotated[float, Field(ge=0.0, le=1.0)]


class RootCauseCandidate(StrictModel):
    """One ranked explanation, carrying the chain it was derived from.

    `confidence` is this candidate's share of the total score across all
    candidates, so the field means "how much of the available explanation this
    accounts for" and not "probability the fault is present". `score_terms`
    records every factor that produced it, which is what makes a diagnosis
    auditable rather than an opaque number.
    """

    root_cause: str
    description: str
    subsystem: Subsystem
    component: str
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    score: Annotated[float, Field(ge=0.0)]
    causal_chain: list[CausalLink]
    symptom: str
    channel: str
    hops: int
    recovery_hint: str
    event_log_evidence: list[EventLogEvidence] = Field(default_factory=list)
    score_terms: dict[str, float] = Field(default_factory=dict)


class CassandraDiagnosis(StrictModel):
    """CASSANDRA's full output for one detection."""

    satellite_id: str
    anomaly_type: AnomalyType
    timestamp: str
    candidates: list[RootCauseCandidate]
    causal_chain: list[CausalLink]
    event_log_evidence: list[EventLogEvidence]
    similar_incidents: list[SimilarIncident]
    root_cause_summary: str
    # False when nothing in the graph explains the detection. The pipeline must
    # stop rather than hand a fabricated cause to planning.
    diagnosed: bool
    graph_paths_considered: int


# --------------------------------------------------------------------------
# HERMES -> PROMETHEUS
# --------------------------------------------------------------------------
class RecoveryStep(StrictModel):
    step_id: str
    action: str
    target_subsystem: Subsystem
    expected_response: str


class RecoveryOption(StrictModel):
    option_id: str
    name: str
    steps: list[RecoveryStep]
    estimated_time: float
    risk_level: RiskLevel
    subsystems_affected: list[Subsystem]
    rationale: str = ""


class ConstraintViolation(StrictModel):
    constraint: str
    limit: float
    observed: float
    step_index: int


class ValidatedOption(StrictModel):
    option: RecoveryOption
    verdict: TwinVerdict
    violations: list[ConstraintViolation]
    margins: dict[str, float]
    twin_summary: str


# --------------------------------------------------------------------------
# ARES / CHRONICLE
# --------------------------------------------------------------------------
ExecutionStepName = Literal[
    "SEQUENCE_INIT",
    "UPLINK_TX",
    "CMD_ACK",
    "EXEC_MONITOR",
    "PARAM_NOMINAL",
    "INCIDENT_CLOSED",
]


class ExecutionRecord(StrictModel):
    step: ExecutionStepName
    status: Literal["RUNNING", "OK", "FAILED"]
    log: str
    timestamp: str


class ApprovalRecord(StrictModel):
    operator: str
    option_id: str
    timestamp: str


# --------------------------------------------------------------------------
# LangGraph shared state
# --------------------------------------------------------------------------
class VyomaState(TypedDict, total=False):
    satellite_id: str
    timestamp: str
    telemetry_window: list[dict[str, Any]]
    event_log_window: list[dict[str, Any]]

    anomaly_type: AnomalyType | None
    confidence: float
    severity: Severity | None
    channel_errors: dict[str, float]
    is_early_warning: bool

    causal_chain: list[dict[str, Any]]
    event_log_evidence: list[dict[str, Any]]
    similar_incidents: list[dict[str, Any]]
    root_cause_summary: str
    root_cause: str
    # The full ranked list, kept because HERMES is rebuilt from state across the
    # approval interrupt and needs the candidates, not just the leading chain.
    diagnosis_candidates: list[dict[str, Any]]

    recovery_options: list[dict[str, Any]]
    validated_options: list[dict[str, Any]]
    # The planner's recorded search, per option. Carried so the runbook and the
    # dashboard can show why a plan has the steps it has.
    plan_traces: list[dict[str, Any]]
    plan_reason: str
    definitive_fix: str | None
    shortfall: bool

    approved_option_id: str | None
    approval: dict[str, Any] | None
    # An operator declining is a recorded decision, distinct from an approval that
    # never arrived. Without the distinction the audit trail reads a deliberate no
    # as a malfunction.
    approval_declined: bool
    rejection_reason: str

    runbook: dict[str, Any] | None
    runbook_id: str | None
    execution_log: list[dict[str, Any]]
    commands_sent: list[str]
    telemetry_before: dict[str, float]
    telemetry_after: dict[str, float]
    limit_checks: dict[str, dict[str, Any]]
    execution_summary: str
    incident_status: IncidentStatus

    # Appended to by every stage, so a run that stopped early says which stage
    # stopped it. Annotated with a reducer because LangGraph merges node returns
    # rather than overwriting, and a plain list would lose earlier entries.
    stage_log: Annotated[list[str], operator.add]


# --------------------------------------------------------------------------
# Backend -> frontend WebSocket events
# --------------------------------------------------------------------------
WS_TELEMETRY_UPDATE = "TELEMETRY_UPDATE"
WS_EVENT_LOG = "EVENT_LOG"
WS_AGENT_STATUS = "AGENT_STATUS"
WS_EARLY_WARNING = "EARLY_WARNING"
WS_APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
WS_EXECUTION_STEP = "EXECUTION_STEP"
WS_INCIDENT_CLOSED = "INCIDENT_CLOSED"

AGENT_NAMES = ("ARGUS", "CASSANDRA", "HERMES", "PROMETHEUS", "ARES", "CHRONICLE")
AgentName = Literal["ARGUS", "CASSANDRA", "HERMES", "PROMETHEUS", "ARES", "CHRONICLE"]
AgentStatus = Literal["IDLE", "RUNNING", "DONE", "BLOCKED", "FAILED"]


class AgentStatusEvent(StrictModel):
    type: Literal["AGENT_STATUS"] = "AGENT_STATUS"
    agent: AgentName
    status: AgentStatus
    log: str


class EarlyWarningEvent(StrictModel):
    type: Literal["EARLY_WARNING"] = "EARLY_WARNING"
    channel: str
    eta_seconds: float


class ApprovalRequiredEvent(StrictModel):
    type: Literal["APPROVAL_REQUIRED"] = "APPROVAL_REQUIRED"
    options: list[ValidatedOption]
    runbook_id: str


class ExecutionStepEvent(StrictModel):
    type: Literal["EXECUTION_STEP"] = "EXECUTION_STEP"
    step: ExecutionStepName
    status: Literal["RUNNING", "OK", "FAILED"]
    log: str


class IncidentClosedEvent(StrictModel):
    type: Literal["INCIDENT_CLOSED"] = "INCIDENT_CLOSED"
    satellite_id: str
    resolution: str
    runbook_id: str
