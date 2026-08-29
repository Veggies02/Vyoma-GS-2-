// Mirrors schemas.py. Kept hand-written rather than generated so that a change to
// the Python contract shows up here as a type error during review, instead of being
// silently absorbed by a regenerated file nobody reads.

export type AgentName =
  | "ARGUS"
  | "CASSANDRA"
  | "HERMES"
  | "PROMETHEUS"
  | "ARES"
  | "CHRONICLE";

export type AgentStatus = "IDLE" | "RUNNING" | "DONE" | "BLOCKED" | "FAILED";
export type RiskLevel = "LOW" | "MEDIUM" | "HIGH";
export type TwinVerdict = "TWIN_OK" | "UNSAFE";

export interface TelemetryChannels {
  battery_voltage: number;
  battery_temp: number;
  attitude_error: number;
  comms_snr: number;
  solar_current: number;
  reaction_wheel_rpm: number;
}

export interface TelemetryUpdate {
  type: "TELEMETRY_UPDATE";
  satellite_id: string;
  timestamp: string;
  channels: TelemetryChannels;
  eclipse: boolean;
}

export interface EventLogEntry {
  type: "EVENT_LOG";
  satellite_id: string;
  timestamp: string;
  kind: "CMD_SENT" | "CMD_ACK" | "CMD_FAILED" | "MODE_CHANGE";
  detail: string;
}

export interface AgentStatusEvent {
  type: "AGENT_STATUS";
  agent: AgentName;
  status: AgentStatus;
  log: string;
}

export interface EarlyWarningEvent {
  type: "EARLY_WARNING";
  channel: string;
  eta_seconds: number;
}

export interface RecoveryStep {
  step_id: string;
  action: string;
  target_subsystem: string;
  expected_response: string;
}

export interface RecoveryOption {
  option_id: string;
  name: string;
  steps: RecoveryStep[];
  estimated_time: number;
  risk_level: RiskLevel;
  subsystems_affected: string[];
  rationale: string;
}

export interface ConstraintViolation {
  constraint: string;
  limit: number;
  observed: number;
  step_index: number;
}

export interface ValidatedOption {
  option: RecoveryOption;
  verdict: TwinVerdict;
  violations: ConstraintViolation[];
  margins: Record<string, number>;
  twin_summary: string;
}

export interface ApprovalRequiredEvent {
  type: "APPROVAL_REQUIRED";
  options: ValidatedOption[];
  runbook_id: string;
}

export interface ExecutionStepEvent {
  type: "EXECUTION_STEP";
  step: string;
  status: "RUNNING" | "OK" | "FAILED";
  log: string;
}

export interface IncidentClosedEvent {
  type: "INCIDENT_CLOSED";
  satellite_id: string;
  resolution: string;
  runbook_id: string;
}

export type WsMessage =
  | TelemetryUpdate
  | EventLogEntry
  | AgentStatusEvent
  | EarlyWarningEvent
  | ApprovalRequiredEvent
  | ExecutionStepEvent
  | IncidentClosedEvent;

export interface CausalLink {
  source: string;
  relation: string;
  target: string;
  subsystem: string | null;
}

export interface EventLogEvidence {
  timestamp: string;
  kind: string;
  detail: string;
  matched_keyword: string;
}

export interface SimilarIncident {
  incident_id: string;
  anomaly_type: string;
  resolution: string;
  similarity: number;
}

export interface ExecutionRecord {
  step: string;
  status: string;
  log: string;
  timestamp: string;
}

export interface LimitCheck {
  observed: number;
  limit: number;
  within: boolean;
}

export interface TraceEntry {
  iteration: number;
  thought: string;
  tried: string;
  observation: string;
  accepted: boolean;
}

export interface PlanTrace {
  option_id: string;
  posture: string;
  objective_key: string;
  objective_target: number;
  objective_achieved: number;
  objective_met: boolean;
  trace: TraceEntry[];
  dropped: { action: string; reason: string }[];
}

export interface MissionState {
  timestamp: string;
  satellite_id: string;
  incident_status: string;
  thread_id: string | null;
  telemetry: TelemetryUpdate | null;
  eclipse: boolean;
  active_fault: string | null;
  agents: { agent: AgentName; status: AgentStatus }[];
  detection: {
    anomaly_type: string | null;
    confidence: number | null;
    severity: string | null;
    channel_errors: Record<string, number>;
    is_early_warning: boolean;
  };
  diagnosis: {
    root_cause_summary: string;
    causal_chain: CausalLink[];
    event_log_evidence: EventLogEvidence[];
    similar_incidents: SimilarIncident[];
  };
  validated_options: ValidatedOption[];
  plan_traces: PlanTrace[];
  awaiting_approval: boolean;
  execution_log: ExecutionRecord[];
  commands_sent: string[];
  limit_checks: Record<string, LimitCheck>;
  execution_summary: string;
  runbook_id: string | null;
  stage_log: string[];
}

export interface Health {
  status: string;
  neo4j: string;
  diagnosis_available: boolean;
  telemetry_running: boolean;
  ticks: number;
  runbooks_stored: number;
  connected_dashboards: number;
}

export interface Fault {
  key: string;
  label: string;
  detail: string;
}

export interface RunbookRow {
  runbook_id: string;
  satellite_id: string;
  generated_at: string;
  incident_status: string;
  anomaly_type: string | null;
  severity: string | null;
  root_cause: string;
  closed: number;
}
