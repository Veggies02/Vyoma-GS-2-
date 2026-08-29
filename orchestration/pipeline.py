"""The VYOMA pipeline: six agents, one graph, one human gate.

    graph = build_graph()
    state = run_until_approval(graph, incident)     # stops at the gate
    state = resume_after_approval(graph, thread, approval)

LangGraph holds the state and the interrupt. The stages are thin wrappers that call
the real agents - nothing is reimplemented here, so a change to how CASSANDRA ranks
causes or how PROMETHEUS integrates a twin shows up in the pipeline without this
file being touched.

The important structural property is where the graph stops. Execution is a separate
node behind ``interrupt_before``, so the run *ends* at the approval gate: the process
returns to its caller with the validated options and no commands sent. Resuming is a
second, explicit call carrying an approval record. That is stronger than a flag
checked inside an execute function, because there is no code path that reaches the
uplink without a caller having supplied approval to a separate invocation.

Every stage records its status, so a run that stops early says which stage stopped
it and why. A stage that cannot do its job sets ``incident_status`` and leaves the
downstream fields empty rather than substituting a default, which is what lets the
runbook distinguish "no root cause was found" from "diagnosis never ran".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import config
import schemas
from ares import agent as ares_agent
from ares import uplink as ares_uplink
from cassandra import agent as cassandra_agent
from cassandra.graph import CausalGraph
from chronicle import runbook as chronicle_runbook
from chronicle import store as chronicle_store
from hermes import agent as hermes_agent
from prometheus import agent as prometheus_agent
from prometheus.agent import SpacecraftState

APPROVAL_NODE = "await_approval"
EXECUTE_NODE = "execute"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class Incident:
    """Everything the pipeline needs to start, and nothing it should compute itself.

    The detection is supplied rather than produced here because ARGUS scores a
    telemetry window offline against the NASA arrays, while the twins and the
    simulator work in physical units. Keeping the seam explicit is more honest than
    a conversion layer that would imply the two share a scale.
    """

    detection: schemas.ArgusDetection
    state: SpacecraftState
    event_log: list[schemas.EventLogEntry] = field(default_factory=list)
    satellite_id: str = config.DEFAULT_SATELLITE_ID


@dataclass
class Dependencies:
    """Injected collaborators, so the graph can run against real or fake edges.

    ``graph`` is the only one that needs a service. ``uplink_factory`` builds a
    transport from the incident state at execution time rather than being handed a
    live transport up front, so nothing holding an open command path exists while
    the run is waiting for a human.
    """

    graph: CausalGraph
    uplink_factory: Callable[[SpacecraftState], ares_uplink.Uplink] = (
        lambda state: ares_uplink.SimulatedUplink(state=state)
    )
    runbook_db: Any = None
    clock: Callable[[], str] = _now


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage_detect(state: schemas.VyomaState, incident: Incident) -> dict[str, Any]:
    """Record the detection into pipeline state.

    ARGUS itself runs upstream; this stage is the boundary where its output enters
    the incident. It exists as a node so the timeline and the agent status feed have
    a detection event to show, rather than the pipeline appearing to begin at
    diagnosis.
    """
    detection = incident.detection
    return {
        "satellite_id": detection.satellite_id,
        "timestamp": detection.timestamp,
        "anomaly_type": detection.anomaly_type,
        "confidence": detection.confidence,
        "severity": detection.severity,
        "channel_errors": dict(detection.channel_errors),
        "is_early_warning": detection.is_early_warning,
        "event_log_window": [entry.model_dump() for entry in incident.event_log],
        "incident_status": "DETECTED",
        "stage_log": [f"ARGUS: {detection.anomaly_type} at {detection.confidence:.2f}"],
    }


def stage_diagnose(
    state: schemas.VyomaState, incident: Incident, deps: Dependencies
) -> dict[str, Any]:
    diagnosis = cassandra_agent.diagnose(incident.detection, incident.event_log, deps.graph)
    if not diagnosis.diagnosed:
        return {
            "root_cause_summary": diagnosis.root_cause_summary,
            "causal_chain": [],
            "event_log_evidence": [],
            "similar_incidents": [],
            "incident_status": "DETECTED",
            "stage_log": ["CASSANDRA: no causal path, refusing to name a root cause"],
        }
    leader = diagnosis.candidates[0]
    return {
        "root_cause_summary": diagnosis.root_cause_summary,
        "causal_chain": [link.model_dump() for link in diagnosis.causal_chain],
        "event_log_evidence": [item.model_dump() for item in diagnosis.event_log_evidence],
        "similar_incidents": [item.model_dump() for item in diagnosis.similar_incidents],
        "root_cause": leader.root_cause,
        "diagnosis_candidates": [c.model_dump() for c in diagnosis.candidates],
        "incident_status": "DIAGNOSED",
        "stage_log": [
            f"CASSANDRA: {leader.root_cause} at {leader.confidence:.1%} over "
            f"{leader.hops} hop(s)"
        ],
    }


def stage_plan(
    state: schemas.VyomaState, incident: Incident, deps: Dependencies
) -> dict[str, Any]:
    if not state.get("causal_chain"):
        return {
            "recovery_options": [],
            "stage_log": ["HERMES: skipped, nothing was diagnosed to plan against"],
        }

    diagnosis = _rebuild_diagnosis(state)
    plan_set = hermes_agent.plan(diagnosis, incident.state)
    if not plan_set.planned:
        return {
            "recovery_options": [],
            "plan_reason": plan_set.reason,
            "stage_log": [f"HERMES: no plan - {plan_set.reason}"],
        }

    return {
        "recovery_options": [plan.option.model_dump() for plan in plan_set.plans],
        "plan_traces": [
            {
                "option_id": plan.option.option_id,
                "posture": plan.posture.key,
                "objective_key": plan.objective_key,
                "objective_target": plan.objective_target,
                "objective_achieved": plan.objective_achieved,
                "objective_met": plan.objective_met,
                "trace": [
                    {
                        "iteration": entry.iteration,
                        "thought": entry.thought,
                        "tried": entry.tried,
                        "observation": entry.observation,
                        "accepted": entry.accepted,
                    }
                    for entry in plan.trace
                ],
                "dropped": [
                    {"action": action, "reason": reason} for action, reason in plan.dropped
                ],
            }
            for plan in plan_set.plans
        ],
        "definitive_fix": plan_set.plans[0].definitive_fix,
        "shortfall": plan_set.shortfall,
        "incident_status": "PLANNED",
        "stage_log": [
            f"HERMES: {len(plan_set.plans)} option(s) for {plan_set.root_cause}"
            + (" (containment only)" if plan_set.shortfall else "")
        ],
    }


def stage_validate(
    state: schemas.VyomaState, incident: Incident
) -> dict[str, Any]:
    options = [
        schemas.RecoveryOption.model_validate(item)
        for item in state.get("recovery_options") or []
    ]
    if not options:
        return {
            "validated_options": [],
            "stage_log": ["PROMETHEUS: nothing to validate"],
        }

    results = prometheus_agent.validate_options(options, incident.state)
    validated = [result.to_schema().model_dump() for result in results]
    safe = [item for item in validated if item["verdict"] == "TWIN_OK"]

    return {
        # Every option is recorded, safe or not: the rejected ones are the evidence
        # that the gate discriminates, and CHRONICLE reports them.
        "validated_options": validated,
        "incident_status": "AWAITING_APPROVAL" if safe else "VALIDATED",
        "stage_log": [
            f"PROMETHEUS: {len(safe)}/{len(validated)} option(s) passed the twin"
        ],
    }


def stage_await_approval(state: schemas.VyomaState) -> dict[str, Any]:
    """The gate. Deliberately does no work.

    The graph is interrupted *before* the execute node, so this node is where a run
    ends when there is something to approve. It records what the operator is being
    asked, which is what the approval event on the WebSocket carries.
    """
    safe = [
        item
        for item in state.get("validated_options") or []
        if item.get("verdict") == "TWIN_OK"
    ]
    if not safe:
        return {
            "incident_status": "VALIDATED",
            "stage_log": [
                "APPROVAL: nothing to approve; every option was rejected by the twin"
            ],
        }
    return {
        "incident_status": "AWAITING_APPROVAL",
        "stage_log": [
            "APPROVAL: awaiting operator decision on "
            + ", ".join(item["option"]["option_id"] for item in safe)
        ],
    }


def stage_execute(
    state: schemas.VyomaState, incident: Incident, deps: Dependencies
) -> dict[str, Any]:
    """Uplink the approved option. Reached only after a resume carrying approval."""
    if state.get("approval_declined"):
        # An operator saying no is a decision, not a fault. Reporting it as a
        # refusal would read like a malfunction in the audit trail.
        return {
            "incident_status": "VALIDATED",
            "execution_log": [],
            "execution_summary": (
                "Not executed: the operator declined every validated option "
                f"({state.get('rejection_reason') or 'no reason recorded'})."
            ),
            "stage_log": ["ARES: not invoked, operator declined all options"],
        }

    approval_data = state.get("approval")
    if not approval_data:
        return {
            "incident_status": "AWAITING_APPROVAL",
            "execution_log": [],
            "stage_log": ["ARES: refused, no approval record in state"],
        }

    approval = schemas.ApprovalRecord.model_validate(approval_data)
    validated = [
        schemas.ValidatedOption.model_validate(item)
        for item in state.get("validated_options") or []
    ]
    transport = deps.uplink_factory(incident.state)

    try:
        report = ares_agent.execute(
            state.get("approved_option_id"),
            approval,
            validated,
            transport,
            clock=deps.clock,
        )
    except ares_agent.ExecutionRefused as exc:
        return {
            "incident_status": "AWAITING_APPROVAL",
            "execution_log": [],
            "execution_summary": f"Execution refused: {exc}",
            "stage_log": [f"ARES: refused - {exc}"],
        }

    return {
        "execution_log": [record.model_dump() for record in report.records],
        "commands_sent": report.commands_sent,
        "telemetry_before": report.telemetry_before,
        "telemetry_after": report.telemetry_after,
        "limit_checks": report.limit_checks,
        "execution_summary": report.summary,
        "incident_status": "CLOSED" if report.succeeded else "EXECUTING",
        "stage_log": [
            f"ARES: {'closed' if report.succeeded else 'did not close'} after "
            f"{len(report.commands_sent)} command(s)"
        ],
    }


def stage_document(state: schemas.VyomaState, deps: Dependencies) -> dict[str, Any]:
    """Write the runbook. Runs on every path, including the ones that failed.

    A record is most valuable for the incidents that did not go cleanly, so this
    node is not conditional on success.
    """
    book = chronicle_runbook.build(dict(state), generated_at=deps.clock())
    chronicle_store.save(book, deps.runbook_db)
    return {
        "runbook": book.as_dict(),
        "runbook_id": book.runbook_id,
        "stage_log": [
            f"CHRONICLE: {book.runbook_id} written with "
            f"{len(book.residual_actions)} residual action(s)"
        ],
    }


def _rebuild_diagnosis(state: schemas.VyomaState) -> schemas.CassandraDiagnosis:
    """Reconstruct the diagnosis object HERMES expects from pipeline state.

    The state dict is the single source of truth between nodes, so the alternative
    would be carrying live agent objects across the interrupt - which cannot be
    serialised into a checkpoint and would not survive a restart while a human is
    deciding.
    """
    candidates = [
        schemas.RootCauseCandidate.model_validate(item)
        for item in state.get("diagnosis_candidates") or []
    ]
    return schemas.CassandraDiagnosis(
        satellite_id=state.get("satellite_id", config.DEFAULT_SATELLITE_ID),
        anomaly_type=state.get("anomaly_type"),  # type: ignore[arg-type]
        timestamp=state.get("timestamp", ""),
        candidates=candidates,
        causal_chain=[
            schemas.CausalLink.model_validate(link)
            for link in state.get("causal_chain") or []
        ],
        event_log_evidence=[
            schemas.EventLogEvidence.model_validate(item)
            for item in state.get("event_log_evidence") or []
        ],
        similar_incidents=[
            schemas.SimilarIncident.model_validate(item)
            for item in state.get("similar_incidents") or []
        ],
        root_cause_summary=state.get("root_cause_summary", ""),
        diagnosed=bool(candidates),
        graph_paths_considered=0,
    )
