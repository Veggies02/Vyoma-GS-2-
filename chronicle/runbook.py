"""CHRONICLE: assemble the incident record, in an ECSS-shaped runbook.

    runbook = build(state)          # -> Runbook
    markdown = render_markdown(runbook)
    path = write_pdf(runbook, path)

The structure follows the sectioning convention of an ECSS-style anomaly report -
identification, description, analysis, actions taken, verification, lessons - because
an operator or reviewer already knows where to look in that layout, and inventing a
new one would cost them time they do not have during an anomaly.

Every field is copied from what the pipeline actually recorded. Nothing here
recomputes a verdict, re-ranks a cause or fills a gap with a plausible sentence: if
a stage did not run, its section says so. A runbook that reads well but describes a
slightly different incident than the one that happened is worse than a terse one,
because it is the artefact someone will trust six months later when nobody
remembers the event.

Two things are deliberately preserved that a summary would drop. The options that
were rejected are kept with the constraint each breached, so the record shows what
was considered rather than only what was done. And where execution acknowledged
every command but left the spacecraft out of limits, the runbook says the incident
did not close.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config

SCHEMA_VERSION = "1.0"


@dataclass
class Runbook:
    runbook_id: str
    satellite_id: str
    generated_at: str
    incident_status: str
    anomaly_type: str | None
    severity: str | None
    detection: dict[str, Any] = field(default_factory=dict)
    diagnosis: dict[str, Any] = field(default_factory=dict)
    options_considered: list[dict[str, Any]] = field(default_factory=list)
    options_rejected: list[dict[str, Any]] = field(default_factory=list)
    approval: dict[str, Any] | None = None
    execution: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    residual_actions: list[str] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "runbook_id": self.runbook_id,
            "satellite_id": self.satellite_id,
            "generated_at": self.generated_at,
            "incident_status": self.incident_status,
            "anomaly_type": self.anomaly_type,
            "severity": self.severity,
            "detection": self.detection,
            "diagnosis": self.diagnosis,
            "options_considered": self.options_considered,
            "options_rejected": self.options_rejected,
            "approval": self.approval,
            "execution": self.execution,
            "verification": self.verification,
            "residual_actions": self.residual_actions,
            "timeline": self.timeline,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def make_runbook_id(
    satellite_id: str,
    timestamp: str,
    anomaly_type: str | None,
    channel_errors: dict[str, float] | None = None,
    outcome: str = "",
) -> str:
    """A stable identifier derived from the incident, not a counter.

    Derived rather than sequential so that the same incident produces the same id
    on a re-run, and so two operators discussing "the runbook" cannot be talking
    about different documents.

    Two things beyond the obvious are in the digest, each because leaving it out
    caused a real collision and the store is keyed on this id, so a collision means
    one record silently overwrites another.

    The channel errors, because satellite, time and anomaly type are not enough to
    tell two incidents apart: a thermal event and a power deficit reported at the
    same instant on the same spacecraft collided on one id. What actually
    distinguishes them is which channels fired.

    The outcome, because the same detection resolved two different ways is two
    different events. An operator declining and an operator approving are not one
    incident recorded twice, and the archive has to be able to hold both. Re-running
    an incident to the *same* outcome still lands on the same id, which is the
    idempotency this is for.
    """
    fingerprint = "|".join(
        f"{channel}={value:.4f}" for channel, value in sorted((channel_errors or {}).items())
    )
    digest = hashlib.sha256(
        (
            f"{satellite_id}|{timestamp}|{anomaly_type or 'UNDIAGNOSED'}"
            f"|{fingerprint}|{outcome}"
        ).encode("utf-8")
    ).hexdigest()[:8]
    date = timestamp[:10].replace("-", "") if timestamp else "00000000"
    return f"RB-{date}-{digest.upper()}"


def outcome_token(state: dict[str, Any]) -> str:
    """How the incident resolved, in the few characters the id needs.

    Only the operator's decision and what was actually sent, because those are what
    make one record a different event from another. Deliberately not the post-
    execution telemetry: an id that moved with the last decimal place of a
    temperature would change on every re-run and defeat the point.
    """
    if state.get("approval_declined"):
        return "DECLINED"
    approval = state.get("approval")
    option_id = getattr(approval, "option_id", None) if approval else None
    commands = state.get("commands_sent") or []
    if option_id:
        return f"APPROVED:{option_id}:{','.join(commands)}"
    return "NO_DECISION"


def build(state: dict[str, Any], generated_at: str | None = None) -> Runbook:
    """Assemble a runbook from the pipeline state.

    Takes the LangGraph state dict rather than the individual agent objects so
    that the runbook can be produced for a partial incident: an anomaly that was
    detected and diagnosed but never approved still has a record worth keeping,
    and that is the case where a component-by-component signature would force a
    caller to invent placeholder objects.
    """
    satellite_id = state.get("satellite_id", config.DEFAULT_SATELLITE_ID)
    timestamp = state.get("timestamp", "")
    anomaly_type = state.get("anomaly_type")

    runbook = Runbook(
        runbook_id=state.get("runbook_id")
        or make_runbook_id(
            satellite_id,
            timestamp,
            anomaly_type,
            state.get("channel_errors"),
            outcome_token(state),
        ),
        satellite_id=satellite_id,
        generated_at=generated_at or _now(),
        incident_status=state.get("incident_status", "MONITORING"),
        anomaly_type=anomaly_type,
        severity=state.get("severity"),
    )

    runbook.detection = {
        "detected": anomaly_type is not None,
        "timestamp": timestamp,
        "confidence": state.get("confidence", 0.0),
        "channel_errors": state.get("channel_errors", {}),
        "is_early_warning": state.get("is_early_warning", False),
        "detector": "ARGUS LSTM forecaster with nonparametric dynamic thresholding",
    }

    causal_chain = state.get("causal_chain") or []
    runbook.diagnosis = {
        "diagnosed": bool(causal_chain),
        "root_cause_summary": state.get("root_cause_summary", ""),
        "causal_chain": causal_chain,
        "event_log_evidence": state.get("event_log_evidence") or [],
        "similar_incidents": state.get("similar_incidents") or [],
        "chain_readable": _readable_chain(causal_chain),
    }

    validated = state.get("validated_options") or []
    runbook.options_considered = [
        _option_summary(item) for item in validated if item.get("verdict") == "TWIN_OK"
    ]
    runbook.options_rejected = [
        _option_summary(item) for item in validated if item.get("verdict") != "TWIN_OK"
    ]

    runbook.approval = state.get("approval")

    execution_log = state.get("execution_log") or []
    runbook.execution = {
        "executed": bool(execution_log),
        "approved_option_id": state.get("approved_option_id"),
        "records": execution_log,
        "commands_sent": state.get("commands_sent") or [],
        "summary": state.get("execution_summary", ""),
    }

    runbook.verification = {
        "telemetry_before": state.get("telemetry_before") or {},
        "telemetry_after": state.get("telemetry_after") or {},
        "limit_checks": state.get("limit_checks") or {},
        "closed": state.get("incident_status") == "CLOSED",
    }

    runbook.residual_actions = _residual_actions(state)
    runbook.timeline = _timeline(state)
    return runbook


def _readable_chain(causal_chain: list[dict[str, Any]]) -> str:
    if not causal_chain:
        return ""
    steps = [link["source"] for link in causal_chain]
    steps.append(causal_chain[-1]["target"])
    return " -> ".join(steps)


def _option_summary(item: dict[str, Any]) -> dict[str, Any]:
    option = item.get("option", {})
    return {
        "option_id": option.get("option_id"),
        "name": option.get("name"),
        "steps": [step.get("action") for step in option.get("steps", [])],
        "risk_level": option.get("risk_level"),
        "estimated_time": option.get("estimated_time"),
        "subsystems_affected": option.get("subsystems_affected", []),
        "rationale": option.get("rationale", ""),
        "verdict": item.get("verdict"),
        "twin_summary": item.get("twin_summary", ""),
        "violations": item.get("violations", []),
        "margins": item.get("margins", {}),
    }


def _residual_actions(state: dict[str, Any]) -> list[str]:
    """What still needs doing after the pipeline finished.

    This is the section a reviewer reads first the next time the same fault
    appears, so it must be assembled from evidence rather than left empty:
    anything the command set could not fix, and any limit still breached.
    """
    residual: list[str] = []

    gap = state.get("definitive_fix")
    if gap:
        residual.append(f"Definitive repair outside the command set: {gap}")

    if state.get("shortfall"):
        residual.append(
            "The executed plan was containment only and did not meet its recovery "
            "objective; the underlying fault is unresolved."
        )

    for name, check in (state.get("limit_checks") or {}).items():
        if not check.get("within", True):
            residual.append(
                f"{name} remains outside limits at {check.get('observed')} against "
                f"limit {check.get('limit')}; the incident is not closed."
            )

    if state.get("anomaly_type") and not (state.get("causal_chain") or []):
        residual.append(
            "Anomaly was detected but not diagnosed; extend cassandra/ontology.py "
            "before this fault type can be planned against."
        )
    if state.get("approval_declined"):
        reason = state.get("rejection_reason") or "no reason recorded"
        residual.append(
            f"The operator declined every validated option ({reason}). The fault is "
            "unaddressed and the incident needs revisiting."
        )
    elif not state.get("approval") and state.get("validated_options"):
        safe = [
            item
            for item in state["validated_options"]
            if item.get("verdict") == "TWIN_OK"
        ]
        if safe:
            residual.append(
                "Validated options were never approved, so nothing was executed."
            )
        else:
            residual.append(
                "Every option was rejected by the digital twin, so there was nothing "
                "an operator could approve. No safe recovery exists from this state "
                "with the available command set."
            )

    return residual


def _timeline(state: dict[str, Any]) -> list[dict[str, Any]]:
    """One ordered list of what happened, for the narrative section."""
    entries: list[dict[str, Any]] = []
    if state.get("timestamp"):
        entries.append(
            {
                "stage": "DETECTED",
                "timestamp": state["timestamp"],
                "detail": (
                    f"ARGUS reported {state.get('anomaly_type')} at confidence "
                    f"{state.get('confidence', 0.0):.2f}"
                ),
            }
        )
    if state.get("root_cause_summary"):
        entries.append(
            {
                "stage": "DIAGNOSED",
                "timestamp": state.get("timestamp", ""),
                "detail": state["root_cause_summary"],
            }
        )
    validated = state.get("validated_options") or []
    if validated:
        safe = sum(1 for item in validated if item.get("verdict") == "TWIN_OK")
        entries.append(
            {
                "stage": "VALIDATED",
                "timestamp": state.get("timestamp", ""),
                "detail": (
                    f"PROMETHEUS validated {len(validated)} option(s); {safe} passed, "
                    f"{len(validated) - safe} rejected"
                ),
            }
        )
    approval = state.get("approval")
    if approval:
        entries.append(
            {
                "stage": "APPROVED",
                "timestamp": approval.get("timestamp", ""),
                "detail": (
                    f"{approval.get('operator')} approved {approval.get('option_id')}"
                ),
            }
        )
    for record in state.get("execution_log") or []:
        entries.append(
            {
                "stage": record.get("step", ""),
                "timestamp": record.get("timestamp", ""),
                "detail": f"[{record.get('status')}] {record.get('log', '')}",
            }
        )
    return entries


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render_markdown(runbook: Runbook) -> str:
    """The runbook as markdown. The PDF is rendered from the same content."""
    lines: list[str] = []
    add = lines.append

    add(f"# Anomaly Runbook {runbook.runbook_id}")
    add("")
    add(f"**Spacecraft** {runbook.satellite_id}  ")
    add(f"**Generated** {runbook.generated_at}  ")
    add(f"**Status** {runbook.incident_status}  ")
    add(f"**Anomaly** {runbook.anomaly_type or 'not classified'}")
    add("")

    add("## 1. Identification")
    add("")
    add(f"- Runbook: `{runbook.runbook_id}`")
    add(f"- Anomaly type: {runbook.anomaly_type or 'not classified'}")
    add(f"- Severity: {runbook.severity or 'not assigned'}")
    add(f"- Detected at: {runbook.detection.get('timestamp') or 'unknown'}")
    add(f"- Detector confidence: {runbook.detection.get('confidence', 0.0):.2f}")
    add("")

    add("## 2. Description")
    add("")
    if runbook.detection.get("detected"):
        errors = runbook.detection.get("channel_errors", {})
        add(f"Detected by {runbook.detection.get('detector')}.")
        add("")
        if errors:
            add("| Channel | Normalised error |")
            add("|---|---|")
            for channel, value in sorted(errors.items(), key=lambda kv: -kv[1]):
                add(f"| {channel} | {value:.3f} |")
            add("")
        if runbook.detection.get("is_early_warning"):
            add("Reported as an early warning ahead of a hard limit breach.")
            add("")
    else:
        add("No anomaly was classified for this record.")
        add("")

    add("## 3. Analysis")
    add("")
    if runbook.diagnosis.get("diagnosed"):
        add(runbook.diagnosis.get("root_cause_summary", ""))
        add("")
        add(f"Causal chain: `{runbook.diagnosis.get('chain_readable')}`")
        add("")
        evidence = runbook.diagnosis.get("event_log_evidence") or []
        if evidence:
            add("Corroborating event log entries:")
            add("")
            for item in evidence:
                add(
                    f"- `{item.get('timestamp')}` {item.get('kind')}: "
                    f"{item.get('detail')} (matched `{item.get('matched_keyword')}`)"
                )
            add("")
        precedents = runbook.diagnosis.get("similar_incidents") or []
        if precedents:
            add("Precedents:")
            add("")
            for item in precedents:
                add(
                    f"- {item.get('incident_id')} (similarity "
                    f"{item.get('similarity', 0.0):.2f}): {item.get('resolution')}"
                )
            add("")
    else:
        add(
            "No causal path in the graph explained this detection, so no root cause "
            "was named. This is a deliberate refusal rather than a gap in the record."
        )
        add("")

    add("## 4. Options considered")
    add("")
    if runbook.options_considered or runbook.options_rejected:
        add("| Option | Steps | Risk | Twin verdict |")
        add("|---|---|---|---|")
        for option in runbook.options_considered + runbook.options_rejected:
            steps = " → ".join(option.get("steps") or []) or "(none)"
            add(
                f"| {option.get('option_id')} | {steps} | {option.get('risk_level')} "
                f"| {option.get('verdict')} |"
            )
        add("")
        if runbook.options_rejected:
            add("Rejected by the digital twin:")
            add("")
            for option in runbook.options_rejected:
                add(f"- **{option.get('option_id')}**: {option.get('twin_summary')}")
            add("")
    else:
        add("No recovery options were produced.")
        add("")

    add("## 5. Actions taken")
    add("")
    if runbook.approval:
        add(
            f"Approved by **{runbook.approval.get('operator')}** at "
            f"{runbook.approval.get('timestamp')}: "
            f"`{runbook.approval.get('option_id')}`."
        )
        add("")
    else:
        add("No approval was recorded, so no commands were sent.")
        add("")

    if runbook.execution.get("executed"):
        add("| Step | Status | Log |")
        add("|---|---|---|")
        for record in runbook.execution.get("records", []):
            add(
                f"| {record.get('step')} | {record.get('status')} | "
                f"{record.get('log', '').replace('|', '/')} |"
            )
        add("")
        if runbook.execution.get("summary"):
            add(runbook.execution["summary"])
            add("")

    add("## 6. Verification")
    add("")
    checks = runbook.verification.get("limit_checks") or {}
    if checks:
        add("| Parameter | Observed | Limit | Within limits |")
        add("|---|---|---|---|")
        for name, check in checks.items():
            add(
                f"| {name} | {check.get('observed')} | {check.get('limit')} | "
                f"{'yes' if check.get('within') else 'NO'} |"
            )
        add("")
    before = runbook.verification.get("telemetry_before") or {}
    after = runbook.verification.get("telemetry_after") or {}
    if before and after:
        add("| Channel | Before | After |")
        add("|---|---|---|")
        for channel in sorted(set(before) | set(after)):
            add(f"| {channel} | {before.get(channel, '-')} | {after.get(channel, '-')} |")
        add("")
    add(
        f"Incident {'closed' if runbook.verification.get('closed') else 'NOT closed'}."
    )
    add("")

    add("## 7. Residual actions")
    add("")
    if runbook.residual_actions:
        for item in runbook.residual_actions:
            add(f"- {item}")
    else:
        add("- None. The fault was diagnosed, the plan validated, executed and confirmed.")
    add("")

    add("## 8. Timeline")
    add("")
    add("| Stage | Time | Detail |")
    add("|---|---|---|")
    for entry in runbook.timeline:
        add(
            f"| {entry.get('stage')} | {entry.get('timestamp')} | "
            f"{entry.get('detail', '').replace('|', '/')} |"
        )
    add("")

    return "\n".join(lines)


def write_json(runbook: Runbook, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(runbook.as_dict(), indent=2), encoding="utf-8")
    return path


def write_markdown(runbook: Runbook, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(runbook), encoding="utf-8")
    return path


def write_pdf(runbook: Runbook, path: Path) -> Path:
    """Render the runbook to a structured PDF report."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.colors import HexColor

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50,
        title=f"VYOMA Anomaly Runbook {runbook.runbook_id}",
    )
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'VyomaTitle', parent=styles['Heading1'], fontSize=24, spaceAfter=20, textColor=HexColor("#1e3a8a")
    )
    h2 = ParagraphStyle('Heading2Custom', parent=styles['Heading2'], spaceBefore=15, spaceAfter=10, textColor=HexColor("#334155"))
    body = ParagraphStyle('BodyCustom', parent=styles['Normal'], fontSize=10, spaceAfter=8, leading=14)
    mono = ParagraphStyle('MonoCustom', parent=styles['Code'], fontSize=9, spaceAfter=8, leading=12, textColor=HexColor("#475569"))

    story = []
    
    # Title
    story.append(Paragraph("VYOMA INCIDENT REPORT", title_style))
    story.append(Paragraph(f"<b>Runbook ID:</b> {runbook.runbook_id} | <b>Spacecraft:</b> {runbook.satellite_id} | <b>Generated:</b> {runbook.generated_at}", body))
    story.append(Paragraph(f"<b>Status:</b> {runbook.incident_status} | <b>Severity:</b> {runbook.severity or 'unassigned'}", body))
    story.append(Spacer(1, 20))

    # 1. Anomaly Details
    story.append(Paragraph("1. Anomaly Details", h2))
    if runbook.detection.get("detected"):
        story.append(Paragraph(f"At <b>{runbook.detection.get('timestamp')}</b>, the VYOMA system detected a <b>{runbook.anomaly_type}</b> anomaly.", body))
        story.append(Paragraph(f"This was detected by the {runbook.detection.get('detector')} with a confidence of {runbook.detection.get('confidence', 0.0):.2f}.", body))
    else:
        story.append(Paragraph("No anomaly was formally classified for this record.", body))

    # 2. Diagnosis
    story.append(Paragraph("2. Diagnosis & Root Cause", h2))
    if runbook.diagnosis.get("diagnosed"):
        story.append(Paragraph(f"<b>Root Cause:</b> {runbook.diagnosis.get('root_cause_summary')}", body))
        story.append(Paragraph(f"<b>Causal Chain:</b> {runbook.diagnosis.get('chain_readable')}", mono))
    else:
        story.append(Paragraph("No root cause was diagnosed. The system could not trace the anomaly back to a known fault.", body))

    # 3. Recovery Execution
    story.append(Paragraph("3. Recovery Actions Taken", h2))
    if runbook.execution.get("executed"):
        story.append(Paragraph(runbook.execution.get("summary", "Commands were executed on the spacecraft."), body))
        cmds = runbook.execution.get("commands_sent") or []
        if cmds:
            story.append(Paragraph(f"<b>Commands Sent:</b> {', '.join(cmds)}", mono))
    else:
        story.append(Paragraph("No recovery commands were executed on the spacecraft.", body))

    # 4. Approval Record
    story.append(Paragraph("4. Approval Record", h2))
    if runbook.approval:
        story.append(Paragraph(f"The recovery plan (Option <b>{runbook.approval.get('option_id')}</b>) was explicitly approved by operator <b>{runbook.approval.get('operator')}</b> at {runbook.approval.get('timestamp')}.", body))
    elif runbook.options_considered or runbook.options_rejected:
        story.append(Paragraph("A recovery plan was formulated but it was never approved. No commands were sent.", body))
    else:
        story.append(Paragraph("No recovery options were available for approval.", body))

    # 5. Outcome & Verification
    story.append(Paragraph("5. Outcome & Status", h2))
    closed = runbook.verification.get("closed")
    story.append(Paragraph(f"<b>Incident Closed:</b> {'Yes' if closed else 'No'}", body))
    
    if runbook.residual_actions:
        story.append(Paragraph("<b>Residual Actions Required:</b>", body))
        for item in runbook.residual_actions:
            story.append(Paragraph(f"• {item}", body))
    else:
        story.append(Paragraph("No residual actions required. The fault was successfully resolved and spacecraft parameters are within limits.", body))

    doc.build(story)
    return path
