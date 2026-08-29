"""Compile the VYOMA pipeline into a LangGraph state machine with a human gate.

    runner = PipelineRunner(dependencies)
    result = runner.start(incident)          # runs up to the approval gate
    result = runner.approve(result.thread_id, operator="...", option_id="...")

Two things about the shape are deliberate.

The graph is compiled with ``interrupt_before=[EXECUTE_NODE]``, so ``start`` returns
when the approval node has run and the next node would command the spacecraft. The
run is checkpointed at that point and the process can exit; approval is a separate
invocation against the saved thread. No caller can reach the uplink by passing a
different argument to ``start``.

The stages are closures over the incident rather than reading it from state. The
detection and the spacecraft state are inputs to the run, not products of it, and
keeping them out of the checkpoint means the state stays JSON-serialisable - a
``SpacecraftState`` dataclass in the channel would break the checkpointer the moment
a run needed to survive a restart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

import schemas
from orchestration import pipeline
from orchestration.pipeline import Dependencies, Incident


@dataclass
class RunResult:
    """What a caller needs after a run stops, without reaching into the graph."""

    thread_id: str
    state: dict[str, Any]

    @property
    def status(self) -> str:
        return self.state.get("incident_status", "MONITORING")

    @property
    def awaiting_approval(self) -> bool:
        return self.status == "AWAITING_APPROVAL"

    @property
    def safe_options(self) -> list[dict[str, Any]]:
        return [
            item
            for item in self.state.get("validated_options") or []
            if item.get("verdict") == "TWIN_OK"
        ]

    @property
    def runbook_id(self) -> str | None:
        return self.state.get("runbook_id")

    @property
    def stage_log(self) -> list[str]:
        return self.state.get("stage_log") or []


def build_graph(incident: Incident, deps: Dependencies, checkpointer: Any | None = None):
    """Compile the graph for one incident.

    Compiled per incident because the stages close over it. That is a deliberate
    trade: a single long-lived graph would need the spacecraft state inside the
    checkpoint, and a dataclass there would not serialise.
    """
    builder = StateGraph(schemas.VyomaState)

    builder.add_node("detect", lambda state: pipeline.stage_detect(state, incident))
    builder.add_node(
        "diagnose", lambda state: pipeline.stage_diagnose(state, incident, deps)
    )
    builder.add_node("plan", lambda state: pipeline.stage_plan(state, incident, deps))
    builder.add_node("validate", lambda state: pipeline.stage_validate(state, incident))
    builder.add_node(pipeline.APPROVAL_NODE, pipeline.stage_await_approval)
    builder.add_node(
        pipeline.EXECUTE_NODE, lambda state: pipeline.stage_execute(state, incident, deps)
    )
    builder.add_node("document", lambda state: pipeline.stage_document(state, deps))

    builder.add_edge(START, "detect")
    builder.add_edge("detect", "diagnose")
    builder.add_edge("diagnose", "plan")
    builder.add_edge("plan", "validate")
    builder.add_edge("validate", pipeline.APPROVAL_NODE)

    # From the gate there are two ways forward: on to execution when there is
    # something approvable, or straight to the record when there is not. Routing it
    # rather than always passing through execution keeps the interrupt meaningful -
    # a run with nothing to approve should finish, not sit waiting for consent that
    # cannot be given.
    builder.add_conditional_edges(
        pipeline.APPROVAL_NODE,
        _route_from_approval,
        {pipeline.EXECUTE_NODE: pipeline.EXECUTE_NODE, "document": "document"},
    )
    builder.add_edge(pipeline.EXECUTE_NODE, "document")
    builder.add_edge("document", END)

    return builder.compile(
        checkpointer=checkpointer or InMemorySaver(),
        interrupt_before=[pipeline.EXECUTE_NODE],
    )


def _route_from_approval(state: schemas.VyomaState) -> str:
    safe = [
        item
        for item in state.get("validated_options") or []
        if item.get("verdict") == "TWIN_OK"
    ]
    return pipeline.EXECUTE_NODE if safe else "document"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class PipelineRunner:
    """Owns the compiled graphs and the checkpointer across an approval pause."""

    deps: Dependencies
    checkpointer: Any = field(default_factory=InMemorySaver)
    _graphs: dict[str, Any] = field(default_factory=dict)
    _incidents: dict[str, Incident] = field(default_factory=dict)

    def start(self, incident: Incident, thread_id: str | None = None) -> RunResult:
        """Run detection through validation and stop at the approval gate."""
        thread = thread_id or f"{incident.satellite_id}-{incident.detection.timestamp}"
        graph = build_graph(incident, self.deps, self.checkpointer)
        self._graphs[thread] = graph
        self._incidents[thread] = incident

        config_arg = {"configurable": {"thread_id": thread}}
        graph.invoke({"satellite_id": incident.satellite_id}, config_arg)
        return RunResult(thread_id=thread, state=dict(graph.get_state(config_arg).values))

    def approve(
        self, thread_id: str, operator: str, option_id: str, timestamp: str | None = None
    ) -> RunResult:
        """Record an approval and resume the run through execution and the runbook.

        The approval is written into state and the graph resumed from its
        checkpoint. Passing ``None`` as the input is how LangGraph continues an
        interrupted run rather than restarting it, so the earlier stages do not
        re-execute and the operator approves exactly the options they were shown.
        """
        graph = self._require(thread_id)
        config_arg = {"configurable": {"thread_id": thread_id}}
        approval = schemas.ApprovalRecord(
            operator=operator, option_id=option_id, timestamp=timestamp or _now()
        )
        graph.update_state(
            config_arg,
            {"approved_option_id": option_id, "approval": approval.model_dump()},
        )
        graph.invoke(None, config_arg)
        return RunResult(thread_id=thread_id, state=dict(graph.get_state(config_arg).values))

    def reject(self, thread_id: str, operator: str, reason: str) -> RunResult:
        """Decline every option and close out with a record.

        A rejection is an operator decision worth keeping, so it produces a runbook
        the same way an execution does. Resuming without an approval record means
        ARES refuses at the execute node, and the run continues to the document
        stage with the refusal recorded - the same path a missing approval takes,
        which is the point: there is one way through and it needs consent.
        """
        graph = self._require(thread_id)
        config_arg = {"configurable": {"thread_id": thread_id}}
        graph.update_state(
            config_arg,
            {
                "approved_option_id": None,
                "approval": None,
                "approval_declined": True,
                "rejection_reason": f"{operator}: {reason}",
                "stage_log": [f"APPROVAL: {operator} rejected all options - {reason}"],
            },
        )
        graph.invoke(None, config_arg)
        return RunResult(thread_id=thread_id, state=dict(graph.get_state(config_arg).values))

    def state(self, thread_id: str) -> RunResult:
        graph = self._require(thread_id)
        config_arg = {"configurable": {"thread_id": thread_id}}
        return RunResult(thread_id=thread_id, state=dict(graph.get_state(config_arg).values))

    def incident(self, thread_id: str) -> Incident:
        return self._incidents[thread_id]

    def threads(self) -> list[str]:
        return sorted(self._graphs)

    def _require(self, thread_id: str) -> Any:
        graph = self._graphs.get(thread_id)
        if graph is None:
            raise KeyError(
                f"no run in progress for thread {thread_id!r}; start one before "
                "approving or rejecting"
            )
        return graph
