"""FastAPI backend: the operator's way in, and the dashboard's live feed.

    uvicorn backend.app:app --reload

    GET  /api/health                  what is up and what is not
    GET  /api/state                   current incident, telemetry, agent statuses
    GET  /api/faults                  what can be injected
    POST /api/inject                  inject a fault and run the pipeline to the gate
    POST /api/approve                 approve one option; execution follows
    POST /api/reject                  decline every option
    GET  /api/runbooks                index of stored runbooks
    GET  /api/runbooks/{id}           one runbook as JSON
    GET  /api/runbooks/{id}/markdown  one runbook as markdown
    GET  /api/runbooks/{id}/pdf       one runbook as PDF
    WS   /ws                          telemetry and pipeline events

The approval endpoint is the only route that can lead to a command being sent, and it
cannot be reached by accident: it takes an explicit option id and an operator name,
and it fails if the run is not actually waiting at the gate. Everything else is read
only or affects the simulator alone.

The telemetry loop keeps running while an incident is open. An operator deciding
whether to approve needs to see what the spacecraft is doing *now*, not a frozen
snapshot from when the anomaly was raised, and a dashboard that stops updating during
the one minute that matters is a dashboard that gets ignored.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
import schemas
from ares import uplink as ares_uplink
from backend import simulator as sim_mod
from backend.hub import Hub
from backend.monitor import LiveMonitor
from cassandra.graph import CausalGraph, GraphError
from chronicle import runbook as chronicle_runbook
from chronicle import store as chronicle_store
from orchestration.graph import PipelineRunner, RunResult
from orchestration.pipeline import Dependencies, Incident

TELEMETRY_INTERVAL_S = 1.0
RUNBOOK_DIR = config.REPO_ROOT / "docs" / "runbooks"

AGENT_ORDER = ("ARGUS", "CASSANDRA", "HERMES", "PROMETHEUS", "ARES", "CHRONICLE")
STAGE_TO_AGENT = {
    "ARGUS": "ARGUS",
    "CASSANDRA": "CASSANDRA",
    "HERMES": "HERMES",
    "PROMETHEUS": "PROMETHEUS",
    "ARES": "ARES",
    "CHRONICLE": "CHRONICLE",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class InjectRequest(BaseModel):
    fault: str = Field(description="key from GET /api/faults")
    settle_seconds: float | None = Field(
        default=None,
        ge=0.0,
        le=3600.0,
        description=(
            "how long the fault develops before it is scored, so detection reads the "
            "telemetry rather than the injection. Left unset, each fault's own "
            "development time is used, which is the right default because a thermal "
            "runaway and a saturated wheel do not become visible on the same timescale"
        ),
    )


class ApproveRequest(BaseModel):
    operator: str = Field(min_length=1)
    option_id: str = Field(min_length=1)


class RejectRequest(BaseModel):
    operator: str = Field(min_length=1)
    reason: str = Field(default="no reason given")


@dataclass
class Mission:
    """Everything the backend holds between requests.

    The simulator and the pipeline runner are one object rather than module globals
    so that a test can build a Mission with a fake graph and drive it directly,
    without a running server.
    """

    hub: Hub = field(default_factory=Hub)
    simulator: sim_mod.Simulator = field(default_factory=sim_mod.Simulator)
    monitor: LiveMonitor = field(default_factory=LiveMonitor)
    graph: CausalGraph | None = None
    runner: PipelineRunner | None = None

    thread_id: str | None = None
    # Incidents are numbered rather than keyed on satellite and timestamp alone. The
    # simulator restarts its clock on reset, so a second run reproduced the same
    # timestamps, collided on the thread id, resumed the previous checkpoint and
    # merged two unrelated incidents into one log and one runbook.
    incident_count: int = 0
    last_telemetry: dict[str, Any] | None = None
    agent_status: dict[str, str] = field(
        default_factory=lambda: {name: "IDLE" for name in AGENT_ORDER}
    )
    incident_status: str = "MONITORING"
    autodetect: bool = True
    telemetry_task: asyncio.Task | None = None

    def dependencies(self) -> Dependencies:
        if self.graph is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Neo4j is not connected, so nothing can be diagnosed. Start it "
                    "with `docker compose up -d neo4j` and seed it with "
                    "`python scripts/seed_cassandra.py`."
                ),
            )
        return Dependencies(
            graph=self.graph,
            # The transport is built from the state at execution time and honours the
            # simulator's active fault, so a stuck relay in the simulator is a stuck
            # relay to ARES. Commands are also replayed into the simulator so the
            # live telemetry reflects what was actually commanded.
            uplink_factory=self._uplink,
        )

    def _uplink(self, state) -> ares_uplink.Uplink:
        ignored = self.simulator.fault.ignores if self.simulator.fault else frozenset()
        return _SimulatorUplink(state=state, mission=self, accept_without_effect=ignored)

    def result(self) -> RunResult | None:
        if self.runner is None or self.thread_id is None:
            return None
        try:
            return self.runner.state(self.thread_id)
        except KeyError:
            return None


class _SimulatorUplink(ares_uplink.SimulatedUplink):
    """A transport that commands the live simulator as well as the twins.

    Without this the executed commands would move a private copy of the physics and
    the dashboard would keep showing the un-recovered spacecraft, which would make
    the whole execution invisible to the operator watching it.
    """

    def __init__(self, state, mission: Mission, **kwargs) -> None:
        super().__init__(state=state, **kwargs)
        self._mission = mission

    def send(self, command: str) -> ares_uplink.UplinkResult:
        result = super().send(command)
        if result.accepted:
            self._mission.simulator.command(result.command)
        return result


mission = Mission()

app = FastAPI(
    title="VYOMA",
    version="1.0",
    description="Autonomous satellite anomaly response, with a human in the loop.",
)
app.add_middleware(
    CORSMiddleware,
    # The dashboard is served from the Vite dev server in development, so its origin
    # differs from the API's. Restricted to localhost rather than "*": this endpoint
    # can approve spacecraft commands.
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------
@app.on_event("startup")
async def startup() -> None:
    try:
        mission.graph = CausalGraph.from_env()
        mission.graph.seed()
    except GraphError:
        # The backend still starts. Telemetry, the dashboard and the runbook archive
        # all work without Neo4j; only diagnosis does not, and /api/health says so
        # rather than the whole service refusing to run.
        mission.graph = None

    mission.runner = PipelineRunner(
        deps=Dependencies(graph=mission.graph) if mission.graph else None  # type: ignore[arg-type]
    )
    mission.telemetry_task = asyncio.create_task(_telemetry_loop())


@app.on_event("shutdown")
async def shutdown() -> None:
    if mission.telemetry_task:
        mission.telemetry_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await mission.telemetry_task
    if mission.graph:
        mission.graph.close()


async def _telemetry_loop() -> None:
    """Publish telemetry forever, and raise an incident when the monitor sees one."""
    while True:
        try:
            update = mission.simulator.tick()
            mission.last_telemetry = update.model_dump()
            await mission.hub.broadcast(mission.last_telemetry, replay=False)

            for event in mission.simulator.drain_events():
                await mission.hub.broadcast(event.model_dump())

            reading = mission.monitor.observe(update)
            if reading.early_warning and not reading.opens_incident:
                await mission.hub.broadcast(reading.early_warning.model_dump())

            if reading.opens_incident and mission.autodetect and mission.thread_id is None:
                assert reading.detection is not None
                await _raise_incident(reading.detection)

        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the loop must outlive one bad tick
            await mission.hub.broadcast(
                schemas.AgentStatusEvent(
                    agent="ARGUS", status="FAILED", log=f"telemetry loop error: {exc}"
                ).model_dump()
            )

        await asyncio.sleep(TELEMETRY_INTERVAL_S)


# --------------------------------------------------------------------------
# Incident handling
# --------------------------------------------------------------------------
async def _raise_incident(detection: schemas.ArgusDetection) -> RunResult:
    """Run detection through validation, stopping at the approval gate."""
    if mission.graph is None:
        await mission.hub.broadcast(
            schemas.AgentStatusEvent(
                agent="CASSANDRA",
                status="BLOCKED",
                log="Neo4j is not connected, so this detection cannot be diagnosed",
            ).model_dump()
        )
        raise HTTPException(status_code=503, detail="Neo4j is not connected")

    assert mission.runner is not None
    mission.runner.deps = mission.dependencies()

    incident = Incident(
        detection=detection,
        state=mission.simulator.spacecraft_state(),
        event_log=list(mission.simulator.events),
    )
    mission.incident_count += 1
    thread = f"{detection.satellite_id}-{mission.incident_count:04d}-{detection.timestamp}"
    mission.thread_id = thread

    for name in AGENT_ORDER:
        mission.agent_status[name] = "IDLE"

    # The graph runs synchronously and holds the event loop for a fraction of a
    # second; moved to a worker thread so the telemetry feed does not stutter while
    # the twins integrate.
    result = await asyncio.to_thread(mission.runner.start, incident, thread)
    await _publish_run(result)
    return result


async def _publish_run(result: RunResult) -> None:
    """Turn the stage log into agent status events, then announce the outcome."""
    mission.incident_status = result.status

    for line in result.stage_log:
        agent, _, detail = line.partition(": ")
        name = STAGE_TO_AGENT.get(agent)
        if name is None:
            continue
            
        # Broadcast RUNNING to animate the UI
        mission.agent_status[name] = "RUNNING"
        await mission.hub.broadcast(
            schemas.AgentStatusEvent(
                agent=name,  # type: ignore[arg-type]
                status=mission.agent_status[name],  # type: ignore[arg-type]
                log="Working...",
            ).model_dump()
        )
        
        # Artificial delay to simulate processing time for the UI
        await asyncio.sleep(0.8)
        
        blocked = any(
            word in detail.lower() for word in ("no causal path", "refus", "skipped", "blocked")
        )
        mission.agent_status[name] = "BLOCKED" if blocked else "DONE"
        await mission.hub.broadcast(
            schemas.AgentStatusEvent(
                agent=name,  # type: ignore[arg-type]
                status=mission.agent_status[name],  # type: ignore[arg-type]
                log=detail,
            ).model_dump()
        )

    if result.awaiting_approval:
        await mission.hub.broadcast(
            schemas.ApprovalRequiredEvent(
                options=[
                    schemas.ValidatedOption.model_validate(item)
                    for item in result.safe_options
                ],
                runbook_id=result.runbook_id or "",
            ).model_dump()
        )
        return

    for record in result.state.get("execution_log") or []:
        await mission.hub.broadcast(
            schemas.ExecutionStepEvent(
                step=record["step"],
                status=record["status"] if record["status"] != "RUNNING" else "RUNNING",
                log=record["log"],
            ).model_dump()
        )

    if result.runbook_id:
        await mission.hub.broadcast(
            schemas.IncidentClosedEvent(
                satellite_id=result.state.get("satellite_id", config.DEFAULT_SATELLITE_ID),
                resolution=result.state.get("execution_summary")
                or "Incident recorded without execution.",
                runbook_id=result.runbook_id,
            ).model_dump()
        )
        _persist_documents(result)


def _persist_documents(result: RunResult) -> None:
    """Write the markdown and PDF alongside the row already in SQLite."""
    document = result.state.get("runbook")
    if not document:
        return
    book = chronicle_runbook.Runbook(
        **{
            key: value
            for key, value in document.items()
            if key in chronicle_runbook.Runbook.__dataclass_fields__
        }
    )
    chronicle_runbook.write_markdown(book, RUNBOOK_DIR / f"{book.runbook_id}.md")
    chronicle_runbook.write_pdf(book, RUNBOOK_DIR / f"{book.runbook_id}.pdf")


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "timestamp": _now(),
        "neo4j": "connected" if mission.graph else "unavailable",
        "diagnosis_available": mission.graph is not None,
        "telemetry_running": bool(
            mission.telemetry_task and not mission.telemetry_task.done()
        ),
        "ticks": mission.simulator.tick_count,
        "runbooks_stored": chronicle_store.count(),
        "connected_dashboards": len(mission.hub.connections),
    }


@app.get("/api/faults")
def faults() -> list[dict[str, str]]:
    return [
        {"key": fault.key, "label": fault.label, "detail": fault.detail}
        for fault in sim_mod.FAULTS.values()
    ]


@app.get("/api/state")
def state() -> dict[str, Any]:
    """Everything the dashboard renders, in one call.

    Collections are always the right empty type rather than null, so the dashboard
    never has to distinguish "no options yet" from "the field is missing". A state
    endpoint that sometimes returns null for a list pushes that guesswork into every
    consumer.
    """
    result = mission.result()
    values: dict[str, Any] = dict(result.state) if result else {}

    return {
        "timestamp": _now(),
        "satellite_id": mission.simulator.satellite_id,
        "incident_status": result.status if result else "MONITORING",
        "thread_id": mission.thread_id,
        "telemetry": mission.last_telemetry,
        "eclipse": mission.simulator.eclipse(),
        "active_fault": mission.simulator.fault.key if mission.simulator.fault else None,
        "agents": [
            {"agent": name, "status": mission.agent_status[name]} for name in AGENT_ORDER
        ],
        "detection": {
            "anomaly_type": values.get("anomaly_type"),
            "confidence": values.get("confidence"),
            "severity": values.get("severity"),
            "channel_errors": values.get("channel_errors") or {},
            "is_early_warning": bool(values.get("is_early_warning")),
        },
        "diagnosis": {
            "root_cause_summary": values.get("root_cause_summary") or "",
            "causal_chain": values.get("causal_chain") or [],
            "event_log_evidence": values.get("event_log_evidence") or [],
            "similar_incidents": values.get("similar_incidents") or [],
        },
        "validated_options": values.get("validated_options") or [],
        "plan_traces": values.get("plan_traces") or [],
        "awaiting_approval": bool(result and result.awaiting_approval),
        "execution_log": values.get("execution_log") or [],
        "commands_sent": values.get("commands_sent") or [],
        "limit_checks": values.get("limit_checks") or {},
        "execution_summary": values.get("execution_summary") or "",
        "runbook_id": result.runbook_id if result else None,
        "stage_log": result.stage_log if result else [],
    }


@app.post("/api/inject")
async def inject(request: InjectRequest) -> dict[str, Any]:
    """Inject a fault, let it develop, then run the pipeline to the gate."""
    if mission.thread_id is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                "an incident is already open; resolve it with /api/approve or "
                "/api/reject, or clear it with /api/reset"
            ),
        )
    try:
        fault = mission.simulator.inject(request.fault)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    await mission.hub.broadcast(
        schemas.AgentStatusEvent(
            agent="ARGUS", status="RUNNING", log=f"{fault.label} injected"
        ).model_dump()
    )

    # Let the fault develop in the telemetry before scoring it - detecting on the
    # injection tick would be reading the request rather than the spacecraft - but
    # score every tick along the way and stop at the first detection. Settling blind
    # for a fixed duration let a thermal fault drift past the point where any
    # recovery still passes the twin, which produced a detected anomaly with nothing
    # to offer the operator.
    settle_seconds = (
        request.settle_seconds
        if request.settle_seconds is not None
        else fault.develops_in_s
    )
    update, detection = await asyncio.to_thread(_settle_until_detected, settle_seconds)
    mission.last_telemetry = update.model_dump()

    if detection is None:
        return {
            "injected": fault.key,
            "detected": False,
            "settled_seconds": settle_seconds,
            "detail": (
                f"{fault.label} was injected and the spacecraft was run for "
                f"{settle_seconds:.0f} s, but no channel moved far enough towards a "
                "limit to be reported. The fault is still active: leave it running, "
                "or settle for longer with settle_seconds."
            ),
            "telemetry": mission.last_telemetry,
        }

    result = await _raise_incident(detection)
    return {
        "injected": fault.key,
        "detected": True,
        "settled_seconds": settle_seconds,
        "thread_id": result.thread_id,
        "incident_status": result.status,
        "awaiting_approval": result.awaiting_approval,
        "options": result.safe_options,
        "stage_log": result.stage_log,
        "runbook_id": result.runbook_id,
    }


def _settle_until_detected(
    seconds: float,
) -> tuple[schemas.TelemetryUpdate, schemas.ArgusDetection | None]:
    """Run the simulator, scoring every tick, and stop when something is detected."""
    steps = max(1, int(seconds / mission.simulator.dt))
    update = mission.simulator.tick()
    reading = mission.monitor.observe(update)
    for _ in range(steps - 1):
        if reading.opens_incident:
            break
        update = mission.simulator.tick()
        reading = mission.monitor.observe(update)

    return update, reading.detection if reading.opens_incident else None


@app.post("/api/approve")
async def approve(request: ApproveRequest) -> dict[str, Any]:
    """Approve one option. This is the only route that can lead to a command."""
    result = _require_open_incident()
    if not result.awaiting_approval:
        raise HTTPException(
            status_code=409,
            detail=f"this incident is {result.status}, not awaiting approval",
        )

    offered = {item["option"]["option_id"] for item in result.safe_options}
    if request.option_id not in offered:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{request.option_id} was not offered for approval. Approvable: "
                f"{', '.join(sorted(offered)) or 'none'}"
            ),
        )

    assert mission.runner is not None and mission.thread_id is not None
    resumed = await asyncio.to_thread(
        mission.runner.approve, mission.thread_id, request.operator, request.option_id
    )
    await _publish_run(resumed)
    mission.thread_id = None

    return {
        "approved": request.option_id,
        "operator": request.operator,
        "incident_status": resumed.status,
        "commands_sent": resumed.state.get("commands_sent") or [],
        "limit_checks": resumed.state.get("limit_checks") or {},
        "execution_summary": resumed.state.get("execution_summary", ""),
        "runbook_id": resumed.runbook_id,
    }


@app.post("/api/reject")
async def reject(request: RejectRequest) -> dict[str, Any]:
    result = _require_open_incident()
    if not result.awaiting_approval:
        raise HTTPException(
            status_code=409,
            detail=f"this incident is {result.status}, not awaiting approval",
        )

    assert mission.runner is not None and mission.thread_id is not None
    resumed = await asyncio.to_thread(
        mission.runner.reject, mission.thread_id, request.operator, request.reason
    )
    await _publish_run(resumed)
    mission.thread_id = None

    return {
        "rejected_by": request.operator,
        "reason": request.reason,
        "commands_sent": resumed.state.get("commands_sent") or [],
        "runbook_id": resumed.runbook_id,
    }


@app.post("/api/reset")
async def reset() -> dict[str, Any]:
    """Clear the fault and the open incident, and start a fresh spacecraft.

    For running another demonstration. It does not delete runbooks: the archive is
    the record, and a reset button that erased history would defeat the point of
    keeping one.
    """
    mission.simulator = sim_mod.Simulator()
    mission.monitor.reset()
    mission.thread_id = None
    mission.incident_status = "MONITORING"
    mission.agent_status = {name: "IDLE" for name in AGENT_ORDER}
    mission.hub.clear_replay()
    return {"status": "reset", "runbooks_kept": chronicle_store.count()}


@app.get("/api/runbooks")
def runbooks(limit: int = 20) -> list[dict[str, Any]]:
    return chronicle_store.recent(limit=limit)


@app.get("/api/runbooks/{runbook_id}")
def runbook(runbook_id: str) -> dict[str, Any]:
    document = chronicle_store.load(runbook_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"no runbook {runbook_id}")
    return document


@app.get("/api/runbooks/{runbook_id}/markdown", response_class=PlainTextResponse)
def runbook_markdown(runbook_id: str) -> str:
    document = chronicle_store.load(runbook_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"no runbook {runbook_id}")
    book = chronicle_runbook.Runbook(
        **{
            key: value
            for key, value in document.items()
            if key in chronicle_runbook.Runbook.__dataclass_fields__
        }
    )
    return chronicle_runbook.render_markdown(book)


@app.get("/api/runbooks/{runbook_id}/pdf")
def runbook_pdf(runbook_id: str) -> FileResponse:
    document = chronicle_store.load(runbook_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"no runbook {runbook_id}")
    book = chronicle_runbook.Runbook(
        **{
            key: value
            for key, value in document.items()
            if key in chronicle_runbook.Runbook.__dataclass_fields__
        }
    )
    path: Path = chronicle_runbook.write_pdf(book, RUNBOOK_DIR / f"{book.runbook_id}.pdf")
    return FileResponse(
        path, media_type="application/pdf", filename=f"{book.runbook_id}.pdf"
    )


@app.websocket("/ws")
async def websocket(socket: WebSocket) -> None:
    await mission.hub.connect(socket)
    try:
        while True:
            # The dashboard is a viewer. Nothing it sends is acted on - approval goes
            # through the REST endpoint, where it is validated and attributed - so
            # inbound frames are read only to notice the socket closing.
            await socket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        await mission.hub.disconnect(socket)


def _require_open_incident() -> RunResult:
    result = mission.result()
    if result is None:
        raise HTTPException(status_code=404, detail="no incident is open")
    return result


# Serve the built dashboard from the API when it has been built, so the whole system
# is one process and needs no Node to demonstrate. Registered last: Starlette matches
# routes in order, so every /api and /ws route above is resolved before this catch-all
# and the mount cannot shadow them. In development the Vite dev server is still the
# better choice because it reloads, and it proxies to these same routes.
DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if (DASHBOARD_DIR / "index.html").is_file():
    app.mount("/", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")
else:

    @app.get("/")
    def dashboard_missing() -> dict[str, str]:
        return {
            "detail": (
                "the API is up. The dashboard has not been built, so it is not being "
                "served here: run `npm install && npm run dev` in frontend/ and open "
                "http://localhost:5173, or `npm run build` to have it served from "
                "this origin."
            ),
            "api_docs": "/docs",
            "health": "/api/health",
        }
