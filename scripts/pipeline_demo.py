"""Run the whole pipeline end to end, including the approval gate.

    python scripts/pipeline_demo.py

Three runs, because the gate has three outcomes worth showing: an approval that
executes and closes, a rejection that closes the incident without commanding
anything, and a case where the twin leaves nothing to approve at all.

Requires Neo4j: docker compose up -d neo4j && python scripts/seed_cassandra.py
Writes docs/pipeline_run.json and the runbooks under docs/runbooks/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from ares import uplink as ares_uplink
from cassandra.graph import CausalGraph, GraphError
from chronicle import runbook as chronicle_runbook
from hermes import scenarios as hermes_scenarios
from orchestration.graph import PipelineRunner
from orchestration.pipeline import Dependencies, Incident

RULE = "=" * 78
REPORT = REPO_ROOT / "docs" / "pipeline_run.json"
RUNBOOK_DIR = REPO_ROOT / "docs" / "runbooks"


def show(result, label: str) -> None:
    print(f"\n  -- {label} --")
    print(f"     status     : {result.status}")
    print(f"     runbook    : {result.runbook_id or '(none yet)'}")
    for line in result.stage_log:
        print(f"       {line}")


def main() -> int:
    try:
        graph = CausalGraph.from_env()
    except GraphError as exc:
        print(f"FAILED: {exc}")
        return 1

    records: list[dict] = []

    with graph:
        graph.seed()
        runner = PipelineRunner(deps=Dependencies(graph=graph))

        # ---------------------------------------------------------------
        # 1. Approve and execute
        # ---------------------------------------------------------------
        scenario = hermes_scenarios.HOT_BATTERY_HEATERS_ON
        incident = Incident(
            detection=scenario.diagnosis.detection,
            state=scenario.state,
            event_log=list(scenario.diagnosis.event_log),
        )
        print(f"\n{RULE}\n1. operator approves\n{RULE}")
        started = time.perf_counter()
        result = runner.start(incident, thread_id="demo-approve")
        show(result, "after start (gate reached)")

        assert result.awaiting_approval, "expected the run to stop for approval"
        print(f"     no commands sent yet: {result.state.get('commands_sent') or []}")

        chosen = result.safe_options[0]["option"]["option_id"]
        result = runner.approve("demo-approve", operator="fc.patil", option_id=chosen)
        elapsed = time.perf_counter() - started
        show(result, f"after approving {chosen}")
        print(f"     commands sent: {result.state.get('commands_sent')}")
        print(f"     {result.state.get('execution_summary')}")
        print(f"     wall clock: {elapsed:.2f}s against a {config.PIPELINE_BUDGET_S:.0f}s budget")

        _write_runbook(result, "approved")
        records.append(_record("approve_and_execute", result, elapsed))

        # ---------------------------------------------------------------
        # 2. Reject every option
        # ---------------------------------------------------------------
        print(f"\n{RULE}\n2. operator rejects\n{RULE}")
        result = runner.start(incident, thread_id="demo-reject")
        show(result, "after start (gate reached)")
        result = runner.reject(
            "demo-reject", operator="fc.patil", reason="holding for the next ground pass"
        )
        show(result, "after rejection")
        print(f"     commands sent: {result.state.get('commands_sent') or []}")
        _write_runbook(result, "rejected")
        records.append(_record("rejected", result, 0.0))

        # ---------------------------------------------------------------
        # 3. Nothing survives the twin
        # ---------------------------------------------------------------
        print(f"\n{RULE}\n3. the twin leaves nothing to approve\n{RULE}")
        deep = hermes_scenarios.DEEP_ECLIPSE_LOW_CHARGE
        result = runner.start(
            Incident(
                detection=deep.diagnosis.detection,
                state=deep.state,
                event_log=list(deep.diagnosis.event_log),
            ),
            thread_id="demo-unsafe",
        )
        show(result, "after start")
        print(f"     approvable options: {len(result.safe_options)}")
        print(f"     commands sent: {result.state.get('commands_sent') or []}")
        _write_runbook(result, "no_safe_option")
        records.append(_record("no_safe_option", result, 0.0))

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"runs": records}, indent=2), encoding="utf-8")
    print(f"\n{RULE}\nreport written: {REPORT}")
    print(f"runbooks written: {RUNBOOK_DIR}")
    return 0


def _record(name: str, result, elapsed: float) -> dict:
    return {
        "run": name,
        "thread_id": result.thread_id,
        "status": result.status,
        "runbook_id": result.runbook_id,
        "approvable_options": len(result.safe_options),
        "commands_sent": result.state.get("commands_sent") or [],
        "execution_summary": result.state.get("execution_summary", ""),
        "limit_checks": result.state.get("limit_checks") or {},
        "residual_actions": (result.state.get("runbook") or {}).get("residual_actions", []),
        "stage_log": result.stage_log,
        "elapsed_s": round(elapsed, 3),
    }


def _write_runbook(result, label: str) -> None:
    document = result.state.get("runbook")
    if not document:
        return
    book = chronicle_runbook.Runbook(**_runbook_kwargs(document))
    stem = f"{book.runbook_id}-{label}"
    chronicle_runbook.write_markdown(book, RUNBOOK_DIR / f"{stem}.md")
    chronicle_runbook.write_json(book, RUNBOOK_DIR / f"{stem}.json")
    chronicle_runbook.write_pdf(book, RUNBOOK_DIR / f"{stem}.pdf")
    print(f"     runbook: {stem}.md / .json / .pdf")


def _runbook_kwargs(document: dict) -> dict:
    fields = {
        "runbook_id",
        "satellite_id",
        "generated_at",
        "incident_status",
        "anomaly_type",
        "severity",
        "detection",
        "diagnosis",
        "options_considered",
        "options_rejected",
        "approval",
        "execution",
        "verification",
        "residual_actions",
        "timeline",
        "schema_version",
    }
    return {key: value for key, value in document.items() if key in fields}


if __name__ == "__main__":
    raise SystemExit(main())
