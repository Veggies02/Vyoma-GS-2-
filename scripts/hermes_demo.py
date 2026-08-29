"""Run CASSANDRA -> HERMES -> PROMETHEUS end to end and show the whole chain.

    python scripts/hermes_demo.py

For each scenario this diagnoses the detection against the live graph, plans
recovery options from the diagnosis and the spacecraft state, then validates every
option against the digital twins. The point is the join: the plan is built from a
real diagnosis, and it is judged by physics that HERMES does not control.

Requires Neo4j: docker compose up -d neo4j && python scripts/seed_cassandra.py
Writes docs/hermes_plans.json.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cassandra import agent as cassandra_agent
from cassandra.graph import CausalGraph, GraphError
from hermes import agent as hermes_agent
from hermes import scenarios
from prometheus import agent as prometheus_agent

RULE = "=" * 78
REPORT = REPO_ROOT / "docs" / "hermes_plans.json"


def render_trace(plan: hermes_agent.Plan) -> None:
    print(f"    search trace ({len(plan.trace)} iteration(s)):")
    for entry in plan.trace:
        mark = "+" if entry.accepted else "-"
        print(f"      {mark} [{entry.iteration}] {entry.thought}")
        print(f"          tried {entry.tried}: {entry.observation}")


def render_option(
    plan: hermes_agent.Plan, result: prometheus_agent.ValidationResult
) -> None:
    option = plan.option
    verdict = "TWIN_OK " if result.is_safe else "UNSAFE  "
    print(
        f"\n  [{verdict}] {option.option_id}  risk {option.risk_level:6s} "
        f"{option.estimated_time:6.0f}s  {' -> '.join(plan.step_actions) or '(no steps)'}"
    )
    print(
        f"    objective {plan.objective_key}: {plan.objective_achieved} of "
        f"{plan.objective_target} ({'met' if plan.objective_met else 'NOT met'})"
    )
    print(f"    twin: {result.twin_summary}")
    if result.violations:
        for violation in result.violations:
            print(
                f"      violation {violation.constraint}: observed "
                f"{violation.observed:.2f} against limit {violation.limit:.2f} "
                f"at step {violation.step_index}"
            )


def main() -> int:
    try:
        graph = CausalGraph.from_env()
    except GraphError as exc:
        print(f"FAILED: {exc}")
        return 1

    records: list[dict] = []
    twin_rejections = 0
    total_options = 0

    with graph:
        graph.seed()

        for scenario in scenarios.ALL_SCENARIOS:
            detection = scenario.diagnosis.detection
            print(f"\n{RULE}\n{scenario.key}\n{RULE}")
            print(f"  question   : {scenario.question}")
            print(f"  detection  : {detection.anomaly_type} {detection.channel_errors}")
            print(
                f"  state      : soc {scenario.state.battery_soc:.0%}, "
                f"{scenario.state.battery_temp_c:.1f} C, "
                f"load {scenario.state.total_load_w:.0f} W "
                f"(heater {scenario.state.heater_w:.0f} W), "
                f"wheel {scenario.state.wheel_rpm:.0f} rpm, "
                f"{'eclipse' if scenario.state.eclipse else 'sunlit'}"
            )

            diagnosis = cassandra_agent.diagnose(
                detection, list(scenario.diagnosis.event_log), graph
            )
            leader = diagnosis.candidates[0] if diagnosis.candidates else None
            print(
                f"  diagnosis  : {leader.root_cause if leader else '(none)'} "
                f"({leader.subsystem if leader else '-'}) at "
                f"{leader.confidence:.1%}" if leader else "  diagnosis  : none"
            )

            plan_set = hermes_agent.plan(diagnosis, scenario.state)
            if not plan_set.planned:
                print(f"  NOT PLANNED: {plan_set.reason}")
                records.append(
                    {
                        "scenario": scenario.key,
                        "planned": False,
                        "reason": plan_set.reason,
                    }
                )
                continue

            print(f"  planning   : {len(plan_set.plans)} option(s) offered")
            for unmet in plan_set.unmet:
                print(
                    f"    {unmet.posture.key} not offered: objective reached "
                    f"{unmet.objective_achieved} of {unmet.objective_target}"
                )

            results = prometheus_agent.validate_options(plan_set.options, scenario.state)
            option_records = []
            for plan, result in zip(plan_set.plans, results):
                render_option(plan, result)
                total_options += 1
                if not result.is_safe:
                    twin_rejections += 1
                option_records.append(
                    {
                        "option_id": plan.option.option_id,
                        "posture": plan.posture.key,
                        "steps": plan.step_actions,
                        "risk_level": plan.option.risk_level,
                        "estimated_time_s": plan.option.estimated_time,
                        "objective": {
                            "key": plan.objective_key,
                            "target": plan.objective_target,
                            "achieved": plan.objective_achieved,
                            "met": plan.objective_met,
                        },
                        "dropped": [
                            {"action": action, "reason": reason}
                            for action, reason in plan.dropped
                        ],
                        "trace": [asdict(entry) for entry in plan.trace],
                        "rationale": plan.option.rationale,
                        "twin_verdict": result.verdict,
                        "twin_summary": result.twin_summary,
                        "violations": [v.model_dump() for v in result.violations],
                    }
                )

            # The trace is the auditable part, so show one in full rather than
            # claiming it exists.
            print()
            render_trace(plan_set.plans[0])

            records.append(
                {
                    "scenario": scenario.key,
                    "planned": True,
                    "root_cause": plan_set.root_cause,
                    "anomaly_type": plan_set.anomaly_type,
                    "definitive_fix": plan_set.plans[0].definitive_fix,
                    "options": option_records,
                    "postures_not_offered": [
                        {
                            "posture": unmet.posture.key,
                            "achieved": unmet.objective_achieved,
                            "target": unmet.objective_target,
                        }
                        for unmet in plan_set.unmet
                    ],
                }
            )

    print(f"\n{RULE}\nsummary\n{RULE}")
    print(f"  options offered to the twin : {total_options}")
    print(f"  rejected by the twin        : {twin_rejections}")
    if twin_rejections == 0:
        print(
            "  NOTE: the twin rejected nothing here. That does not prove the gate "
            "is decorative - tests/test_prometheus_gate.py proves it rejects - but "
            "it does mean these scenarios did not exercise it."
        )

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(
            {
                "options_offered": total_options,
                "twin_rejections": twin_rejections,
                "scenarios": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nreport written: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
