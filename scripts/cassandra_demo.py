"""Run every CASSANDRA scenario against the live graph and show the reasoning.

    python scripts/cassandra_demo.py

Prints the ranked causes with the factors that produced each score, the causal
chain each was derived from, and the event log entries that corroborated it.
Writes docs/cassandra_diagnosis.json as the record of the run.

Requires a seeded graph: python scripts/seed_cassandra.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cassandra import scenarios  # noqa: E402
from cassandra.agent import diagnose  # noqa: E402
from cassandra.graph import CausalGraph, GraphError  # noqa: E402

REPORT_PATH = REPO_ROOT / "docs" / "cassandra_diagnosis.json"


def render(scenario: scenarios.Scenario, diagnosis) -> None:
    print("\n" + "=" * 78)
    print(scenario.name)
    print(f"  question   : {scenario.question}")
    print(f"  anomaly    : {diagnosis.anomaly_type}")
    print(
        "  channels   : "
        + ", ".join(
            f"{name}={value:.2f}"
            for name, value in sorted(scenario.detection.channel_errors.items())
        )
    )
    print(f"  event log  : {len(scenario.event_log)} entr(y/ies)")
    print(f"  paths seen : {diagnosis.graph_paths_considered}")

    if not diagnosis.diagnosed:
        print("\n  NOT DIAGNOSED")
        print(f"  {diagnosis.root_cause_summary}")
        return

    print("\n  ranked causes")
    print("  " + "-" * 74)
    for index, candidate in enumerate(diagnosis.candidates, start=1):
        terms = candidate.score_terms
        marker = "<--" if index == 1 else "   "
        print(
            f"  {marker} {candidate.confidence:5.1%}  {candidate.root_cause:<34}"
            f" {candidate.subsystem:<5} {candidate.hops} hop(s)"
        )
        print(
            f"        prior {terms['prior']:.2f} x path {terms['path_strength']:.3f} "
            f"x indicates {terms['indicates_strength']:.2f} "
            f"x observed {terms['observation']:.2f} "
            f"x evidence {terms['evidence_multiplier']:.2f}"
        )
        if candidate.event_log_evidence:
            for evidence in candidate.event_log_evidence:
                print(
                    f"        evidence: [{evidence.kind}] {evidence.detail} "
                    f"(matched {evidence.matched_keyword!r})"
                )

    leader = diagnosis.candidates[0]
    print("\n  causal chain of the leading cause")
    print("  " + "-" * 74)
    for link in leader.causal_chain:
        print(f"        {link.source} --{link.relation}--> {link.target}")

    print(f"\n  recovery hint : {leader.recovery_hint}")
    if diagnosis.similar_incidents:
        print("  precedent     :")
        for incident in diagnosis.similar_incidents:
            print(
                f"        {incident.incident_id} (similarity {incident.similarity:.2f}) "
                f"{incident.resolution}"
            )
    print(f"\n  summary: {diagnosis.root_cause_summary}")


def main() -> int:
    print("CASSANDRA diagnosis demo")
    print("causal graph traversal in Neo4j, ranking and event fusion in Python")

    records = []
    try:
        with CausalGraph.from_env() as graph:
            counts = graph.counts()
            if not counts.get("RootCause"):
                print("\nFAILED: the graph is empty. run scripts/seed_cassandra.py")
                return 1

            for scenario in scenarios.ALL_SCENARIOS:
                diagnosis = diagnose(scenario.detection, scenario.event_log, graph)
                render(scenario, diagnosis)
                records.append(
                    {
                        "scenario": scenario.name,
                        "question": scenario.question,
                        "expectation": scenario.expectation,
                        "detection": scenario.detection.model_dump(),
                        "event_log": [e.model_dump() for e in scenario.event_log],
                        "diagnosis": diagnosis.model_dump(),
                    }
                )
    except GraphError as exc:
        print(f"\nFAILED: {exc}")
        return 1

    print("\n" + "=" * 78)
    print("event log fusion, isolated")
    print("=" * 78)
    print("Each pair below is the same telemetry scored with and without a log.")

    fusion_report = []
    by_name = {record["scenario"]: record for record in records}
    for quiet, corroborated in scenarios.EVIDENCE_PAIRS:
        quiet_candidates = by_name[quiet.name]["diagnosis"]["candidates"]
        loud_candidates = by_name[corroborated.name]["diagnosis"]["candidates"]

        def summarise(candidates: list[dict]) -> tuple[str, float, float]:
            leader = candidates[0]
            margin = leader["confidence"] - (
                candidates[1]["confidence"] if len(candidates) > 1 else 0.0
            )
            return leader["root_cause"], leader["confidence"], margin

        quiet_cause, quiet_confidence, quiet_margin = summarise(quiet_candidates)
        loud_cause, loud_confidence, loud_margin = summarise(loud_candidates)
        flipped = quiet_cause != loud_cause

        print(f"\n  {quiet.detection.channel_errors}")
        print(
            f"    silent log     : {quiet_cause} at {quiet_confidence:.1%}, "
            f"leading the runner-up by {quiet_margin:.1%}"
        )
        print(
            f"    corroborated   : {loud_cause} at {loud_confidence:.1%}, "
            f"leading the runner-up by {loud_margin:.1%}"
        )
        if flipped:
            print(f"    the log OVERTURNS the leading cause: {quiet_cause} -> {loud_cause}")
        else:
            print(
                "    the leading cause is unchanged; the log sharpens an otherwise "
                f"close call ({quiet_margin:.1%} -> {loud_margin:.1%})"
            )

        fusion_report.append(
            {
                "telemetry": quiet.detection.channel_errors,
                "without_log": {
                    "root_cause": quiet_cause,
                    "confidence": quiet_confidence,
                    "margin": quiet_margin,
                },
                "with_log": {
                    "root_cause": loud_cause,
                    "confidence": loud_confidence,
                    "margin": loud_margin,
                },
                "leader_changed": flipped,
            }
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "generated_by": "scripts/cassandra_demo.py",
                "provenance": (
                    "causal model is authored engineering knowledge; the NASA "
                    "dataset carries no causal labels. Rankings are computed, "
                    "not written by hand."
                ),
                "graph_counts": counts,
                "event_log_fusion": fusion_report,
                "scenarios": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nreport written: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
