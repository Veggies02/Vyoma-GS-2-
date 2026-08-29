"""Load the CASSANDRA causal graph into Neo4j.

    python scripts/seed_cassandra.py            # seed or update, idempotent
    python scripts/seed_cassandra.py --wipe     # clear first, then seed
    python scripts/seed_cassandra.py --report   # counts only, write nothing

Seeding MERGEs on node name, so running it twice updates properties rather than
duplicating the model. The ontology is validated before anything is written: an
inconsistent knowledge base is refused rather than loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cassandra import ontology  # noqa: E402
from cassandra.graph import CausalGraph, GraphError  # noqa: E402

REPORT_PATH = REPO_ROOT / "docs" / "cassandra_graph.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wipe", action="store_true", help="delete all nodes first")
    parser.add_argument("--report", action="store_true", help="report counts only")
    args = parser.parse_args()

    problems = ontology.validate()
    print("CASSANDRA graph seed")
    print(f"ontology  : {len(ontology.ROOT_CAUSES)} root causes, "
          f"{len(ontology.MECHANISMS)} mechanisms, {len(ontology.SYMPTOMS)} symptoms")
    print(f"edges     : {len(ontology.CAUSES)} CAUSES, {len(ontology.INDICATES)} INDICATES, "
          f"{len(ontology.EVENT_PATTERNS)} event patterns")
    print(f"incidents : {len(ontology.INCIDENTS)}")
    print(f"validation: {'OK' if not problems else str(len(problems)) + ' problem(s)'}")
    for problem in problems:
        print(f"  {problem}")
    if problems:
        return 1

    try:
        with CausalGraph.from_env() as graph:
            if args.report:
                counts = graph.counts()
            else:
                if args.wipe:
                    print("\nwiping existing nodes")
                    graph.wipe()
                counts = graph.seed()

            print("\ngraph contents")
            print("-" * 52)
            for label in sorted(counts):
                print(f"  {label:<24} {counts[label]:>5}")

            # Prove the traversal works from the seeded data rather than assuming it.
            print("\nreachable causal paths per anomaly type")
            print("-" * 52)
            reachability = {}
            for anomaly in ontology.anomaly_types():
                paths = graph.paths_for_anomaly(anomaly)
                causes = sorted({p.root_cause for p in paths})
                depth = max((p.hops for p in paths), default=0)
                reachability[anomaly] = {
                    "paths": len(paths),
                    "distinct_root_causes": len(causes),
                    "max_hops": depth,
                    "root_causes": causes,
                }
                print(
                    f"  {anomaly:<16} {len(paths):>3} path(s), "
                    f"{len(causes)} root cause(s), up to {depth} hop(s)"
                )
    except GraphError as exc:
        print(f"\nFAILED: {exc}")
        return 1

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "generated_by": "scripts/seed_cassandra.py",
                "provenance": (
                    "authored engineering ontology, not learned from the NASA "
                    "dataset, which carries no causal labels"
                ),
                "counts": counts,
                "reachability": reachability,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nreport written: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
