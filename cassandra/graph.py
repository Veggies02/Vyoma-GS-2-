"""Neo4j access for CASSANDRA: seeding the causal graph and traversing it.

The traversal genuinely runs in the database. Cypher finds every path from a root
cause to a symptom that indicates the detected anomaly, at any depth up to a
bound, and returns the chain with its edge strengths; Python then ranks what came
back. The split is deliberate - the graph does what a graph is good at, and the
scoring stays in one readable place where it can be tested without a database.

    with CausalGraph.from_env() as graph:
        graph.seed()                       # idempotent
        paths = graph.paths_for_anomaly("BATT_THERMAL")

Seeding is idempotent by MERGE on node name, so re-running it updates properties
instead of duplicating the model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from neo4j import Driver, GraphDatabase

from cassandra import ontology

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URI = "bolt://localhost:7687"
DEFAULT_USER = "neo4j"

# Bound on causal path length. The deepest authored chain is root cause ->
# mechanism -> mechanism -> mechanism -> symptom, so four hops covers the model
# with one to spare; an unbounded traversal on a cyclic graph would not terminate
# usefully and would let a nonsense path of arbitrary length into the ranking.
MAX_CAUSAL_HOPS = 4


class GraphError(RuntimeError):
    """Raised when the graph is unreachable or not in a usable state."""


def load_env(path: Path | None = None) -> dict[str, str]:
    """Read .env without adding a dependency, mirroring scripts/verify_services.py."""
    env_path = path or REPO_ROOT / ".env"
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


@dataclass(frozen=True)
class CausalPath:
    """One root-cause-to-symptom chain as returned by the database."""

    root_cause: str
    subsystem: str
    component: str
    prior: float
    recovery_hint: str
    symptom: str
    channel: str
    indicates_strength: float
    chain: list[str]
    chain_labels: list[str]
    strengths: list[float]

    @property
    def path_strength(self) -> float:
        """Joint likelihood along the chain, as a product of its edges."""
        product = 1.0
        for strength in self.strengths:
            product *= strength
        return product

    @property
    def hops(self) -> int:
        return len(self.strengths)

    @property
    def mechanisms(self) -> list[str]:
        return [
            name
            for name, label in zip(self.chain, self.chain_labels)
            if label == "Mechanism"
        ]


class CausalGraph:
    """Thin, explicit wrapper over the Neo4j driver."""

    def __init__(self, driver: Driver, database: str | None = None) -> None:
        self._driver = driver
        self._database = database

    @classmethod
    def from_env(cls, database: str | None = None) -> "CausalGraph":
        env = load_env()
        uri = os.environ.get("NEO4J_URI") or env.get("NEO4J_URI") or DEFAULT_URI
        user = os.environ.get("NEO4J_USER") or env.get("NEO4J_USER") or DEFAULT_USER
        password = os.environ.get("NEO4J_PASSWORD") or env.get("NEO4J_PASSWORD")
        if not password:
            raise GraphError(
                "NEO4J_PASSWORD is not set in the environment or .env\n"
                "run: python scripts/init_env.py"
            )
        try:
            driver = GraphDatabase.driver(uri, auth=(user, password))
            driver.verify_connectivity()
        except Exception as exc:  # noqa: BLE001 - surfaced as one clear failure
            raise GraphError(
                f"cannot reach Neo4j at {uri}: {exc}\n"
                "run: docker compose up -d neo4j"
            ) from exc
        return cls(driver, database)

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "CausalGraph":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _run(self, query: str, **parameters: Any) -> list[dict[str, Any]]:
        with self._driver.session(database=self._database) as session:
            result = session.run(query, **parameters)
            return [record.data() for record in result]

    # ----------------------------------------------------------------------
    # Seeding
    # ----------------------------------------------------------------------
    def seed(self) -> dict[str, int]:
        """Write the ontology into Neo4j. Safe to run repeatedly."""
        problems = ontology.validate()
        if problems:
            raise GraphError(
                "refusing to seed an inconsistent ontology:\n  "
                + "\n  ".join(problems)
            )

        self._run(
            "CREATE CONSTRAINT vyoma_root_cause_name IF NOT EXISTS "
            "FOR (n:RootCause) REQUIRE n.name IS UNIQUE"
        )
        self._run(
            "CREATE CONSTRAINT vyoma_symptom_name IF NOT EXISTS "
            "FOR (n:Symptom) REQUIRE n.name IS UNIQUE"
        )
        self._run(
            "CREATE CONSTRAINT vyoma_mechanism_name IF NOT EXISTS "
            "FOR (n:Mechanism) REQUIRE n.name IS UNIQUE"
        )

        for subsystem in ontology.SUBSYSTEMS:
            self._run(
                "MERGE (s:Subsystem {name: $name}) SET s.description = $description",
                name=subsystem.name,
                description=subsystem.description,
            )
        for component in ontology.COMPONENTS:
            self._run(
                """
                MERGE (c:Component {name: $name})
                SET c.description = $description
                WITH c
                MATCH (s:Subsystem {name: $subsystem})
                MERGE (c)-[:PART_OF]->(s)
                """,
                name=component.name,
                description=component.description,
                subsystem=component.subsystem,
            )
        for anomaly in ontology.anomaly_types():
            self._run("MERGE (:AnomalyType {name: $name})", name=anomaly)

        for cause in ontology.ROOT_CAUSES:
            self._run(
                """
                MERGE (r:RootCause {name: $name})
                SET r.prior = $prior,
                    r.subsystem = $subsystem,
                    r.description = $description,
                    r.recovery_hint = $recovery_hint
                WITH r
                MATCH (c:Component {name: $component})
                MERGE (r)-[:ORIGINATES_IN]->(c)
                """,
                name=cause.name,
                prior=cause.prior,
                subsystem=cause.subsystem,
                description=cause.description,
                recovery_hint=cause.recovery_hint,
                component=cause.component,
            )
        for mechanism in ontology.MECHANISMS:
            self._run(
                "MERGE (m:Mechanism {name: $name}) "
                "SET m.subsystem = $subsystem, m.description = $description",
                name=mechanism.name,
                subsystem=mechanism.subsystem,
                description=mechanism.description,
            )
        for symptom in ontology.SYMPTOMS:
            self._run(
                "MERGE (s:Symptom {name: $name}) "
                "SET s.channel = $channel, s.subsystem = $subsystem, "
                "s.description = $description",
                name=symptom.name,
                channel=symptom.channel,
                subsystem=symptom.subsystem,
                description=symptom.description,
            )

        for edge in ontology.CAUSES:
            self._run(
                """
                MATCH (a {name: $source})
                MATCH (b {name: $target})
                MERGE (a)-[c:CAUSES]->(b)
                SET c.strength = $strength, c.note = $note
                """,
                source=edge.source,
                target=edge.target,
                strength=edge.strength,
                note=edge.note,
            )
        for link in ontology.INDICATES:
            self._run(
                """
                MATCH (s:Symptom {name: $symptom})
                MATCH (a:AnomalyType {name: $anomaly_type})
                MERGE (s)-[i:INDICATES]->(a)
                SET i.strength = $strength
                """,
                symptom=link.symptom,
                anomaly_type=link.anomaly_type,
                strength=link.strength,
            )
        for pattern in ontology.EVENT_PATTERNS:
            self._run(
                """
                MERGE (e:EventPattern {kind: $kind, keyword: $keyword})
                SET e.weight = $weight
                WITH e
                MATCH (r:RootCause {name: $root_cause})
                MERGE (r)-[:EVIDENCED_BY]->(e)
                """,
                kind=pattern.kind,
                keyword=pattern.keyword,
                weight=pattern.weight,
                root_cause=pattern.root_cause,
            )
        for incident in ontology.INCIDENTS:
            self._run(
                """
                MERGE (i:Incident {incident_id: $incident_id})
                SET i.anomaly_type = $anomaly_type,
                    i.resolution = $resolution,
                    i.outcome = $outcome
                WITH i
                MATCH (r:RootCause {name: $root_cause})
                MERGE (i)-[:ATTRIBUTED_TO]->(r)
                """,
                incident_id=incident.incident_id,
                anomaly_type=incident.anomaly_type,
                resolution=incident.resolution,
                outcome=incident.outcome,
                root_cause=incident.root_cause,
            )

        return self.counts()

    def counts(self) -> dict[str, int]:
        rows = self._run(
            "MATCH (n) UNWIND labels(n) AS label "
            "RETURN label, count(*) AS count ORDER BY label"
        )
        counts = {row["label"]: int(row["count"]) for row in rows}
        edges = self._run(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY type"
        )
        for row in edges:
            counts[f"[:{row['type']}]"] = int(row["count"])
        return counts

    def wipe(self) -> None:
        """Remove every VYOMA node. Used by tests, never by the pipeline."""
        self._run("MATCH (n) DETACH DELETE n")

    # ----------------------------------------------------------------------
    # Traversal
    # ----------------------------------------------------------------------
    def paths_for_anomaly(
        self, anomaly_type: str, max_hops: int = MAX_CAUSAL_HOPS
    ) -> list[CausalPath]:
        """Every root-cause chain that could explain this anomaly type.

        The variable-length match is what makes this a causal traversal rather
        than a lookup: a fault two mechanisms away from the observed symptom is
        returned with the intermediate steps that connect it, including chains
        that cross subsystem boundaries.
        """
        query = f"""
        MATCH (a:AnomalyType {{name: $anomaly_type}})
        MATCH (s:Symptom)-[i:INDICATES]->(a)
        MATCH path = (r:RootCause)-[:CAUSES*1..{int(max_hops)}]->(s)
        MATCH (r)-[:ORIGINATES_IN]->(c:Component)
        RETURN r.name          AS root_cause,
               r.subsystem     AS subsystem,
               r.prior         AS prior,
               r.recovery_hint AS recovery_hint,
               c.name          AS component,
               s.name          AS symptom,
               s.channel       AS channel,
               i.strength      AS indicates_strength,
               [n IN nodes(path) | n.name]          AS chain,
               [n IN nodes(path) | head(labels(n))] AS chain_labels,
               [rel IN relationships(path) | rel.strength] AS strengths
        ORDER BY root_cause, symptom, size(strengths)
        """
        rows = self._run(query, anomaly_type=anomaly_type)
        return [
            CausalPath(
                root_cause=row["root_cause"],
                subsystem=row["subsystem"],
                component=row["component"],
                prior=float(row["prior"]),
                recovery_hint=row["recovery_hint"],
                symptom=row["symptom"],
                channel=row["channel"],
                indicates_strength=float(row["indicates_strength"]),
                chain=list(row["chain"]),
                chain_labels=list(row["chain_labels"]),
                strengths=[float(s) for s in row["strengths"]],
            )
            for row in rows
        ]

    def event_patterns_for(self, root_causes: list[str]) -> dict[str, list[dict]]:
        rows = self._run(
            """
            MATCH (r:RootCause)-[:EVIDENCED_BY]->(e:EventPattern)
            WHERE r.name IN $root_causes
            RETURN r.name AS root_cause, e.kind AS kind,
                   e.keyword AS keyword, e.weight AS weight
            ORDER BY root_cause, keyword
            """,
            root_causes=root_causes,
        )
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(row["root_cause"], []).append(
                {
                    "kind": row["kind"],
                    "keyword": row["keyword"],
                    "weight": float(row["weight"]),
                }
            )
        return grouped

    def incidents_for(self, root_causes: list[str]) -> list[dict]:
        return self._run(
            """
            MATCH (i:Incident)-[:ATTRIBUTED_TO]->(r:RootCause)
            WHERE r.name IN $root_causes
            RETURN i.incident_id AS incident_id,
                   i.anomaly_type AS anomaly_type,
                   i.resolution   AS resolution,
                   i.outcome      AS outcome,
                   r.name         AS root_cause
            ORDER BY incident_id
            """,
            root_causes=root_causes,
        )

    def edge_exists(self, source: str, target: str, relation: str) -> bool:
        """Whether a specific edge is really in the graph.

        Used by the gate test to prove that a reported causal chain was read from
        the database rather than assembled in Python.
        """
        rows = self._run(
            f"MATCH (a {{name: $source}})-[:{relation}]->(b {{name: $target}}) "
            "RETURN count(*) AS count",
            source=source,
            target=target,
        )
        return bool(rows and rows[0]["count"] > 0)

    def iter_node_names(self) -> Iterator[str]:
        for row in self._run("MATCH (n) WHERE n.name IS NOT NULL RETURN n.name AS name"):
            yield row["name"]
