"""Gate tests for CASSANDRA.

These check the claims made for the diagnosis stage, and they are written to fail
if any of them stops being true:

    the traversal is a real multi-hop graph query, not a symptom -> cause lookup
    every reported link is an edge that exists in Neo4j
    event log evidence measurably changes the ranking
    an unexplained detection is refused rather than guessed at
    the same detection always yields the same diagnosis

The tests that need the database are marked `needs_neo4j` and skip when it is not
running, so the suite stays usable offline. The gate itself is only satisfied when
they run: `docker compose up -d neo4j && python scripts/seed_cassandra.py`.
"""

from __future__ import annotations

import pytest

import schemas
from cassandra import agent, ontology, scenarios
from cassandra.graph import MAX_CAUSAL_HOPS, CausalGraph, GraphError


@pytest.fixture(scope="module")
def graph() -> CausalGraph:
    """A live, seeded graph. Seeding is idempotent, so this is safe to repeat."""
    try:
        connection = CausalGraph.from_env()
    except GraphError as exc:
        pytest.skip(f"Neo4j unavailable: {exc}")
    connection.seed()
    yield connection
    connection.close()


class _EmptyGraph:
    """A graph that explains nothing, for exercising the fail-closed branch.

    `AnomalyType` is a closed Literal whose every member is modelled, so an
    unmodelled anomaly type cannot be constructed through the schema. This stands
    in for the real situation the branch exists for: a detection arrives that the
    ontology has no chain for.
    """

    def paths_for_anomaly(self, anomaly_type: str, max_hops: int = MAX_CAUSAL_HOPS) -> list:
        return []

    def event_patterns_for(self, root_causes: list[str]) -> dict[str, list[dict]]:
        return {}

    def incidents_for(self, root_causes: list[str]) -> list[dict]:
        return []


def _detection(anomaly_type: str, channel_errors: dict[str, float]) -> schemas.ArgusDetection:
    return schemas.ArgusDetection(
        satellite_id="VYOMA-1",
        anomaly_type=anomaly_type,  # type: ignore[arg-type]
        confidence=0.9,
        severity="HIGH",
        channel_errors=channel_errors,
        timestamp="2026-03-01T00:00:00Z",
    )


# --------------------------------------------------------------------------
# The ontology, independent of the database
# --------------------------------------------------------------------------
def test_ontology_is_internally_consistent() -> None:
    """Every edge references a declared node, and priors are probabilities."""
    assert ontology.validate() == []


def test_every_anomaly_type_in_the_wire_schema_is_modelled() -> None:
    """A detection ARGUS can emit must be one CASSANDRA can explain.

    Without this, an anomaly type could be added to the schema and silently
    fail closed in production for want of a single INDICATES edge.
    """
    from typing import get_args

    modelled = set(ontology.anomaly_types())
    declared = set(get_args(schemas.AnomalyType))
    assert declared <= modelled, f"unmodelled anomaly types: {sorted(declared - modelled)}"


# --------------------------------------------------------------------------
# Fail-closed, no database required
# --------------------------------------------------------------------------
@pytest.mark.gate
def test_unexplainable_detection_is_refused_not_guessed() -> None:
    diagnosis = agent.diagnose(
        _detection("BATT_THERMAL", {"battery_temp": 0.9}), [], _EmptyGraph()  # type: ignore[arg-type]
    )
    assert diagnosis.diagnosed is False
    assert diagnosis.candidates == []
    assert diagnosis.causal_chain == []
    assert diagnosis.similar_incidents == []
    assert diagnosis.graph_paths_considered == 0
    # The summary must say what to do about it, not merely that it failed.
    assert "ontology" in diagnosis.root_cause_summary.lower()


# --------------------------------------------------------------------------
# Traversal depth and provenance
# --------------------------------------------------------------------------
@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_diagnosis_traverses_more_than_one_hop(graph: CausalGraph) -> None:
    """At least one leading candidate is reached through intermediate mechanisms.

    A one-hop-only result would mean the graph is being used as a lookup table,
    which is the thing this component is supposed to be better than.
    """
    depths = []
    for scenario in scenarios.ALL_SCENARIOS:
        diagnosis = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
        assert diagnosis.diagnosed, scenario.name
        depths.append(diagnosis.candidates[0].hops)
    assert max(depths) >= 2, f"no scenario needed a multi-hop chain: {depths}"


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_cross_subsystem_chain_is_reachable(graph: CausalGraph) -> None:
    """An ADCS root cause can explain a COMM symptom, over three hops.

    This is the case a per-subsystem rule table cannot express, so it is worth
    pinning: the fault, the symptom and the subsystems must differ, and the
    chain must pass through mechanisms to get there.
    """
    scenario = scenarios.COMMS_CAUSED_BY_ADCS
    diagnosis = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
    leader = diagnosis.candidates[0]

    assert leader.root_cause == "RC_STAR_TRACKER_BLINDING"
    assert leader.subsystem == "ADCS"
    assert diagnosis.anomaly_type == "COMMS_DEGRADE"
    assert leader.hops >= 3
    assert leader.symptom == "S_SNR_DEGRADATION"


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_every_reported_link_is_a_real_edge_in_the_graph(graph: CausalGraph) -> None:
    """No link is assembled in Python. Each is checked back against Neo4j."""
    checked = 0
    for scenario in scenarios.ALL_SCENARIOS:
        diagnosis = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
        for candidate in diagnosis.candidates:
            assert candidate.causal_chain, f"{scenario.name}: {candidate.root_cause} has no chain"
            for link in candidate.causal_chain:
                assert graph.edge_exists(link.source, link.target, link.relation), (
                    f"{scenario.name}: reported edge is not in the graph: "
                    f"({link.source})-[:{link.relation}]->({link.target})"
                )
                checked += 1
    assert checked > 0


@pytest.mark.needs_neo4j
def test_edge_check_rejects_edges_that_are_not_there(graph: CausalGraph) -> None:
    """Guard the guard.

    `test_every_reported_link_is_a_real_edge_in_the_graph` is only meaningful if
    `edge_exists` can answer no. These three cases are each plausible and each
    absent: two real nodes with no edge between them, a real edge queried
    backwards, and a node that does not exist.
    """
    assert not graph.edge_exists("RC_HEATER_RELAY_STUCK_CLOSED", "S_SNR_DEGRADATION", "CAUSES")
    assert not graph.edge_exists("S_SNR_DEGRADATION", "M_ANTENNA_BORESIGHT_OFFSET", "CAUSES")
    assert not graph.edge_exists("RC_INVENTED_FAULT", "S_SNR_DEGRADATION", "CAUSES")


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_chains_are_connected_and_end_at_the_detected_anomaly(graph: CausalGraph) -> None:
    """Each chain starts at its root cause, is contiguous, and ends at the anomaly."""
    for scenario in scenarios.ALL_SCENARIOS:
        diagnosis = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
        for candidate in diagnosis.candidates:
            chain = candidate.causal_chain
            assert chain[0].source == candidate.root_cause
            assert chain[-1].relation == "INDICATES"
            assert chain[-1].target == diagnosis.anomaly_type
            assert chain[-1].source == candidate.symptom
            for earlier, later in zip(chain, chain[1:]):
                assert earlier.target == later.source, (
                    f"{scenario.name}: broken chain at {earlier.target} -> {later.source}"
                )


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_no_invented_nodes(graph: CausalGraph) -> None:
    """Every name in every chain exists in the graph."""
    known = set(graph.iter_node_names())
    for scenario in scenarios.ALL_SCENARIOS:
        diagnosis = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
        for candidate in diagnosis.candidates:
            for link in candidate.causal_chain:
                assert link.source in known, f"invented node: {link.source}"
                assert link.target in known, f"invented node: {link.target}"


# --------------------------------------------------------------------------
# Event log fusion
# --------------------------------------------------------------------------
@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_event_log_evidence_overturns_a_leading_cause(graph: CausalGraph) -> None:
    """Corroboration must be able to change the answer, not just decorate it.

    Same telemetry both times. Without the log the direct COMM fault leads on
    prior and path strength; two independent ADCS log signatures move the
    three-hop star tracker chain in front of it.
    """
    quiet, corroborated = scenarios.COMMS_CAUSED_BY_ADCS_NO_LOG, scenarios.COMMS_CAUSED_BY_ADCS
    assert quiet.detection.channel_errors == corroborated.detection.channel_errors

    without = agent.diagnose(quiet.detection, list(quiet.event_log), graph)
    with_log = agent.diagnose(corroborated.detection, list(corroborated.event_log), graph)

    assert without.candidates[0].root_cause == "RC_ANTENNA_POINTING_ERROR"
    assert with_log.candidates[0].root_cause == "RC_STAR_TRACKER_BLINDING"
    assert with_log.event_log_evidence, "the leading cause cites no evidence"


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_event_log_evidence_sharpens_a_close_call(graph: CausalGraph) -> None:
    """Where the log agrees with the physics, it must widen the margin.

    The heater pair is a near-tie without the log; a failed heater command should
    make the leader decisive rather than leaving the operator to choose.
    """
    quiet, corroborated = (
        scenarios.HEATER_RELAY_WITHOUT_LOG,
        scenarios.HEATER_RELAY_WITH_LOG,
    )
    assert quiet.detection.channel_errors == corroborated.detection.channel_errors

    without = agent.diagnose(quiet.detection, list(quiet.event_log), graph)
    with_log = agent.diagnose(corroborated.detection, list(corroborated.event_log), graph)

    def margin(diagnosis: schemas.CassandraDiagnosis) -> float:
        candidates = diagnosis.candidates
        return candidates[0].confidence - (
            candidates[1].confidence if len(candidates) > 1 else 0.0
        )

    assert without.candidates[0].root_cause == with_log.candidates[0].root_cause
    assert with_log.candidates[0].confidence > without.candidates[0].confidence
    assert margin(with_log) > margin(without)
    assert not without.event_log_evidence


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_repeated_identical_log_entries_do_not_inflate_confidence(
    graph: CausalGraph,
) -> None:
    """Ten copies of one failed command are one piece of evidence, not ten.

    Without this, an operator retrying a command would drive the diagnosis to
    certainty on a single underlying observation.
    """
    scenario = scenarios.HEATER_RELAY_WITH_LOG
    once = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
    ten_times = agent.diagnose(
        scenario.detection, list(scenario.event_log) * 10, graph
    )

    assert ten_times.candidates[0].root_cause == once.candidates[0].root_cause
    assert ten_times.candidates[0].score == pytest.approx(once.candidates[0].score)


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_event_log_alone_cannot_outrank_physics_without_bound(graph: CausalGraph) -> None:
    """The evidence multiplier is capped, and the cap is honoured."""
    log = [
        schemas.EventLogEntry(
            satellite_id="VYOMA-1",
            timestamp=f"2026-03-01T00:0{index}:00Z",
            kind=pattern.kind,  # type: ignore[arg-type]
            detail=f"{pattern.keyword} reported by fault protection",
        )
        for index, pattern in enumerate(ontology.EVENT_PATTERNS[:9])
    ]
    diagnosis = agent.diagnose(_detection("BATT_THERMAL", {"battery_temp": 0.94}), log, graph)
    for candidate in diagnosis.candidates:
        assert (
            candidate.score_terms["evidence_multiplier"] <= agent.MAX_EVIDENCE_MULTIPLIER
        )


# --------------------------------------------------------------------------
# Ranking integrity
# --------------------------------------------------------------------------
@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_scores_are_reproducible_from_their_recorded_terms(graph: CausalGraph) -> None:
    """The audit trail must actually reconstruct the score it explains."""
    for scenario in scenarios.ALL_SCENARIOS:
        diagnosis = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
        for candidate in diagnosis.candidates:
            terms = candidate.score_terms
            recomputed = (
                terms["prior"]
                * terms["path_strength"]
                * terms["indicates_strength"]
                * terms["observation"]
                * terms["evidence_multiplier"]
            )
            assert recomputed == pytest.approx(candidate.score, rel=1e-3), (
                f"{scenario.name}: {candidate.root_cause} score does not follow "
                "from its recorded terms"
            )


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_candidates_are_ranked_and_confidences_are_shares(graph: CausalGraph) -> None:
    for scenario in scenarios.ALL_SCENARIOS:
        diagnosis = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
        confidences = [candidate.confidence for candidate in diagnosis.candidates]
        assert confidences == sorted(confidences, reverse=True), scenario.name
        # Shares of a total, less any candidate dropped below the reporting floor.
        assert sum(confidences) <= 1.0 + 1e-6
        assert diagnosis.causal_chain == diagnosis.candidates[0].causal_chain
        assert len({c.root_cause for c in diagnosis.candidates}) == len(diagnosis.candidates)


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_diagnosis_is_deterministic(graph: CausalGraph) -> None:
    """Identical input, identical output - including the order of candidates."""
    scenario = scenarios.WHEEL_BEARING
    first = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
    second = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
    assert first.model_dump() == second.model_dump()


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_every_candidate_carries_an_actionable_recovery_hint(graph: CausalGraph) -> None:
    """HERMES plans from these hints, so they must be present and match the cause."""
    for scenario in scenarios.ALL_SCENARIOS:
        diagnosis = agent.diagnose(scenario.detection, list(scenario.event_log), graph)
        for candidate in diagnosis.candidates:
            expected = ontology.root_cause(candidate.root_cause).recovery_hint
            assert candidate.recovery_hint == expected
            assert len(candidate.recovery_hint.split()) >= 3


@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_channel_that_argus_flagged_hardest_is_favoured(graph: CausalGraph) -> None:
    """Which channel fired must steer the ranking.

    The same anomaly type is diagnosed twice with the error concentrated on a
    different channel each time; the leading candidate's symptom channel should
    follow the evidence.
    """
    voltage_led = agent.diagnose(
        _detection("BATT_THERMAL", {"battery_temp": 0.20, "battery_voltage": 0.95}), [], graph
    )
    temp_led = agent.diagnose(
        _detection("BATT_THERMAL", {"battery_temp": 0.95, "battery_voltage": 0.20}), [], graph
    )
    assert voltage_led.candidates[0].channel != temp_led.candidates[0].channel


# --------------------------------------------------------------------------
# Seeding
# --------------------------------------------------------------------------
@pytest.mark.gate
@pytest.mark.needs_neo4j
def test_seeding_is_idempotent(graph: CausalGraph) -> None:
    """Re-seeding updates the model in place instead of duplicating it."""
    before = graph.counts()
    graph.seed()
    assert graph.counts() == before


@pytest.mark.needs_neo4j
def test_all_three_anomaly_types_have_paths(graph: CausalGraph) -> None:
    """Fail-closed must never fire for an anomaly type ARGUS can emit."""
    from typing import get_args

    for anomaly_type in get_args(schemas.AnomalyType):
        assert graph.paths_for_anomaly(anomaly_type), anomaly_type
