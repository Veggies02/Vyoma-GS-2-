"""CASSANDRA: rank root causes for a detection and explain the ranking.

The graph supplies candidate chains; this module decides which of them the
evidence supports. Scoring is deliberately arithmetic and fully recorded rather
than delegated to a language model, for three reasons: the same detection must
always produce the same diagnosis, every number must be traceable to a factor an
engineer can argue with, and an LLM asked to name a root cause will happily
invent one that is not in the graph.

    diagnosis = diagnose(detection, event_log, graph)

A candidate's score multiplies four factors, each answering a different question:

    prior              how common is this fault
    path_strength      how reliably does it propagate to this symptom
    indicates_strength how strongly does that symptom point at this anomaly type
    observation        how strongly did ARGUS actually flag that symptom's channel

then multiplies by an evidence factor for corroborating event log entries.
Confidence is each candidate's share of the total, so it is a ranking weight and
not a probability - `RootCauseCandidate.confidence` says so in the schema.

If no path in the graph explains the detection, the result is `diagnosed=False`
with an empty chain. That is the fail-closed case, and it matters: a diagnosis
invented for an unmodelled fault would be handed to planning and validated
against a twin as if it were real.
"""

from __future__ import annotations

from dataclasses import dataclass

import schemas
from cassandra import ontology
from cassandra.graph import CausalGraph, CausalPath

# A symptom whose channel ARGUS did not flag is not ruled out - ARGUS watches a
# handful of channels and a real fault often shows on one of them first - but it
# is weaker evidence than a channel that did fire.
UNOBSERVED_CHANNEL_WEIGHT = 0.15

# How much a corroborating event log entry can raise a candidate. Capped so that
# the command log cannot by itself overturn the physics of the causal chain: log
# text is operator- and firmware-generated and is the least reliable input here.
MAX_EVIDENCE_MULTIPLIER = 2.5

# Candidates below this share of the leader are dropped from the report. Without
# it the output is a wall of near-zero possibilities that buries the answer.
MIN_RELATIVE_SCORE = 0.02

MAX_CANDIDATES = 6


@dataclass(frozen=True)
class _ScoredCandidate:
    path: CausalPath
    score: float
    observation: float
    evidence_multiplier: float
    evidence: list[schemas.EventLogEvidence]


def _normalised_channel_errors(channel_errors: dict[str, float]) -> dict[str, float]:
    """Scale ARGUS errors to [0, 1] by the largest of them.

    Relative rather than absolute: error magnitudes are per-channel and not
    comparable across channels, so the question this can answer is "which channel
    fired hardest in this detection", which is exactly what the ranking needs.
    """
    if not channel_errors:
        return {}
    largest = max(abs(value) for value in channel_errors.values())
    if largest <= 0.0:
        return {channel: 0.0 for channel in channel_errors}
    return {
        channel: min(1.0, abs(value) / largest) for channel, value in channel_errors.items()
    }


def _match_events(
    patterns: list[dict],
    event_log: list[schemas.EventLogEntry],
) -> tuple[float, list[schemas.EventLogEvidence]]:
    """Find event log entries corroborating a candidate.

    Each log entry contributes at most once, at the weight of the strongest
    pattern it matches. Both halves of that rule matter for honest scoring: ten
    identical failed heater commands are one piece of evidence about a stuck
    relay, and a single line reading "HEATER_OFF rejected: relay unchanged"
    matches both the HEATER and RELAY signatures but is still only one
    observation, not two.
    """
    if not patterns or not event_log:
        return 1.0, []

    evidence: list[schemas.EventLogEvidence] = []
    counted: dict[tuple[str, str], float] = {}

    for entry in event_log:
        detail = entry.detail.upper()
        matching = [
            pattern
            for pattern in patterns
            if pattern["kind"] == entry.kind
            and pattern["keyword"].upper() in detail
        ]
        if not matching:
            continue
        best = max(matching, key=lambda pattern: pattern["weight"])

        evidence.append(
            schemas.EventLogEvidence(
                timestamp=entry.timestamp,
                kind=entry.kind,
                detail=entry.detail,
                matched_keyword=best["keyword"],
            )
        )
        counted[(entry.kind, best["keyword"])] = float(best["weight"])

    multiplier = min(MAX_EVIDENCE_MULTIPLIER, 1.0 + sum(counted.values()))
    return multiplier, evidence


def _best_paths(paths: list[CausalPath]) -> dict[tuple[str, str], CausalPath]:
    """Keep the strongest chain per (root cause, symptom) pair.

    A cause can reach one symptom by several routes. Summing them would reward a
    densely connected node for its connectivity, so the most likely single
    explanation is used instead.
    """
    best: dict[tuple[str, str], CausalPath] = {}
    for path in paths:
        key = (path.root_cause, path.symptom)
        current = best.get(key)
        if current is None or path.path_strength > current.path_strength:
            best[key] = path
    return best


def _to_links(path: CausalPath, anomaly_type: str) -> list[schemas.CausalLink]:
    """Render a database path as the locked CausalLink wire format.

    The chain runs root cause -> mechanisms -> symptom over CAUSES edges, then one
    INDICATES edge from the symptom to the anomaly type ARGUS reported. Every link
    corresponds to a relationship that exists in the graph, which the gate test
    verifies edge by edge.
    """
    links = [
        schemas.CausalLink(
            source=path.chain[index],
            relation="CAUSES",
            target=path.chain[index + 1],
            subsystem=path.subsystem,  # type: ignore[arg-type]
        )
        for index in range(len(path.chain) - 1)
    ]
    links.append(
        schemas.CausalLink(
            source=path.symptom,
            relation="INDICATES",
            target=anomaly_type,
            subsystem=path.subsystem,  # type: ignore[arg-type]
        )
    )
    return links


def _summarise(
    candidate: schemas.RootCauseCandidate, detection: schemas.ArgusDetection
) -> str:
    """A sentence an operator can read, built from the chain that produced it."""
    if candidate.causal_chain:
        steps = [link.source for link in candidate.causal_chain]
        steps.append(candidate.causal_chain[-1].target)
    else:
        steps = [candidate.root_cause]
    readable = " -> ".join(steps)
    evidence_note = (
        f"Corroborated by {len(candidate.event_log_evidence)} event log "
        f"entr{'y' if len(candidate.event_log_evidence) == 1 else 'ies'}."
        if candidate.event_log_evidence
        else "No corroborating event log entries; ranked on physics and priors alone."
    )
    parts = [
        f"• Finding: {detection.anomaly_type} on {detection.satellite_id} is most consistent with {candidate.root_cause} in {candidate.subsystem} ({candidate.description}).",
        f"• Confidence: {candidate.confidence:.2f}",
        f"• Causal Path: {readable} ({candidate.hops} hops)",
        f"• Evidence: {evidence_note}"
    ]
    return "\n".join(parts)


def diagnose(
    detection: schemas.ArgusDetection,
    event_log: list[schemas.EventLogEntry],
    graph: CausalGraph,
    max_candidates: int = MAX_CANDIDATES,
) -> schemas.CassandraDiagnosis:
    """Diagnose one ARGUS detection against the causal graph."""
    paths = graph.paths_for_anomaly(detection.anomaly_type)

    if not paths:
        return schemas.CassandraDiagnosis(
            satellite_id=detection.satellite_id,
            anomaly_type=detection.anomaly_type,
            timestamp=detection.timestamp,
            candidates=[],
            causal_chain=[],
            event_log_evidence=[],
            similar_incidents=[],
            root_cause_summary=(
                f"No causal path in the graph explains {detection.anomaly_type}. "
                "CASSANDRA is not naming a root cause. Extend cassandra/ontology.py "
                "before this anomaly type can be diagnosed."
            ),
            diagnosed=False,
            graph_paths_considered=0,
        )

    observations = _normalised_channel_errors(detection.channel_errors)
    best_paths = _best_paths(paths)
    root_cause_names = sorted({path.root_cause for path in best_paths.values()})
    patterns_by_cause = graph.event_patterns_for(root_cause_names)

    scored: list[_ScoredCandidate] = []
    for path in best_paths.values():
        observation = observations.get(path.channel, UNOBSERVED_CHANNEL_WEIGHT)
        base = (
            path.prior
            * path.path_strength
            * path.indicates_strength
            * max(observation, 0.0)
        )
        if base <= 0.0:
            continue
        multiplier, evidence = _match_events(
            patterns_by_cause.get(path.root_cause, []), event_log
        )
        scored.append(
            _ScoredCandidate(
                path=path,
                score=base * multiplier,
                observation=observation,
                evidence_multiplier=multiplier,
                evidence=evidence,
            )
        )

    # One candidate per root cause: keep its strongest symptom route.
    strongest: dict[str, _ScoredCandidate] = {}
    for item in scored:
        current = strongest.get(item.path.root_cause)
        if current is None or item.score > current.score:
            strongest[item.path.root_cause] = item

    ranked = sorted(
        strongest.values(),
        # Name breaks ties so the ranking is stable rather than dependent on the
        # order the database happened to return rows in.
        key=lambda item: (-item.score, item.path.root_cause),
    )
    total = sum(item.score for item in ranked)

    candidates: list[schemas.RootCauseCandidate] = []
    for item in ranked:
        confidence = item.score / total if total > 0 else 0.0
        if candidates and item.score < MIN_RELATIVE_SCORE * ranked[0].score:
            break
        cause = ontology.root_cause(item.path.root_cause)
        candidates.append(
            schemas.RootCauseCandidate(
                root_cause=item.path.root_cause,
                description=cause.description,
                subsystem=item.path.subsystem,  # type: ignore[arg-type]
                component=item.path.component,
                confidence=round(confidence, 6),
                score=round(item.score, 8),
                causal_chain=_to_links(item.path, detection.anomaly_type),
                symptom=item.path.symptom,
                channel=item.path.channel,
                hops=item.path.hops,
                recovery_hint=item.path.recovery_hint,
                event_log_evidence=item.evidence,
                score_terms={
                    "prior": round(item.path.prior, 6),
                    "path_strength": round(item.path.path_strength, 6),
                    "indicates_strength": round(item.path.indicates_strength, 6),
                    "observation": round(item.observation, 6),
                    "evidence_multiplier": round(item.evidence_multiplier, 6),
                },
            )
        )
        if len(candidates) >= max_candidates:
            break

    leader = candidates[0]
    incident_rows = graph.incidents_for([leader.root_cause])
    similar = [
        schemas.SimilarIncident(
            incident_id=row["incident_id"],
            anomaly_type=row["anomaly_type"],
            resolution=row["resolution"],
            # Precedent is only cited for the leading cause, so similarity
            # reflects whether the historical anomaly type also matches.
            similarity=round(
                leader.confidence
                * (1.0 if row["anomaly_type"] == detection.anomaly_type else 0.6),
                6,
            ),
        )
        for row in incident_rows
    ]

    return schemas.CassandraDiagnosis(
        satellite_id=detection.satellite_id,
        anomaly_type=detection.anomaly_type,
        timestamp=detection.timestamp,
        candidates=candidates,
        causal_chain=leader.causal_chain,
        event_log_evidence=leader.event_log_evidence,
        similar_incidents=similar,
        root_cause_summary=_summarise(leader, detection),
        diagnosed=True,
        graph_paths_considered=len(paths),
    )
