"""HERMES: build recovery options for a diagnosis, and record how.

    plans = plan(diagnosis, state)          # -> PlanSet
    options = [plan.option for plan in plans.plans]   # -> PROMETHEUS

The planner is a greedy search, not a lookup. For each posture it starts with an
empty plan and repeats: measure how far each remaining tactic would move the
objective, take the best one, run the static constraint checks, and keep it only
if nothing blocks. A tactic that is blocked is dropped from the pool with the
reason recorded, and the search continues with what is left. The loop ends when
the objective is met or no remaining tactic advances it.

Every iteration is written to a trace - what the planner was trying to achieve,
what it tried, what the checks said, whether it kept the step. The trace is the
reason this component can be reviewed at all: a plan that arrives without its
reasoning is indistinguishable from a guess.

Three postures run the same search over different admissible tactics, so the
operator gets a genuine trade-off rather than one plan and two decorations:

    MINIMAL   reversible, low mission impact - least disruption
    DERATE    reversible, may suspend science - accepts mission cost
    PROTECT   anything, including safe mode and irreversible reconfiguration

A posture whose search cannot meet the objective is not offered. It is recorded
as unmet with its trace, because "no low-impact plan exists for this fault" is
information an operator needs, and a plan that does not achieve its objective is
worse than an honest gap.

What HERMES does not do: decide whether a plan is safe. Its checks are static
algebra and cannot see a transient. Every option goes to PROMETHEUS, and options
that pass every check here are still rejected there - which is the intended
behaviour, not a failure of this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import schemas
from hermes import constraints, narrative, playbook
from prometheus import actions
from prometheus.agent import SpacecraftState


@dataclass(frozen=True)
class Posture:
    """An admissibility filter over tactics, expressing an operator preference.

    ``objective_scale`` is how much of the objective the posture insists on. A
    protective posture aims past the target to buy margin, which is what makes it
    a genuinely different plan rather than the same plan relabelled: without it
    every posture stops at the first satisfying set and the operator is offered
    one option three times.
    """

    key: str
    label: str
    max_mission_impact: float
    allow_irreversible: bool
    objective_scale: float = 1.0

    def admits(self, action: str) -> bool:
        profile = playbook.profile(action)
        if not profile.reversible and not self.allow_irreversible:
            return False
        return profile.mission_impact <= self.max_mission_impact


POSTURES: tuple[Posture, ...] = (
    Posture("MINIMAL", "Minimal intervention", 0.35, False, 1.0),
    Posture("DERATE", "Derate the mission", 0.95, False, 1.0),
    Posture("PROTECT", "Protect the spacecraft", 1.0, True, 1.5),
)

# Mission impact used as the denominator when ranking tactics by value for money.
# Floored so a zero-impact tactic does not divide by zero and dominate outright.
MIN_IMPACT_DENOMINATOR = 0.05


@dataclass(frozen=True)
class TraceEntry:
    """One reason-act-observe cycle of the search."""

    iteration: int
    thought: str
    tried: str
    observation: str
    accepted: bool
    progress: float


@dataclass
class Plan:
    posture: Posture
    option: schemas.RecoveryOption
    objective_key: str
    objective_target: float
    objective_achieved: float
    objective_met: bool
    trace: list[TraceEntry]
    advisories: list[constraints.Finding]
    dropped: list[tuple[str, str]]
    definitive_fix: str | None

    @property
    def step_actions(self) -> list[str]:
        return [step.action for step in self.option.steps]


@dataclass
class PlanSet:
    """Everything HERMES produced for one diagnosis, offered and not."""

    satellite_id: str
    root_cause: str
    anomaly_type: str
    plans: list[Plan] = field(default_factory=list)
    unmet: list[Plan] = field(default_factory=list)
    planned: bool = True
    # True when every offered plan falls short of its objective, so the operator
    # is choosing a containment action and not a fix.
    shortfall: bool = False
    reason: str = ""

    @property
    def options(self) -> list[schemas.RecoveryOption]:
        return [plan.option for plan in self.plans]


def _risk_level(step_actions: list[str]) -> str:
    """Operational risk to the *mission*, derived from the steps themselves.

    This field is not a safety verdict. Entering safe mode is the safest thing
    this system can do for the spacecraft and still scores HIGH here, because it
    stops the mission for its duration. Spacecraft safety is PROMETHEUS's
    verdict, and conflating the two would let a planner advertise a dangerous
    plan as low risk.
    """
    if not step_actions:
        return "LOW"
    profiles = [playbook.profile(action) for action in step_actions]
    impact = max(profile.mission_impact for profile in profiles)
    irreversible = any(not profile.reversible for profile in profiles)
    if irreversible or impact >= 0.7:
        return "HIGH"
    if impact >= 0.3:
        return "MEDIUM"
    return "LOW"


def _build_steps(step_actions: list[str]) -> list[schemas.RecoveryStep]:
    steps: list[schemas.RecoveryStep] = []
    for index, action in enumerate(step_actions, start=1):
        effect = actions.resolve(action)
        steps.append(
            schemas.RecoveryStep(
                step_id=f"S{index}",
                action=action,
                target_subsystem=effect.subsystem,
                expected_response=narrative.expected_response(action),
            )
        )
    return steps


def _search(
    book: playbook.Playbook,
    posture: Posture,
    state: SpacecraftState,
    cooling_required: bool,
) -> tuple[list[str], list[TraceEntry], list[tuple[str, str]], list[constraints.Finding]]:
    """Greedy search for the fewest steps that meet the objective.

    Returns the accepted actions, the trace, the (action, reason) pairs dropped
    by the constraint checks, and any advisory findings carried forward.
    """
    pool = [tactic for tactic in book.tactics if posture.admits(tactic.action)]
    goal = book.objective.target * posture.objective_scale
    chosen: list[str] = []
    trace: list[TraceEntry] = []
    dropped: list[tuple[str, str]] = []
    advisories: list[constraints.Finding] = []
    iteration = 0

    while pool:
        current = _measure(book, chosen)
        if current >= goal:
            break

        # Marginal gain, recomputed every iteration: what each remaining tactic
        # would add on top of what is already chosen. Effects superpose and some
        # overlap, so a tactic's value depends on its company.
        gains = [
            (_measure(book, [*chosen, tactic.action]) - current, tactic)
            for tactic in pool
        ]
        gains = [(gain, tactic) for gain, tactic in gains if gain > 1e-9]
        if not gains:
            iteration += 1
            trace.append(
                TraceEntry(
                    iteration=iteration,
                    thought=(
                        f"{current:.1f} of {goal:.1f} {book.objective.unit} achieved; "
                        "looking for a tactic that adds more"
                    ),
                    tried="(none)",
                    observation=(
                        "no remaining admissible tactic advances the objective; "
                        "search exhausted"
                    ),
                    accepted=False,
                    progress=current,
                )
            )
            break

        # Value for money, not raw gain. Ranking by gain alone reaches for the
        # biggest lever available and would offer an operator a payload shutdown
        # where shedding a bus load achieves the same thing; dividing by mission
        # impact prefers the cheapest tactic that does the job. Ties go to the
        # larger absolute gain, so the plan finishes in fewer uplinks, then to the
        # lower impact and the name, which keeps the search reproducible rather
        # than dependent on declaration order.
        gain, tactic = min(
            gains,
            key=lambda item: (
                -item[0] / max(
                    playbook.profile(item[1].action).mission_impact,
                    MIN_IMPACT_DENOMINATOR,
                ),
                -item[0],
                playbook.profile(item[1].action).mission_impact,
                item[1].action,
            ),
        )

        iteration += 1
        candidate = [*chosen, tactic.action]
        findings = constraints.check_all(candidate, state, cooling_required)
        blockers = constraints.blocking(findings)

        thought = (
            f"{current:.1f} of {goal:.1f} {book.objective.unit} achieved; "
            f"{tactic.action} would add {gain:.1f}"
        )

        if blockers:
            reason = blockers[0].detail
            pool = [item for item in pool if item.action != tactic.action]
            dropped.append((tactic.action, reason))
            trace.append(
                TraceEntry(
                    iteration=iteration,
                    thought=thought,
                    tried=tactic.action,
                    observation=f"rejected by {blockers[0].check}: {reason}",
                    accepted=False,
                    progress=current,
                )
            )
            continue

        chosen = candidate
        pool = [item for item in pool if item.action != tactic.action]
        advisories.extend(finding for finding in findings if not finding.blocking)
        achieved = _measure(book, chosen)
        trace.append(
            TraceEntry(
                iteration=iteration,
                thought=thought,
                tried=tactic.action,
                observation=(
                    f"accepted; static checks clear, objective now {achieved:.1f} of "
                    f"{goal:.1f} {book.objective.unit}"
                ),
                accepted=True,
                progress=achieved,
            )
        )

    return chosen, trace, dropped, _dedupe_findings(advisories)


def _aggregate(step_actions: list[str]) -> actions.ActionEffect:
    if not step_actions:
        return actions.ACTION_REGISTRY["NO_OP"]
    return actions.combine([actions.resolve(action) for action in step_actions])


def _measure(book: playbook.Playbook, step_actions: list[str]) -> float:
    """Objective progress, with negative zero normalised away for readable traces."""
    value = book.objective.measure(_aggregate(step_actions))
    return 0.0 if value == 0 else value


def _dedupe_findings(findings: list[constraints.Finding]) -> list[constraints.Finding]:
    seen: set[tuple[str, str]] = set()
    unique: list[constraints.Finding] = []
    for finding in findings:
        key = (finding.check, finding.detail)
        if key in seen:
            continue
        seen.add(key)
        unique.append(finding)
    return unique


def _make_plan(
    book: playbook.Playbook,
    posture: Posture,
    state: SpacecraftState,
    cooling_required: bool,
) -> Plan:
    chosen, trace, dropped, advisories = _search(book, posture, state, cooling_required)
    achieved = _measure(book, chosen)
    met = bool(chosen) and book.objective.met(_aggregate(chosen))

    steps = _build_steps(chosen)
    text = narrative.rationale(
        root_cause=book.root_cause,
        posture_label=posture.label,
        objective=book.objective,
        achieved=achieved,
        step_actions=chosen,
        advisories=advisories,
        rejected=dropped,
        definitive_fix=book.definitive_fix,
        met=met,
    )

    option = schemas.RecoveryOption(
        option_id=f"OPT-{posture.key}",
        name=(
            f"{posture.label}: {book.root_cause}"
            if met
            else f"Containment only ({posture.label}): {book.root_cause}"
        ),
        steps=steps,
        estimated_time=round(
            sum(playbook.profile(action).duration_s for action in chosen), 1
        ),
        risk_level=_risk_level(chosen),  # type: ignore[arg-type]
        subsystems_affected=sorted({step.target_subsystem for step in steps}),
        rationale=narrative.embellish(text, chosen),
    )

    return Plan(
        posture=posture,
        option=option,
        objective_key=book.objective.key,
        objective_target=book.objective.target,
        objective_achieved=round(achieved, 3),
        objective_met=met,
        trace=trace,
        advisories=advisories,
        dropped=dropped,
        definitive_fix=book.definitive_fix,
    )


def plan(
    diagnosis: schemas.CassandraDiagnosis,
    state: SpacecraftState,
    postures: tuple[Posture, ...] = POSTURES,
) -> PlanSet:
    """Build recovery options for a diagnosis.

    Fails closed in two places, both of which matter more than producing output:
    an undiagnosed detection gets no plan, and a root cause with no tactics gets
    no plan. Guessing at either would put an unfounded command sequence in front
    of an operator with a diagnosis-shaped justification attached.
    """
    if not diagnosis.diagnosed or not diagnosis.candidates:
        return PlanSet(
            satellite_id=diagnosis.satellite_id,
            root_cause="",
            anomaly_type=diagnosis.anomaly_type,
            planned=False,
            reason=(
                "CASSANDRA did not name a root cause, so there is nothing to plan "
                "against. HERMES will not propose commands for an undiagnosed "
                "anomaly."
            ),
        )

    leader = diagnosis.candidates[0]
    book = playbook.playbook_for(leader.root_cause)
    if book is None:
        return PlanSet(
            satellite_id=diagnosis.satellite_id,
            root_cause=leader.root_cause,
            anomaly_type=diagnosis.anomaly_type,
            planned=False,
            reason=(
                f"No tactics are defined for {leader.root_cause}. Extend "
                "hermes/playbook.py; HERMES will not improvise a command sequence."
            ),
        )

    cooling_required = constraints.cooling_required(state)
    result = PlanSet(
        satellite_id=diagnosis.satellite_id,
        root_cause=leader.root_cause,
        anomaly_type=diagnosis.anomaly_type,
    )

    # Identical step lists across postures are one option, not several. Padding
    # the count with duplicates would fake a choice the operator does not have.
    seen_steps: dict[tuple[str, ...], str] = {}
    for posture in postures:
        candidate = _make_plan(book, posture, state, cooling_required)
        if not candidate.objective_met:
            result.unmet.append(candidate)
            continue
        signature = tuple(candidate.step_actions)
        if signature in seen_steps:
            continue
        seen_steps[signature] = posture.key
        result.plans.append(candidate)

    if result.plans:
        return result

    # Nothing met the objective. Withholding every option would be the wrong kind
    # of caution: a partial mitigation assembled from real tactics is not a
    # fabrication, and a pack climbing through 33 C is not helped by silence. So
    # the best partial plan is offered, labelled as containment only, with the
    # shortfall stated in its name and its rationale. What HERMES still refuses to
    # do is claim the objective was met.
    best = max(
        (candidate for candidate in result.unmet if candidate.step_actions),
        key=lambda candidate: (candidate.objective_achieved, -len(candidate.step_actions)),
        default=None,
    )
    if best is None:
        result.planned = False
        result.reason = (
            f"No admissible tactic advances the objective for {leader.root_cause} "
            f"from the current state. Dropped: "
            + (
                "; ".join(
                    sorted({reason for plan in result.unmet for _, reason in plan.dropped})
                )
                or "no tactic was applicable at all"
            )
        )
        return result

    result.plans.append(best)
    # Drop any posture whose search landed on the same steps; reporting one plan
    # as both offered and withheld reads like a contradiction.
    signature = tuple(best.step_actions)
    result.unmet = [
        candidate
        for candidate in result.unmet
        if tuple(candidate.step_actions) != signature
    ]
    result.shortfall = True
    result.reason = (
        f"No posture reaches the {best.objective_target:.1f} "
        f"{playbook.PLAYBOOKS[leader.root_cause].objective.unit} objective for "
        f"{leader.root_cause} from this state. The best available plan reaches "
        f"{best.objective_achieved:.1f} and is offered as containment only."
    )
    return result
