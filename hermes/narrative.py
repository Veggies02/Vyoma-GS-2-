"""Turn a finished plan into prose an operator can act on.

The text is assembled from the plan's own recorded facts - the objective, the
steps chosen, what the constraint checks said, the residual gap where the
command set cannot fix the fault. Nothing here decides anything; by the time
this module runs, every step is already fixed.

That ordering is the safeguard. A language model writing this paragraph can
mislead an operator, which is bad, but a language model *choosing the steps*
could command the spacecraft, which is unacceptable. So synthesis is downstream
of planning by construction and has no channel back into it.

On the language model: the deterministic template below is the shipping path,
not a degraded mode. It runs with no API key, no network, and no variance
between runs, which is what makes a recovery plan reviewable. ``embellish`` marks
where a model could later improve the wording; it is deliberately not wired to a
provider yet, because an unverifiable call in the middle of the recovery path is
worth less than a plain sentence that always works. Its contract, if it is ever
wired: it may rewrite prose only, it must be handed the step list purely as
context, and its output must be discarded if it names any command that is not in
the plan it was given.
"""

from __future__ import annotations

from hermes import constraints, playbook
from prometheus import actions

# Approximate reading order for an operator under time pressure: what is wrong,
# what this plan does about it, what it costs, what it does not fix.


def expected_response(action: str) -> str:
    """What telemetry should do if a step works, in physical terms.

    Built from the registry's own effect numbers, so a step cannot advertise a
    response the twin will not reproduce.
    """
    effect = actions.resolve(action)
    changes: list[str] = []
    if effect.heater_delta_w:
        verb = "rises" if effect.heater_delta_w > 0 else "falls"
        changes.append(f"heater power {verb} by {abs(effect.heater_delta_w):.0f} W")
    if effect.load_delta_w:
        verb = "rises" if effect.load_delta_w > 0 else "falls"
        changes.append(f"bus load {verb} by {abs(effect.load_delta_w):.0f} W")
    if effect.internal_heat_delta_w:
        verb = "rises" if effect.internal_heat_delta_w > 0 else "falls"
        changes.append(
            f"internal dissipation {verb} by {abs(effect.internal_heat_delta_w):.0f} W"
        )
    if effect.wheel_desaturate:
        changes.append("wheel speed decreases as momentum transfers to the torquers")
    if effect.commanded_slew_deg_s:
        changes.append(f"body rate commands to {effect.commanded_slew_deg_s:.3f} deg/s")
    if effect.torque_authority < 1.0:
        changes.append(
            f"available wheel torque drops to {effect.torque_authority:.0%} of nominal"
        )
    if not changes:
        changes.append("configuration holds with no commanded change")
    return "; ".join(changes)


def rationale(
    root_cause: str,
    posture_label: str,
    objective: playbook.Objective,
    achieved: float,
    step_actions: list[str],
    advisories: list[constraints.Finding],
    rejected: list[tuple[str, str]],
    definitive_fix: str | None,
    met: bool = True,
) -> str:
    """One paragraph explaining why this plan, and what it does not do.

    ``rejected`` is the list of (action, reason) pairs the planner tried and
    dropped. Including them matters: an operator reviewing a recovery plan needs
    to know the obvious action was considered and why it was not taken, or they
    will ask for it.
    """
    parts: list[str] = []

    if met:
        parts.append(
            f"• Objective: {posture_label}. Addresses {root_cause} by "
            f"{objective.description.lower()}: reaches {achieved:.1f} "
            f"{objective.unit} against a target of {objective.target:.1f} "
            f"{objective.unit}."
        )
    else:
        parts.append(
            f"• Objective: {posture_label}, CONTAINMENT ONLY. This plan does not meet its "
            f"objective: {objective.description.lower()} reaches {achieved:.1f} "
            f"{objective.unit} against a target of {objective.target:.1f} "
            f"{objective.unit}, a shortfall of "
            f"{objective.target - achieved:.1f} {objective.unit}. It is offered "
            "because it is the best the available command set can do from this "
            "state, not because it resolves the fault."
        )

    if step_actions:
        intents = {
            tactic.action: tactic.intent
            for book in [playbook.playbook_for(root_cause)]
            if book
            for tactic in book.tactics
        }
        reasons = [
            f"{action} ({intents.get(action, 'no recorded intent').rstrip('.')})"
            for action in step_actions
        ]
        parts.append("• Steps: " + "; ".join(reasons) + ".")

    if rejected:
        dropped = "; ".join(f"{action} - {reason}" for action, reason in rejected)
        parts.append(f"• Considered & Dropped: {dropped}.")

    if advisories:
        parts.append(
            "• Noted: " + "; ".join(finding.detail for finding in advisories) + "."
        )

    if definitive_fix:
        parts.append(f"• Limitations: {definitive_fix}")

    parts.append(
        "• Validation: Static checks only; the twin verdict on this option is authoritative for "
        "spacecraft safety."
    )
    return "\n".join(parts)


def embellish(text: str, allowed_actions: list[str]) -> str:
    """Hook for optional LLM rewriting. Currently the identity function.

    Kept as a named seam so that wiring a model later is a one-function change
    with an obvious place for the output check, rather than an edit threaded
    through the planner. See the module docstring for the contract it must meet.
    """
    del allowed_actions
    return text
