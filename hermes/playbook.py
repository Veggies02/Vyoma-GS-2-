"""What HERMES is allowed to do about each root cause, and what it costs.

Three separate things live here, and keeping them apart is the point:

    TACTICS      per root cause, the individual commands that address it, each
                 with the mechanism it acts on
    OBJECTIVES   per root cause, the measurable condition a finished plan must
                 satisfy, so the planner has something to search toward
    PROFILES     per command, its operational cost - mission impact, whether it
                 can be undone, how long it takes

Two rules keep the planner honest, and both are enforced at import so a mistake
here cannot reach an operator:

1. Every action named in a tactic must exist in PROMETHEUS's validated command
   dictionary. HERMES cannot invent a command, and it cannot propose one whose
   physics nothing can simulate.
2. Every registered command must have an operational profile, so a new command
   cannot be added to the registry and silently planned with as if it were free.

Where the real remedy is not a registered spacecraft command - reloading BMS
firmware, selecting a redundant star tracker head, coordinating a frequency
change with the ground segment - the playbook says so in ``definitive_fix``.
HERMES then plans containment and reports the residual gap rather than dressing
a partial mitigation up as a fix. Nine of the thirteen modelled root causes are
in that position, which is a fact about the command set, not a defect to hide.

Profiles and durations are engineering assumptions for a representative smallsat
operation, consistent with the twin parameters in ``prometheus/``. They are not
measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from prometheus import actions

# --------------------------------------------------------------------------
# Operational cost of each command
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OperationalProfile:
    """What a command costs the mission, as opposed to what it does physically.

    ``mission_impact`` is 0.0 for a command an observer would never notice and
    1.0 for one that stops the mission for its duration. ``reversible`` is False
    only where recovery needs a ground decision rather than another command:
    retiring a reaction wheel is a configuration change, not a setting.
    """

    mission_impact: float
    reversible: bool
    duration_s: float


PROFILES: dict[str, OperationalProfile] = {
    "NO_OP": OperationalProfile(0.0, True, 0.0),
    # TCS / EPS load management
    "HEATER_ON": OperationalProfile(0.05, True, 30.0),
    "HEATER_OFF": OperationalProfile(0.10, True, 30.0),
    "HEATER_DUTY_REDUCE": OperationalProfile(0.05, True, 30.0),
    "PAYLOAD_OFF": OperationalProfile(0.90, True, 45.0),
    "PAYLOAD_DUTY_REDUCE": OperationalProfile(0.45, True, 30.0),
    "PAYLOAD_ON": OperationalProfile(0.0, True, 45.0),
    "ENTER_SAFE_MODE": OperationalProfile(1.00, True, 120.0),
    "LOAD_SHED_NONESSENTIAL": OperationalProfile(0.30, True, 60.0),
    "BATTERY_CHARGE_RATE_LIMIT": OperationalProfile(0.10, True, 30.0),
    # ADCS
    "WHEEL_DESATURATE": OperationalProfile(0.15, True, 300.0),
    "ATTITUDE_HOLD": OperationalProfile(0.20, True, 60.0),
    "PRECISION_SLEW": OperationalProfile(0.10, True, 180.0),
    # Retiring a wheel cannot be undone by another command; restoring it is a
    # ground decision about a component believed to be failing.
    "WHEEL_DISABLE": OperationalProfile(0.75, False, 90.0),
    # COMM
    "ANTENNA_REPOINT": OperationalProfile(0.10, True, 120.0),
    "DOWNLINK_RATE_REDUCE": OperationalProfile(0.35, True, 30.0),
    "SWITCH_TO_OMNI": OperationalProfile(0.60, True, 60.0),
    "TX_POWER_INCREASE": OperationalProfile(0.15, True, 20.0),
}


def profile(action: str) -> OperationalProfile:
    return PROFILES[action.strip().upper()]


# --------------------------------------------------------------------------
# Objectives: what a finished plan has to achieve
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Objective:
    """A measurable target for the planner, evaluated on aggregate effects.

    ``metric`` reads a number off the combined effect of the steps chosen so
    far, in the units named by ``unit``; the objective is met once it reaches
    ``target``. Keeping this explicit is what lets a plan state the condition it
    was built to satisfy, and lets the gate test check it actually satisfies it.
    """

    key: str
    description: str
    unit: str
    target: float

    def measure(self, effect: actions.ActionEffect) -> float:
        raise NotImplementedError

    def met(self, effect: actions.ActionEffect) -> bool:
        return self.measure(effect) >= self.target


@dataclass(frozen=True)
class HeatReduction(Objective):
    """Watts of heat removed from the battery node and the internal volume."""

    def measure(self, effect: actions.ActionEffect) -> float:
        return -(effect.heater_delta_w + effect.internal_heat_delta_w)


@dataclass(frozen=True)
class LoadReduction(Objective):
    """Watts removed from the electrical bus."""

    def measure(self, effect: actions.ActionEffect) -> float:
        return -effect.load_delta_w


@dataclass(frozen=True)
class ActionPresence(Objective):
    """Credit for commanding particular actions, weighted by how much each helps.

    Needed because not every recovery is a quantity. Ceasing to manoeuvre on an
    attitude solution you do not trust is the correct response to a blinded star
    tracker, and its value is precisely that it commands nothing: the registry
    models ATTITUDE_HOLD with all-zero physical effects, identical to NO_OP, so
    there is no number to measure it by.

    An objective phrased as "no slew is commanded" would be satisfied by an empty
    plan, which is the trap this replaced - it scored doing nothing as partial
    success and made three ADCS root causes look unplannable. Scoring the
    presence of a command cannot do that: an empty plan commands nothing and
    therefore scores zero.
    """

    weights: dict[str, float] = field(default_factory=dict)

    def measure(self, effect: actions.ActionEffect) -> float:
        commanded = set(effect.action.split("+"))
        return sum(
            weight for action, weight in self.weights.items() if action in commanded
        )


# How much each commandable action contributes to getting a usable link back.
# Repointing addresses a pointing loss at its cause; the omni and a lower rate
# trade throughput for margin and work when the high-gain path is the problem;
# more transmit power helps the link but costs bus power and adds heat, so it
# counts for least.
LINK_WEIGHTS = {
    "ANTENNA_REPOINT": 0.6,
    "SWITCH_TO_OMNI": 0.5,
    "DOWNLINK_RATE_REDUCE": 0.4,
    "TX_POWER_INCREASE": 0.2,
}


# --------------------------------------------------------------------------
# Tactics per root cause
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Tactic:
    """One command, with the reason it belongs in a plan for this root cause."""

    action: str
    intent: str


@dataclass(frozen=True)
class Playbook:
    root_cause: str
    objective: Objective
    tactics: tuple[Tactic, ...]
    # None when the registered command set can actually fix the fault. Otherwise
    # what the definitive repair needs, which HERMES cannot command.
    definitive_fix: str | None = None

    def actions_available(self) -> tuple[str, ...]:
        return tuple(tactic.action for tactic in self.tactics)


PLAYBOOKS: dict[str, Playbook] = {
    # ---------------- EPS ----------------
    "RC_CELL_IMBALANCE": Playbook(
        root_cause="RC_CELL_IMBALANCE",
        objective=HeatReduction(
            key="internal_heat_reduction",
            description="Cut internal dissipation at the pack and ease its duty",
            unit="W",
            target=6.0,
        ),
        tactics=(
            Tactic(
                "BATTERY_CHARGE_RATE_LIMIT",
                "Capping charge current directly reduces I2R heating in the weak cell",
            ),
            Tactic(
                "LOAD_SHED_NONESSENTIAL",
                "A shallower discharge keeps the imbalanced cell away from its knee",
            ),
            Tactic(
                "PAYLOAD_DUTY_REDUCE",
                "Halving payload duty removes the largest discretionary load",
            ),
            Tactic(
                "PAYLOAD_OFF",
                "Full payload shutdown if the pack needs the deepest possible derate",
            ),
            Tactic("ENTER_SAFE_MODE", "Minimum-load posture while the ground assesses"),
        ),
        definitive_fix=(
            "Cell balancing is a BMS function with no registered spacecraft "
            "command. HERMES can derate the pack but not rebalance it."
        ),
    ),
    "RC_BMS_FIRMWARE_FAULT": Playbook(
        root_cause="RC_BMS_FIRMWARE_FAULT",
        objective=LoadReduction(
            key="charge_path_safed",
            description="Safe the charge path and reduce demand on a pack the BMS is mismanaging",
            unit="W",
            target=35.0,
        ),
        tactics=(
            Tactic(
                "BATTERY_CHARGE_RATE_LIMIT",
                "Safing the charge path first limits what a misbehaving BMS can do",
            ),
            Tactic("LOAD_SHED_NONESSENTIAL", "Reduce demand while protection is unreliable"),
            Tactic("PAYLOAD_DUTY_REDUCE", "Further reduce discretionary load"),
            Tactic("PAYLOAD_OFF", "Remove the payload load entirely"),
            Tactic("ENTER_SAFE_MODE", "Hold minimum load until a firmware load is uplinked"),
        ),
        definitive_fix=(
            "Reloading a known-good BMS image is a ground-uplinked firmware "
            "operation, not a registered command. This plan contains the fault; "
            "it does not repair it."
        ),
    ),
    "RC_ECLIPSE_POWER_DEFICIT": Playbook(
        root_cause="RC_ECLIPSE_POWER_DEFICIT",
        objective=LoadReduction(
            key="load_reduction",
            description="Bring bus load within what the array and pack can carry",
            unit="W",
            target=45.0,
        ),
        tactics=(
            Tactic("LOAD_SHED_NONESSENTIAL", "The cheapest watts to give up first"),
            Tactic("PAYLOAD_DUTY_REDUCE", "Halve the largest discretionary consumer"),
            Tactic("HEATER_DUTY_REDUCE", "Heaters are the second largest controllable load"),
            Tactic("DOWNLINK_RATE_REDUCE", "A lower-order modulation costs less transmit power"),
            Tactic("PAYLOAD_OFF", "Remove the payload entirely if the deficit persists"),
            Tactic("ENTER_SAFE_MODE", "Power-optimised posture for the rest of the eclipse"),
        ),
    ),
    "RC_SOLAR_ARRAY_STRING_FAILURE": Playbook(
        root_cause="RC_SOLAR_ARRAY_STRING_FAILURE",
        objective=LoadReduction(
            key="load_reduction",
            description="Rebalance the load budget against the surviving strings",
            unit="W",
            target=45.0,
        ),
        tactics=(
            Tactic("LOAD_SHED_NONESSENTIAL", "Match demand to reduced generation"),
            Tactic("PAYLOAD_DUTY_REDUCE", "Derate the payload to fit the new power budget"),
            Tactic("DOWNLINK_RATE_REDUCE", "Lower transmit power in the revised budget"),
            Tactic("PAYLOAD_OFF", "Suspend science if the surviving strings cannot carry it"),
            Tactic("ENTER_SAFE_MODE", "Minimum-load posture pending a permanent derate"),
        ),
        definitive_fix=(
            "A failed array string cannot be restored on orbit. The load budget "
            "needs a permanent ground-approved derate, not a recovery action."
        ),
    ),
    # ---------------- TCS ----------------
    "RC_HEATER_RELAY_STUCK_CLOSED": Playbook(
        root_cause="RC_HEATER_RELAY_STUCK_CLOSED",
        objective=HeatReduction(
            key="heat_reduction",
            description="Remove heater power from the battery node",
            unit="W",
            target=30.0,
        ),
        tactics=(
            Tactic(
                "HEATER_OFF",
                "Try the direct relay command first; it is cheap and reversible, and "
                "if the relay is genuinely stuck it simply will not take effect",
            ),
            Tactic(
                "HEATER_DUTY_REDUCE",
                "Partial duty reduction if the relay responds intermittently",
            ),
            Tactic(
                "LOAD_SHED_NONESSENTIAL",
                "Cuts power upstream of the relay, so it works whether or not the "
                "relay itself responds - this is the tactic that does not depend "
                "on the failed component",
            ),
            Tactic("PAYLOAD_DUTY_REDUCE", "Reduce internal dissipation alongside the heater"),
            Tactic("PAYLOAD_OFF", "Remove payload dissipation entirely"),
            Tactic("ENTER_SAFE_MODE", "Coldest available posture if the pack keeps climbing"),
        ),
    ),
    "RC_RADIATOR_DEGRADATION": Playbook(
        root_cause="RC_RADIATOR_DEGRADATION",
        objective=HeatReduction(
            key="heat_reduction",
            description="Reduce dissipation to what a degraded radiator can still reject",
            unit="W",
            target=20.0,
        ),
        tactics=(
            Tactic("HEATER_DUTY_REDUCE", "Heater power is the most directly removable heat"),
            Tactic("HEATER_OFF", "Remove heater power entirely"),
            Tactic("PAYLOAD_DUTY_REDUCE", "Halve the largest internal dissipator"),
            Tactic("PAYLOAD_OFF", "Remove payload dissipation entirely"),
            Tactic("ENTER_SAFE_MODE", "Minimum-dissipation posture"),
        ),
        definitive_fix=(
            "Radiator surface degradation is not repairable on orbit, and biasing "
            "attitude to improve the view factor is not claimed here because the "
            "thermal twin does not model view factor - asserting that benefit "
            "would be inventing physics the validator cannot check."
        ),
    ),
    # ---------------- ADCS ----------------
    "RC_WHEEL_BEARING_DEGRADATION": Playbook(
        root_cause="RC_WHEEL_BEARING_DEGRADATION",
        objective=ActionPresence(
            key="momentum_offloaded",
            description="Offload wheel momentum and take fine-pointing demand off the wheel",
            unit="fraction",
            target=1.0,
            weights={
                "WHEEL_DESATURATE": 0.7,
                "WHEEL_DISABLE": 0.7,
                "ENTER_SAFE_MODE": 0.5,
                "ATTITUDE_HOLD": 0.3,
            },
        ),
        tactics=(
            Tactic(
                "WHEEL_DESATURATE",
                "Magnetorquer offload brings wheel speed down out of the region "
                "where bearing drag dominates",
            ),
            Tactic(
                "ATTITUDE_HOLD",
                "Holding attitude removes the slew demand that saturates the wheel",
            ),
            Tactic(
                "WHEEL_DISABLE",
                "Retire the suspect wheel from fine control; irreversible, so it is "
                "only offered where the mission can accept degraded pointing",
            ),
            Tactic("ENTER_SAFE_MODE", "Sun-pointing hold on remaining actuators"),
        ),
    ),
    "RC_STAR_TRACKER_BLINDING": Playbook(
        root_cause="RC_STAR_TRACKER_BLINDING",
        objective=ActionPresence(
            key="slew_demand_removed",
            description="Stop manoeuvring on an attitude solution that is not trustworthy",
            unit="fraction",
            target=1.0,
            weights={"ATTITUDE_HOLD": 1.0, "ENTER_SAFE_MODE": 1.0},
        ),
        tactics=(
            Tactic(
                "ATTITUDE_HOLD",
                "Never slew on a suspect attitude solution; hold until the "
                "intrusion passes",
            ),
            Tactic("ENTER_SAFE_MODE", "Coarse sun-pointing needs no star tracker at all"),
        ),
        definitive_fix=(
            "Selecting the redundant tracker head and propagating on gyros are "
            "not registered commands. HERMES can stop the spacecraft acting on a "
            "bad solution; it cannot restore attitude knowledge."
        ),
    ),
    "RC_MAGNETORQUER_SATURATION": Playbook(
        root_cause="RC_MAGNETORQUER_SATURATION",
        objective=ActionPresence(
            key="slew_demand_removed",
            description="Stop adding momentum while it cannot be offloaded",
            unit="fraction",
            target=1.0,
            weights={"ATTITUDE_HOLD": 1.0, "ENTER_SAFE_MODE": 1.0},
        ),
        tactics=(
            Tactic(
                "ATTITUDE_HOLD",
                "Adding no further momentum is the only useful action while the "
                "torquers have no field to push against",
            ),
            Tactic("ENTER_SAFE_MODE", "Minimum-actuation posture until the field improves"),
        ),
        definitive_fix=(
            "Deferring momentum management to a higher-field region of the orbit "
            "is a scheduling decision for the ground, not a command."
        ),
    ),
    "RC_SEU_IN_ADCS_CONTROLLER": Playbook(
        root_cause="RC_SEU_IN_ADCS_CONTROLLER",
        objective=ActionPresence(
            key="slew_demand_removed",
            description="Remove control authority demand from a controller of unknown state",
            unit="fraction",
            target=1.0,
            weights={"ATTITUDE_HOLD": 1.0, "ENTER_SAFE_MODE": 1.0},
        ),
        tactics=(
            Tactic(
                "ATTITUDE_HOLD",
                "Stop commanding manoeuvres through a controller that may be corrupted",
            ),
            Tactic("ENTER_SAFE_MODE", "Hand attitude control to the safe-mode law"),
        ),
        definitive_fix=(
            "Scrubbing memory and reloading the control law are ground-uplinked "
            "operations with no registered command."
        ),
    ),
    # ---------------- COMM ----------------
    "RC_ANTENNA_POINTING_ERROR": Playbook(
        root_cause="RC_ANTENNA_POINTING_ERROR",
        objective=ActionPresence(
            key="link_recovered",
            description="Restore a usable downlink",
            unit="fraction",
            target=0.6,
            weights=LINK_WEIGHTS,
        ),
        tactics=(
            Tactic(
                "ANTENNA_REPOINT",
                "Re-slewing the gimbal addresses the cause rather than the symptom",
            ),
            Tactic(
                "DOWNLINK_RATE_REDUCE",
                "A lower rate buys margin while the gimbal is repointing",
            ),
            Tactic(
                "SWITCH_TO_OMNI",
                "The omni gives a low-rate link that does not depend on pointing at all",
            ),
            Tactic(
                "TX_POWER_INCREASE",
                "More transmit power as a last resort; it costs bus power and adds heat",
            ),
        ),
    ),
    "RC_TRANSPONDER_TWTA_DEGRADATION": Playbook(
        root_cause="RC_TRANSPONDER_TWTA_DEGRADATION",
        objective=ActionPresence(
            key="link_recovered",
            description="Hold a link within the reduced output of a degrading amplifier",
            unit="fraction",
            target=0.5,
            weights=LINK_WEIGHTS,
        ),
        tactics=(
            Tactic(
                "DOWNLINK_RATE_REDUCE",
                "Lowering the rate is the correct response to lost output power",
            ),
            Tactic("SWITCH_TO_OMNI", "A robust low-rate path while the chain is suspect"),
        ),
        definitive_fix=(
            "Switching to the redundant transponder chain is not a registered "
            "command; only the rate and antenna path can be commanded here."
        ),
    ),
    "RC_UPLINK_INTERFERENCE": Playbook(
        root_cause="RC_UPLINK_INTERFERENCE",
        objective=ActionPresence(
            key="link_recovered",
            description="Hold a usable link through an interfered band",
            unit="fraction",
            target=0.4,
            weights=LINK_WEIGHTS,
        ),
        tactics=(
            Tactic("DOWNLINK_RATE_REDUCE", "A lower order modulation is more interference tolerant"),
            Tactic("SWITCH_TO_OMNI", "Change the antenna pattern the interferer sees"),
        ),
        definitive_fix=(
            "A frequency change must be coordinated with the ground segment and "
            "cannot be commanded from a recovery plan."
        ),
    ),
}


def playbook_for(root_cause: str) -> Playbook | None:
    """The playbook for a root cause, or None if HERMES has no tactics for it.

    Returning None rather than raising lets the agent fail closed with an
    explanation, which is more useful to an operator than a traceback.
    """
    return PLAYBOOKS.get(root_cause)


# --------------------------------------------------------------------------
# Import-time validation
# --------------------------------------------------------------------------


def validate() -> list[str]:
    """Check the playbook against the command registry. Empty list means sound."""
    problems: list[str] = []

    missing_profile = sorted(set(actions.ACTION_REGISTRY) - set(PROFILES))
    if missing_profile:
        problems.append(
            "registered commands with no operational profile: "
            + ", ".join(missing_profile)
        )
    unknown_profile = sorted(set(PROFILES) - set(actions.ACTION_REGISTRY))
    if unknown_profile:
        problems.append(
            "operational profiles for unregistered commands: " + ", ".join(unknown_profile)
        )

    for name, book in PLAYBOOKS.items():
        if book.root_cause != name:
            problems.append(f"{name}: keyed as {name} but declares {book.root_cause}")
        if not book.tactics:
            problems.append(f"{name}: has no tactics")
        seen: set[str] = set()
        unregistered = False
        for tactic in book.tactics:
            if not actions.is_registered(tactic.action):
                problems.append(
                    f"{name}: tactic names {tactic.action}, which is not in the "
                    "validated command dictionary"
                )
                unregistered = True
            if tactic.action in seen:
                problems.append(f"{name}: tactic {tactic.action} appears twice")
            seen.add(tactic.action)
            if not tactic.intent.strip():
                problems.append(f"{name}: tactic {tactic.action} has no stated intent")

        # An objective no available tactic can move is unreachable by
        # construction, and a plan built against it would never terminate as
        # satisfied. Check it can in principle be met by using everything.
        #
        # Skipped when a tactic is unregistered: resolving it would raise, and a
        # traceback here would bury the clear message about the unknown command
        # that has already been recorded above.
        if unregistered:
            continue
        everything = actions.combine([actions.resolve(a) for a in book.actions_available()])
        if not book.objective.met(everything):
            problems.append(
                f"{name}: objective {book.objective.key} (target "
                f"{book.objective.target} {book.objective.unit}) is unreachable "
                f"even using every available tactic, which reaches "
                f"{book.objective.measure(everything):.2f}"
            )

    return problems


_PROBLEMS = validate()
if _PROBLEMS:  # pragma: no cover - a packaging error, not a runtime path
    raise RuntimeError(
        "hermes/playbook.py is inconsistent with the command registry:\n  "
        + "\n  ".join(_PROBLEMS)
    )
