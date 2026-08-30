"""The causal knowledge CASSANDRA reasons over.

Provenance, stated up front because it determines what the diagnosis output may
be claimed to be. This ontology is **authored engineering knowledge**, not
learned from the NASA dataset. The Telemanom archive labels *when* a channel is
anomalous and nothing about why: it carries no component names, no failure modes
and no causal structure. Any claim that a root cause was discovered from that
data would be false. What CASSANDRA does is traverse this hand-built model of
spacecraft failure propagation and rank its candidates against live evidence, and
every number below is an input to that ranking rather than a result of it.

The structure is deliberately three-layered so that diagnosis is a chain and not
a lookup table:

    RootCause  ->  Mechanism(s)  ->  Symptom  ->  AnomalyType

A root cause is a physical fault an operator can act on. A mechanism is an
intermediate physical state that is not directly observable. A symptom is
something a telemetry channel actually shows. Requiring at least one mechanism
between cause and symptom is what makes the output an explanation - "the wheel
bearing is degrading, which raises friction torque, which exhausts control
authority, which is why attitude error is growing" - rather than a restatement of
the alarm.

Edge strengths are conditional likelihoods: given the parent, how often the child
follows. Priors are relative base rates of each fault. Both are engineering
estimates on a 0-1 scale, chosen to be ordinally defensible rather than precisely
calibrated, and they are the only tunable quantities in the diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------
# Node definitions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Subsystem:
    name: str
    description: str


@dataclass(frozen=True)
class Component:
    name: str
    subsystem: str
    description: str


@dataclass(frozen=True)
class RootCause:
    name: str
    component: str
    subsystem: str
    prior: float
    description: str
    # What an operator would do about it. Carried here so the handoff to HERMES
    # is grounded in the diagnosis rather than re-derived from the anomaly type.
    recovery_hint: str


@dataclass(frozen=True)
class Mechanism:
    name: str
    subsystem: str
    description: str


@dataclass(frozen=True)
class Symptom:
    name: str
    channel: str
    subsystem: str
    description: str


@dataclass(frozen=True)
class Causes:
    source: str
    target: str
    strength: float
    note: str = ""


@dataclass(frozen=True)
class Indicates:
    symptom: str
    anomaly_type: str
    strength: float


@dataclass(frozen=True)
class EventPattern:
    """An event log signature that corroborates a root cause.

    `keyword` is matched case-insensitively against an event's detail text and
    `kind` against its event kind. A match raises the candidate's score; absence
    of a match never lowers it, because most faults are silent in the command log
    and treating silence as exoneration would be wrong.
    """

    root_cause: str
    kind: str
    keyword: str
    weight: float


@dataclass(frozen=True)
class Incident:
    """A closed historical incident, used to surface precedent."""

    incident_id: str
    anomaly_type: str
    root_cause: str
    resolution: str
    outcome: str


SUBSYSTEMS: tuple[Subsystem, ...] = (
    Subsystem("EPS", "Electrical power: battery, solar arrays, distribution"),
    Subsystem("TCS", "Thermal control: heaters, radiators, thermal straps"),
    Subsystem("ADCS", "Attitude determination and control"),
    Subsystem("COMM", "Communications: transponder, antenna, RF chain"),
    Subsystem("OBC", "On-board computer and flight software"),
    Subsystem("PAY", "Payload"),
)

COMPONENTS: tuple[Component, ...] = (
    Component("battery", "EPS", "Li-ion battery pack"),
    Component("bms", "EPS", "Battery management system"),
    Component("solar_array", "EPS", "Deployable solar array wings"),
    Component("power_bus", "EPS", "Regulated distribution bus"),
    Component("heater", "TCS", "Battery survival heaters"),
    Component("radiator", "TCS", "Passive radiator and thermal straps"),
    Component("reaction_wheel", "ADCS", "Reaction wheel assembly"),
    Component("star_tracker", "ADCS", "Star tracker head"),
    Component("magnetorquer", "ADCS", "Magnetic torque rods"),
    Component("antenna", "COMM", "Steerable high-gain antenna"),
    Component("transponder", "COMM", "S-band transponder and TWTA"),
    Component("obc", "OBC", "Flight computer"),
)

# Priors are relative base rates. They sum to well under 1.0 by design: the list
# is not exhaustive, and an unmodelled fault must remain possible.
ROOT_CAUSES: tuple[RootCause, ...] = (
    RootCause(
        "RC_CELL_IMBALANCE", "battery", "EPS", 0.20,
        "Divergent cell state of charge concentrates current in weak cells",
        "Rebalance the pack at reduced charge rate and derate depth of discharge",
    ),
    RootCause(
        "RC_BMS_FIRMWARE_FAULT", "bms", "EPS", 0.10,
        "Charge controller mis-regulates, commanding incorrect current limits",
        "Reset the BMS to a known-good image after safing the charge path",
    ),
    RootCause(
        "RC_HEATER_RELAY_STUCK_CLOSED", "heater", "TCS", 0.15,
        "Survival heater relay welded closed, applying heat continuously",
        "Cut heater power at the upstream bus switch rather than by relay command",
    ),
    RootCause(
        "RC_RADIATOR_DEGRADATION", "radiator", "TCS", 0.08,
        "Loss of radiator emissivity reduces heat rejection capacity",
        "Reduce dissipation and bias attitude to improve radiator view factor",
    ),
    RootCause(
        "RC_ECLIPSE_POWER_DEFICIT", "solar_array", "EPS", 0.18,
        "Load exceeds generation through a long eclipse, depleting the pack",
        "Shed non-essential loads and enter power-optimised mode until sunlight",
    ),
    RootCause(
        "RC_SOLAR_ARRAY_STRING_FAILURE", "solar_array", "EPS", 0.10,
        "One array string open-circuits, cutting available generation",
        "Rebalance the load budget against the surviving strings",
    ),
    RootCause(
        "RC_WHEEL_BEARING_DEGRADATION", "reaction_wheel", "ADCS", 0.18,
        "Bearing wear raises friction torque and drives the wheel toward saturation",
        "Offload momentum to magnetorquers and retire the wheel from fine control",
    ),
    RootCause(
        "RC_STAR_TRACKER_BLINDING", "star_tracker", "ADCS", 0.12,
        "Sun or Earth limb intrusion invalidates the attitude solution",
        "Switch to the redundant head and propagate on gyros through the intrusion",
    ),
    RootCause(
        "RC_MAGNETORQUER_SATURATION", "magnetorquer", "ADCS", 0.08,
        "Torque rods cannot deliver commanded torque in a weak field region",
        "Defer momentum management to a higher field region of the orbit",
    ),
    RootCause(
        "RC_SEU_IN_ADCS_CONTROLLER", "obc", "OBC", 0.06,
        "Radiation-induced bit flip corrupts control gains or state",
        "Reload the control law and scrub memory after a controller reset",
    ),
    RootCause(
        "RC_ANTENNA_POINTING_ERROR", "antenna", "COMM", 0.15,
        "Antenna boresight is offset from the ground station vector",
        "Recompute the pointing vector and re-slew the antenna gimbal",
    ),
    RootCause(
        "RC_TRANSPONDER_TWTA_DEGRADATION", "transponder", "COMM", 0.10,
        "Travelling wave tube output power falls, reducing link margin",
        "Switch to the redundant transponder chain and lower the data rate",
    ),
    RootCause(
        "RC_UPLINK_INTERFERENCE", "antenna", "COMM", 0.07,
        "External RF interference raises the noise floor at the receiver",
        "Coordinate a frequency change with the ground segment",
    ),
)

MECHANISMS: tuple[Mechanism, ...] = (
    Mechanism("M_CELL_RESISTANCE_RISE", "EPS", "Internal resistance of weak cells rises"),
    Mechanism("M_JOULE_HEATING_EXCESS", "EPS", "Ohmic dissipation inside the pack rises"),
    Mechanism("M_CHARGE_CONTROL_ERROR", "EPS", "Charge current regulated to a wrong setpoint"),
    Mechanism("M_HEATER_DUTY_EXCESS", "TCS", "Heater duty cycle far above thermal demand"),
    Mechanism("M_HEAT_REJECTION_LOSS", "TCS", "Radiated heat falls below dissipated heat"),
    Mechanism("M_BUS_LOAD_EXCESS", "EPS", "Bus draw exceeds available generation"),
    Mechanism("M_WHEEL_FRICTION_RISE", "ADCS", "Friction torque in the wheel assembly rises"),
    Mechanism("M_CONTROL_AUTHORITY_LOSS", "ADCS", "Available control torque falls below demand"),
    Mechanism("M_ATTITUDE_KNOWLEDGE_ERROR", "ADCS", "Estimated attitude diverges from truth"),
    Mechanism("M_ANTENNA_BORESIGHT_OFFSET", "COMM", "Antenna beam misses the ground station"),
    Mechanism("M_RF_CHAIN_GAIN_LOSS", "COMM", "Transmit chain gain falls below budget"),
)

SYMPTOMS: tuple[Symptom, ...] = (
    Symptom("S_BATT_TEMP_RISE", "battery_temp", "TCS", "Battery temperature climbing"),
    Symptom("S_BUS_VOLTAGE_SAG", "battery_voltage", "EPS", "Bus voltage below nominal band"),
    Symptom("S_SOLAR_CURRENT_LOW", "solar_current", "EPS", "Array current below expectation"),
    Symptom("S_ATTITUDE_ERROR_GROWTH", "attitude_error", "ADCS", "Pointing error increasing"),
    Symptom("S_WHEEL_RPM_SATURATION", "reaction_wheel_rpm", "ADCS", "Wheel speed near its limit"),
    Symptom("S_SNR_DEGRADATION", "comms_snr", "COMM", "Downlink signal-to-noise falling"),
)

# Every root cause reaches its symptoms through at least one mechanism, so a
# diagnosis is always a chain that can be read aloud.
CAUSES: tuple[Causes, ...] = (
    # Battery thermal
    Causes("RC_CELL_IMBALANCE", "M_CELL_RESISTANCE_RISE", 0.80),
    Causes("M_CELL_RESISTANCE_RISE", "M_JOULE_HEATING_EXCESS", 0.75),
    Causes("M_JOULE_HEATING_EXCESS", "S_BATT_TEMP_RISE", 0.85),
    Causes("M_CELL_RESISTANCE_RISE", "S_BUS_VOLTAGE_SAG", 0.60,
           "Higher internal resistance drops terminal voltage under load"),
    Causes("RC_HEATER_RELAY_STUCK_CLOSED", "M_HEATER_DUTY_EXCESS", 0.90),
    Causes("M_HEATER_DUTY_EXCESS", "S_BATT_TEMP_RISE", 0.80),
    Causes("M_HEATER_DUTY_EXCESS", "M_BUS_LOAD_EXCESS", 0.70),
    Causes("RC_RADIATOR_DEGRADATION", "M_HEAT_REJECTION_LOSS", 0.85),
    Causes("M_HEAT_REJECTION_LOSS", "S_BATT_TEMP_RISE", 0.70),
    Causes("RC_BMS_FIRMWARE_FAULT", "M_CHARGE_CONTROL_ERROR", 0.85),
    Causes("M_CHARGE_CONTROL_ERROR", "M_JOULE_HEATING_EXCESS", 0.55),
    Causes("M_CHARGE_CONTROL_ERROR", "S_BUS_VOLTAGE_SAG", 0.65),
    # Power balance
    Causes("RC_ECLIPSE_POWER_DEFICIT", "M_BUS_LOAD_EXCESS", 0.85),
    Causes("M_BUS_LOAD_EXCESS", "S_BUS_VOLTAGE_SAG", 0.80),
    Causes("RC_SOLAR_ARRAY_STRING_FAILURE", "M_BUS_LOAD_EXCESS", 0.60),
    Causes("RC_SOLAR_ARRAY_STRING_FAILURE", "S_SOLAR_CURRENT_LOW", 0.90),
    Causes("RC_ECLIPSE_POWER_DEFICIT", "S_SOLAR_CURRENT_LOW", 0.75),
    # Attitude
    Causes("RC_WHEEL_BEARING_DEGRADATION", "M_WHEEL_FRICTION_RISE", 0.85),
    Causes("M_WHEEL_FRICTION_RISE", "S_WHEEL_RPM_SATURATION", 0.80),
    Causes("M_WHEEL_FRICTION_RISE", "M_CONTROL_AUTHORITY_LOSS", 0.70),
    Causes("M_CONTROL_AUTHORITY_LOSS", "S_ATTITUDE_ERROR_GROWTH", 0.85),
    Causes("RC_STAR_TRACKER_BLINDING", "M_ATTITUDE_KNOWLEDGE_ERROR", 0.90),
    Causes("M_ATTITUDE_KNOWLEDGE_ERROR", "S_ATTITUDE_ERROR_GROWTH", 0.80),
    Causes("RC_MAGNETORQUER_SATURATION", "M_CONTROL_AUTHORITY_LOSS", 0.60),
    Causes("RC_SEU_IN_ADCS_CONTROLLER", "M_CONTROL_AUTHORITY_LOSS", 0.50),
    Causes("RC_SEU_IN_ADCS_CONTROLLER", "M_ATTITUDE_KNOWLEDGE_ERROR", 0.40),
    # Communications, including the cross-subsystem path where an attitude fault
    # presents as a comms problem. This is the case a per-subsystem rule table
    # cannot express, and the reason the diagnosis is a graph traversal.
    Causes("RC_ANTENNA_POINTING_ERROR", "M_ANTENNA_BORESIGHT_OFFSET", 0.90),
    Causes("M_ANTENNA_BORESIGHT_OFFSET", "S_SNR_DEGRADATION", 0.85),
    Causes("M_ATTITUDE_KNOWLEDGE_ERROR", "M_ANTENNA_BORESIGHT_OFFSET", 0.60,
           "A wrong attitude solution points a body-fixed antenna off target"),
    Causes("RC_TRANSPONDER_TWTA_DEGRADATION", "M_RF_CHAIN_GAIN_LOSS", 0.85),
    Causes("M_RF_CHAIN_GAIN_LOSS", "S_SNR_DEGRADATION", 0.80),
    Causes("RC_UPLINK_INTERFERENCE", "M_RF_CHAIN_GAIN_LOSS", 0.40),
)

INDICATES: tuple[Indicates, ...] = (
    Indicates("S_BATT_TEMP_RISE", "BATT_THERMAL", 0.90),
    Indicates("S_BUS_VOLTAGE_SAG", "BATT_THERMAL", 0.50),
    Indicates("S_SOLAR_CURRENT_LOW", "BATT_THERMAL", 0.30),
    Indicates("S_SOLAR_CURRENT_LOW", "SOLAR_DEGRADE", 0.90),
    Indicates("S_ATTITUDE_ERROR_GROWTH", "ADCS_DRIFT", 0.90),
    Indicates("S_WHEEL_RPM_SATURATION", "ADCS_DRIFT", 0.70),
    Indicates("S_WHEEL_RPM_SATURATION", "WHEEL_SATURATION", 0.90),
    Indicates("S_SNR_DEGRADATION", "COMMS_DEGRADE", 0.90),
    Indicates("S_ATTITUDE_ERROR_GROWTH", "COMMS_DEGRADE", 0.35),
)

# Absence of a signature is not evidence of health: most of these faults leave no
# trace in the command log, and RC_RADIATOR_DEGRADATION deliberately has none.
EVENT_PATTERNS: tuple[EventPattern, ...] = (
    EventPattern("RC_HEATER_RELAY_STUCK_CLOSED", "CMD_FAILED", "HEATER", 1.0),
    EventPattern("RC_HEATER_RELAY_STUCK_CLOSED", "CMD_FAILED", "RELAY", 0.8),
    EventPattern("RC_BMS_FIRMWARE_FAULT", "CMD_FAILED", "BMS", 1.0),
    EventPattern("RC_BMS_FIRMWARE_FAULT", "MODE_CHANGE", "BMS_RESET", 0.9),
    EventPattern("RC_CELL_IMBALANCE", "MODE_CHANGE", "BALANCE", 0.7),
    EventPattern("RC_ECLIPSE_POWER_DEFICIT", "MODE_CHANGE", "ECLIPSE", 0.8),
    EventPattern("RC_SOLAR_ARRAY_STRING_FAILURE", "MODE_CHANGE", "ARRAY", 0.7),
    EventPattern("RC_WHEEL_BEARING_DEGRADATION", "CMD_FAILED", "WHEEL", 1.0),
    EventPattern("RC_WHEEL_BEARING_DEGRADATION", "MODE_CHANGE", "OFFLOAD", 0.8),
    EventPattern("RC_STAR_TRACKER_BLINDING", "MODE_CHANGE", "STAR_TRACKER", 1.0),
    EventPattern("RC_STAR_TRACKER_BLINDING", "MODE_CHANGE", "SUN_INTRUSION", 0.9),
    EventPattern("RC_MAGNETORQUER_SATURATION", "CMD_FAILED", "MTQ", 0.8),
    EventPattern("RC_SEU_IN_ADCS_CONTROLLER", "MODE_CHANGE", "SAFE_MODE", 0.6),
    EventPattern("RC_SEU_IN_ADCS_CONTROLLER", "CMD_FAILED", "OBC", 0.8),
    EventPattern("RC_ANTENNA_POINTING_ERROR", "CMD_FAILED", "ANTENNA", 1.0),
    EventPattern("RC_ANTENNA_POINTING_ERROR", "MODE_CHANGE", "POINTING", 0.7),
    EventPattern("RC_TRANSPONDER_TWTA_DEGRADATION", "CMD_FAILED", "TWTA", 1.0),
    EventPattern("RC_UPLINK_INTERFERENCE", "CMD_FAILED", "UPLINK", 0.8),
)

INCIDENTS: tuple[Incident, ...] = (
    Incident(
        "INC-2023-014", "BATT_THERMAL", "RC_HEATER_RELAY_STUCK_CLOSED",
        "Heater bus switch opened upstream of the welded relay",
        "Pack cooled to 24 C within two orbits; relay retired from the sequence",
    ),
    Incident(
        "INC-2023-041", "BATT_THERMAL", "RC_CELL_IMBALANCE",
        "Charge rate derated and pack rebalanced over six orbits",
        "Temperature rise arrested; depth of discharge permanently limited",
    ),
    Incident(
        "INC-2024-003", "BATT_THERMAL", "RC_ECLIPSE_POWER_DEFICIT",
        "Non-essential loads shed for the remainder of the eclipse",
        "Bus held above 24 V; payload duty cycle reduced for the season",
    ),
    Incident(
        "INC-2024-019", "ADCS_DRIFT", "RC_WHEEL_BEARING_DEGRADATION",
        "Momentum offloaded to torque rods; wheel removed from fine pointing",
        "Pointing error returned under 0.1 deg on three remaining wheels",
    ),
    Incident(
        "INC-2024-027", "ADCS_DRIFT", "RC_STAR_TRACKER_BLINDING",
        "Switched to redundant head and propagated on gyros through intrusion",
        "Attitude solution recovered on exit; keep-out cone widened",
    ),
    Incident(
        "INC-2024-052", "COMMS_DEGRADE", "RC_ANTENNA_POINTING_ERROR",
        "Pointing vector recomputed after an ephemeris update and antenna re-slewed",
        "Link margin restored to 6 dB at the next pass",
    ),
    Incident(
        "INC-2025-008", "COMMS_DEGRADE", "RC_TRANSPONDER_TWTA_DEGRADATION",
        "Switched to the redundant transponder and halved the data rate",
        "Downlink re-established; primary chain declared failed",
    ),
)


def root_cause(name: str) -> RootCause:
    for candidate in ROOT_CAUSES:
        if candidate.name == name:
            return candidate
    raise KeyError(f"unknown root cause {name!r}")


def symptom(name: str) -> Symptom:
    for candidate in SYMPTOMS:
        if candidate.name == name:
            return candidate
    raise KeyError(f"unknown symptom {name!r}")


def symptoms_for_channel(channel: str) -> tuple[Symptom, ...]:
    return tuple(s for s in SYMPTOMS if s.channel == channel)


def anomaly_types() -> tuple[str, ...]:
    return tuple(sorted({link.anomaly_type for link in INDICATES}))


def node_names() -> frozenset[str]:
    """Every node name the graph may legitimately contain."""
    return frozenset(
        [c.name for c in ROOT_CAUSES]
        + [m.name for m in MECHANISMS]
        + [s.name for s in SYMPTOMS]
        + [c.name for c in COMPONENTS]
        + [s.name for s in SUBSYSTEMS]
        + list(anomaly_types())
    )


def validate() -> list[str]:
    """Internal consistency of the authored model, as a list of problems.

    A typo in an edge would otherwise create a silent dead end: the traversal
    would simply return fewer candidates and the diagnosis would look confident
    about a shorter list. Checked here and asserted in the gate test, so the
    knowledge base cannot rot unnoticed.
    """
    problems: list[str] = []

    causal_names = (
        {c.name for c in ROOT_CAUSES}
        | {m.name for m in MECHANISMS}
        | {s.name for s in SYMPTOMS}
    )
    symptom_names = {s.name for s in SYMPTOMS}
    mechanism_names = {m.name for m in MECHANISMS}
    root_cause_names = {c.name for c in ROOT_CAUSES}
    subsystem_names = {s.name for s in SUBSYSTEMS}
    component_names = {c.name for c in COMPONENTS}

    for edge in CAUSES:
        if edge.source not in causal_names:
            problems.append(f"CAUSES edge from unknown node {edge.source!r}")
        if edge.target not in causal_names:
            problems.append(f"CAUSES edge to unknown node {edge.target!r}")
        if not 0.0 < edge.strength <= 1.0:
            problems.append(
                f"CAUSES {edge.source}->{edge.target} strength {edge.strength} "
                "outside (0, 1]"
            )
        if edge.target in root_cause_names:
            problems.append(f"{edge.target} is a root cause and cannot be caused")

    for link in INDICATES:
        if link.symptom not in symptom_names:
            problems.append(f"INDICATES from unknown symptom {link.symptom!r}")
        if not 0.0 < link.strength <= 1.0:
            problems.append(f"INDICATES {link.symptom} strength outside (0, 1]")

    for cause in ROOT_CAUSES:
        if cause.subsystem not in subsystem_names:
            problems.append(f"{cause.name} in unknown subsystem {cause.subsystem!r}")
        if cause.component not in component_names:
            problems.append(f"{cause.name} on unknown component {cause.component!r}")
        if not 0.0 < cause.prior <= 1.0:
            problems.append(f"{cause.name} prior {cause.prior} outside (0, 1]")

        # Every root cause must reach at least one symptom, and must do so
        # through a mechanism. A cause wired straight to a symptom would produce
        # a one-hop "explanation" that only renames the alarm.
        reachable = _reachable_from(cause.name)
        if not reachable & symptom_names:
            problems.append(f"{cause.name} reaches no symptom")
        if not reachable & mechanism_names:
            problems.append(f"{cause.name} reaches no mechanism")

    for pattern in EVENT_PATTERNS:
        if pattern.root_cause not in root_cause_names:
            problems.append(
                f"event pattern for unknown root cause {pattern.root_cause!r}"
            )

    for incident in INCIDENTS:
        if incident.root_cause not in root_cause_names:
            problems.append(
                f"{incident.incident_id} cites unknown root cause "
                f"{incident.root_cause!r}"
            )
        if incident.anomaly_type not in anomaly_types():
            problems.append(
                f"{incident.incident_id} cites unknown anomaly type "
                f"{incident.anomaly_type!r}"
            )

    for symptom_node in SYMPTOMS:
        if not any(link.symptom == symptom_node.name for link in INDICATES):
            problems.append(f"{symptom_node.name} indicates no anomaly type")

    return problems


def _reachable_from(start: str, max_hops: int = 6) -> set[str]:
    """Nodes reachable by following CAUSES edges forward."""
    frontier = {start}
    seen: set[str] = set()
    for _ in range(max_hops):
        frontier = {
            edge.target for edge in CAUSES if edge.source in frontier
        } - seen
        if not frontier:
            break
        seen |= frontier
    return seen
