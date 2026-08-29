"""Planning scenarios: a CASSANDRA diagnosis input plus the physical state it arrived in.

HERMES needs both. The diagnosis says what is wrong; the spacecraft state decides
what can be done about it, because a tactic that is correct in principle can be
useless or unsafe in the configuration the fault actually occurred in. Commanding
heaters off when they are already off is the clearest case, and one of these
scenarios exists specifically to produce it.

The detections and event logs are reused from ``cassandra/scenarios.py`` rather
than restated, so the two components are demonstrably planning and diagnosing the
same events. The states are constructed, and are engineering assumptions in the
same sense as the twin parameters: the NASA telemetry is normalised and carries no
physical units, so a state in volts and degrees cannot be taken from it.
"""

from __future__ import annotations

from dataclasses import dataclass

from cassandra import scenarios as diagnosis_scenarios
from prometheus.agent import SpacecraftState


@dataclass(frozen=True)
class PlanningScenario:
    key: str
    question: str
    diagnosis: diagnosis_scenarios.Scenario
    state: SpacecraftState
    expectation: str = ""


# Heaters energised on an already-hot pack in eclipse. The same state PROMETHEUS's
# battery-thermal scenario uses, so the two components agree on the case.
HOT_BATTERY_HEATERS_ON = PlanningScenario(
    key="hot_battery_heaters_on",
    question="Can HERMES plan its way out of a stuck-closed heater relay?",
    diagnosis=diagnosis_scenarios.HEATER_RELAY_WITH_LOG,
    state=SpacecraftState(
        battery_soc=0.55,
        battery_temp_c=31.5,
        attitude_error_deg=0.05,
        body_rate_deg_s=0.0,
        wheel_rpm=1200.0,
        total_load_w=155.0,
        heater_w=60.0,
        solar_current_a=0.0,
        eclipse=True,
    ),
    expectation=(
        "the direct relay command is available and cheapest, so MINIMAL should "
        "take it; the plan must also name the relay-independent fallback"
    ),
)

# The same diagnosis, but the heaters are already off - so the obvious tactic is
# a no-op that would validate cleanly while changing nothing.
HOT_BATTERY_HEATERS_ALREADY_OFF = PlanningScenario(
    key="hot_battery_heaters_already_off",
    question="Does HERMES refuse a step that cannot change anything?",
    diagnosis=diagnosis_scenarios.HEATER_RELAY_WITH_LOG,
    state=SpacecraftState(
        battery_soc=0.55,
        battery_temp_c=33.2,
        attitude_error_deg=0.05,
        body_rate_deg_s=0.0,
        wheel_rpm=1200.0,
        total_load_w=95.0,
        heater_w=0.0,
        solar_current_a=0.0,
        eclipse=True,
    ),
    expectation=(
        "HEATER_OFF and HEATER_DUTY_REDUCE must both be dropped as ineffective, "
        "forcing the planner onto tactics that do not involve the heater at all"
    ),
)

# Deep eclipse, low charge, heavy load. Power, not heat, is the problem.
ECLIPSE_POWER_DEFICIT = PlanningScenario(
    key="eclipse_power_deficit",
    question="Does the planner shed the cheapest watts first?",
    diagnosis=diagnosis_scenarios.ECLIPSE_DEFICIT,
    state=SpacecraftState(
        battery_soc=0.24,
        battery_temp_c=14.0,
        attitude_error_deg=0.08,
        body_rate_deg_s=0.0,
        wheel_rpm=900.0,
        total_load_w=170.0,
        heater_w=30.0,
        solar_current_a=0.0,
        eclipse=True,
    ),
    expectation=(
        "load shedding should be preferred over payload shutdown at MINIMAL, and "
        "the escalation to a full shutdown should appear only at higher postures"
    ),
)

# A wheel running near saturation with degraded bearings.
WHEEL_NEAR_SATURATION = PlanningScenario(
    key="wheel_near_saturation",
    question="Is an irreversible reconfiguration confined to the highest posture?",
    diagnosis=diagnosis_scenarios.WHEEL_BEARING,
    state=SpacecraftState(
        battery_soc=0.72,
        battery_temp_c=19.0,
        attitude_error_deg=0.21,
        body_rate_deg_s=0.01,
        wheel_rpm=5600.0,
        total_load_w=120.0,
        heater_w=0.0,
        # Sunlit states must be able to carry their own load: at the twin's 28 V
        # array voltage, 120 W needs 4.3 A, so anything less would put the
        # spacecraft in deficit before a plan is even proposed.
        solar_current_a=5.4,
        eclipse=False,
    ),
    expectation=(
        "WHEEL_DISABLE is irreversible, so it must not appear in MINIMAL or "
        "DERATE; momentum offload should carry the lower postures"
    ),
)

# Comms degraded with attitude also anomalous, corroborated by the tracker log:
# CASSANDRA attributes this to ADCS, so the plan must be an ADCS plan.
COMMS_FROM_ADCS = PlanningScenario(
    key="comms_from_adcs",
    question="Does the plan follow the diagnosis across a subsystem boundary?",
    diagnosis=diagnosis_scenarios.COMMS_CAUSED_BY_ADCS,
    state=SpacecraftState(
        battery_soc=0.68,
        battery_temp_c=21.0,
        attitude_error_deg=0.34,
        body_rate_deg_s=0.02,
        wheel_rpm=2400.0,
        total_load_w=130.0,
        heater_w=0.0,
        solar_current_a=5.6,
        eclipse=False,
    ),
    expectation=(
        "a COMM anomaly diagnosed as star tracker blinding must produce an ADCS "
        "plan, not an antenna plan - planning the symptom would waste the "
        "diagnosis"
    ),
)

# Antenna pointing error with no corroborating log: the plan should be a COMM plan.
COMMS_POINTING = PlanningScenario(
    key="comms_pointing",
    question="Does a genuine COMM fault get a COMM plan?",
    diagnosis=diagnosis_scenarios.COMMS_CAUSED_BY_ADCS_NO_LOG,
    state=SpacecraftState(
        battery_soc=0.66,
        battery_temp_c=20.0,
        attitude_error_deg=0.30,
        body_rate_deg_s=0.02,
        wheel_rpm=2400.0,
        total_load_w=128.0,
        heater_w=0.0,
        solar_current_a=5.6,
        eclipse=False,
    ),
    expectation="repointing the gimbal addresses the cause and should lead",
)

# Deep eclipse on a nearly flat pack. Every static check HERMES has passes here -
# there is no sunlit deficit in eclipse, and the bus holds above its floor at the
# moment the plan is applied - but the pack keeps draining across the horizon. This
# is the class of error a check without time cannot reach, so it is where the twin
# has to earn its place.
DEEP_ECLIPSE_LOW_CHARGE = PlanningScenario(
    key="deep_eclipse_low_charge",
    question="Does the twin catch what HERMES structurally cannot see?",
    diagnosis=diagnosis_scenarios.ECLIPSE_DEFICIT,
    state=SpacecraftState(
        battery_soc=0.10,
        battery_temp_c=12.0,
        attitude_error_deg=0.09,
        body_rate_deg_s=0.0,
        wheel_rpm=900.0,
        total_load_w=170.0,
        heater_w=30.0,
        solar_current_a=0.0,
        eclipse=True,
    ),
    expectation=(
        "the bus holds at application and sags below its floor later in the "
        "horizon, so a plan HERMES cannot fault should still be rejected by "
        "PROMETHEUS. No option survives, which is the correct answer for a pack "
        "this flat: the operator is shown nothing rather than false reassurance"
    ),
)

ALL_SCENARIOS: tuple[PlanningScenario, ...] = (
    HOT_BATTERY_HEATERS_ON,
    HOT_BATTERY_HEATERS_ALREADY_OFF,
    ECLIPSE_POWER_DEFICIT,
    DEEP_ECLIPSE_LOW_CHARGE,
    WHEEL_NEAR_SATURATION,
    COMMS_FROM_ADCS,
    COMMS_POINTING,
)
