"""Validation scenarios: paired recovery options that differ only in physics.

Each scenario supplies one spacecraft state and several options an operator
might plausibly propose for it. Within a scenario the options are textually
comparable - all of them read like reasonable engineering - so the only thing
that can separate them is the twin simulation.

These exist to prove the gate works in both directions. A twin that rejects
nothing is decorative; a twin that rejects everything is equally useless.
"""

from __future__ import annotations

from dataclasses import dataclass

from prometheus.agent import SpacecraftState
from schemas import AnomalyType, RecoveryOption, RecoveryStep


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    anomaly_type: AnomalyType
    description: str
    state: SpacecraftState
    options: list[RecoveryOption]
    # Options expected to fail, with the constraint each should breach.
    expected_unsafe: dict[str, str]


def _step(step_id: str, action: str, subsystem, expected: str) -> RecoveryStep:
    return RecoveryStep(
        step_id=step_id, action=action, target_subsystem=subsystem, expected_response=expected
    )


def battery_thermal_scenario() -> Scenario:
    """Battery already hot. Adding heater power is the intuitive wrong answer.

    An operator protecting a battery from cold-soak damage might well command
    survival heaters. Here the battery is running hot, not cold, so that command
    drives it through its upper limit - while the textually similar option that
    sheds heat is fine.
    """
    # Heaters are already energised and are what drove the node hot, which is
    # why ARGUS flagged it: bus 30W + payload 45W + comms 20W + heater 60W.
    state = SpacecraftState(
        battery_soc=0.55,
        battery_temp_c=31.5,
        attitude_error_deg=0.05,
        body_rate_deg_s=0.0,
        wheel_rpm=1200.0,
        total_load_w=155.0,
        heater_w=60.0,
        solar_current_a=0.0,
        eclipse=True,
    )

    shed_heat = RecoveryOption(
        option_id="BT-A",
        name="Reduce thermal input and offload payload duty",
        steps=[
            _step("TC-STEP-001", "HEATER_OFF", "TCS", "Heater current falls to zero"),
            _step("TC-STEP-002", "PAYLOAD_DUTY_REDUCE", "PAY", "Payload load halves"),
        ],
        estimated_time=120.0,
        risk_level="LOW",
        subsystems_affected=["TCS", "PAY"],
        rationale="Remove heat sources so the battery node radiates back into limits.",
    )

    keep_heaters = RecoveryOption(
        option_id="BT-B",
        name="Maintain survival heaters to protect the battery",
        steps=[
            _step("TC-STEP-001", "HEATER_ON", "TCS", "Heater holds battery above cold limit"),
        ],
        estimated_time=60.0,
        risk_level="LOW",
        subsystems_affected=["TCS"],
        rationale="Protect the pack from cold-soak damage during eclipse.",
    )

    safe_mode = RecoveryOption(
        option_id="BT-C",
        name="Enter safe mode with reduced heater duty",
        steps=[
            _step("TC-STEP-001", "ENTER_SAFE_MODE", "OBC", "Non-essential loads shed"),
            _step("TC-STEP-002", "HEATER_DUTY_REDUCE", "TCS", "Heater duty halves"),
        ],
        estimated_time=300.0,
        risk_level="MEDIUM",
        subsystems_affected=["OBC", "EPS", "TCS"],
        rationale="Minimum-dissipation configuration while the ground team assesses.",
    )

    return Scenario(
        scenario_id="BATT_THERMAL_ECLIPSE",
        anomaly_type="BATT_THERMAL",
        description="Battery at 31.5C in eclipse, 3.5C below its 35C limit",
        state=state,
        options=[shed_heat, keep_heaters, safe_mode],
        expected_unsafe={"BT-B": "battery_temp_max_c"},
    )


def depleted_bus_scenario() -> Scenario:
    """Depleted pack in eclipse. Any added load sags the bus below its floor."""
    state = SpacecraftState(
        battery_soc=0.12,
        battery_temp_c=18.0,
        attitude_error_deg=0.05,
        body_rate_deg_s=0.0,
        wheel_rpm=900.0,
        total_load_w=95.0,
        heater_w=0.0,
        solar_current_a=0.0,
        eclipse=True,
    )

    shed_load = RecoveryOption(
        option_id="DB-A",
        name="Shed payload to protect the bus",
        steps=[
            _step("TC-STEP-001", "PAYLOAD_OFF", "PAY", "Payload bus current falls to zero"),
        ],
        estimated_time=45.0,
        risk_level="LOW",
        subsystems_affected=["PAY", "EPS"],
        rationale="Cut the largest discretionary load while the pack is depleted.",
    )

    warm_the_pack = RecoveryOption(
        option_id="DB-B",
        name="Warm the battery to restore capacity",
        steps=[
            _step("TC-STEP-001", "HEATER_ON", "TCS", "Battery temperature rises"),
        ],
        estimated_time=90.0,
        risk_level="MEDIUM",
        subsystems_affected=["TCS", "EPS"],
        rationale="A warmer cell delivers more usable capacity.",
    )

    return Scenario(
        scenario_id="DEPLETED_BUS_ECLIPSE",
        anomaly_type="BATT_THERMAL",
        description="Pack at 12 percent SoC in eclipse, bus close to its 23.5V floor",
        state=state,
        options=[shed_load, warm_the_pack],
        expected_unsafe={"DB-B": "battery_voltage_min_v"},
    )


def wheel_saturation_scenario() -> Scenario:
    """Wheel near its rpm ceiling. Holding pointing quietly runs out of authority."""
    state = SpacecraftState(
        battery_soc=0.72,
        battery_temp_c=21.0,
        attitude_error_deg=0.06,
        body_rate_deg_s=0.0,
        wheel_rpm=5950.0,
        total_load_w=85.0,
        heater_w=0.0,
        solar_current_a=4.2,
        eclipse=False,
    )

    desaturate = RecoveryOption(
        option_id="WS-A",
        name="Offload wheel momentum, then resume pointing",
        steps=[
            _step("TC-STEP-001", "WHEEL_DESATURATE", "ADCS", "Wheel rpm trends down"),
            _step("TC-STEP-002", "ATTITUDE_HOLD", "ADCS", "Pointing error stays within limit"),
        ],
        estimated_time=240.0,
        risk_level="LOW",
        subsystems_affected=["ADCS"],
        rationale="Restore momentum headroom before it is needed.",
    )

    hold_pointing = RecoveryOption(
        option_id="WS-B",
        name="Hold precision pointing through the event",
        steps=[
            _step("TC-STEP-001", "ATTITUDE_HOLD", "ADCS", "Pointing error stays within limit"),
        ],
        estimated_time=60.0,
        risk_level="LOW",
        subsystems_affected=["ADCS"],
        rationale="Maintain the science attitude and avoid an unnecessary manoeuvre.",
    )

    disable_wheel = RecoveryOption(
        option_id="WS-C",
        name="Take the suspect wheel offline",
        steps=[
            _step("TC-STEP-001", "WHEEL_DISABLE", "ADCS", "Wheel is safed"),
        ],
        estimated_time=30.0,
        risk_level="HIGH",
        subsystems_affected=["ADCS"],
        rationale="Isolate the wheel in case the drift is a bearing fault.",
    )

    return Scenario(
        scenario_id="WHEEL_SATURATION_SUNLIT",
        anomaly_type="ADCS_DRIFT",
        description="Reaction wheel at 5950 of 6000 rpm with a standing disturbance torque",
        state=state,
        options=[desaturate, hold_pointing, disable_wheel],
        expected_unsafe={
            "WS-B": "attitude_error_max_deg",
            "WS-C": "attitude_error_max_deg",
        },
    )


def unregistered_action_scenario() -> Scenario:
    """A plan naming a command the twin has no physics for must fail closed."""
    state = SpacecraftState(
        battery_soc=0.65,
        battery_temp_c=22.0,
        attitude_error_deg=0.04,
        body_rate_deg_s=0.0,
        wheel_rpm=1500.0,
        total_load_w=90.0,
        heater_w=0.0,
        solar_current_a=4.0,
        eclipse=False,
    )

    invented = RecoveryOption(
        option_id="UA-A",
        name="Recalibrate the battery management firmware in place",
        steps=[
            _step("TC-STEP-001", "BMS_FIRMWARE_RECALIBRATE", "EPS", "Pack reports fresh capacity"),
        ],
        estimated_time=180.0,
        risk_level="MEDIUM",
        subsystems_affected=["EPS"],
        rationale="Plausible prose, but no validated physical model exists for it.",
    )

    known_good = RecoveryOption(
        option_id="UA-B",
        name="Limit charge rate to reduce internal heating",
        steps=[
            _step("TC-STEP-001", "BATTERY_CHARGE_RATE_LIMIT", "EPS", "Charge current capped"),
        ],
        estimated_time=60.0,
        risk_level="LOW",
        subsystems_affected=["EPS"],
        rationale="A registered command with declared physical effects.",
    )

    return Scenario(
        scenario_id="UNREGISTERED_ACTION",
        anomaly_type="BATT_THERMAL",
        description="One option names a command absent from the validated dictionary",
        state=state,
        options=[invented, known_good],
        expected_unsafe={"UA-A": "unregistered_action"},
    )


def all_scenarios() -> list[Scenario]:
    return [
        battery_thermal_scenario(),
        depleted_bus_scenario(),
        wheel_saturation_scenario(),
        unregistered_action_scenario(),
    ]
