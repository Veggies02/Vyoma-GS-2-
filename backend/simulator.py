"""Telemetry simulator: a spacecraft that can be made to go wrong on demand.

    sim = Simulator()
    sim.inject("heater_relay_stuck")
    update = sim.tick()          # -> TelemetryUpdate

The channels come out of the same twins PROMETHEUS validates against, so the
telemetry an operator watches and the telemetry a plan is checked against are the
same physics. A simulator that generated plausible-looking numbers independently
would let the dashboard and the safety gate disagree about the spacecraft, which is
the one thing that must not happen.

Faults are injected as parameter changes rather than as canned traces. A stuck
heater relay is modelled by refusing to honour heater commands, not by replaying a
recorded temperature curve, so the fault interacts with whatever the operator does
next - including doing the wrong thing. A recorded curve would recover on schedule
regardless of the commands sent, which would make every recovery look successful.

Emits the wire contract from schemas.py, identical in shape to what the Pi 5 rig
publishes, so nothing downstream can tell simulated telemetry from hardware.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone

import config
import schemas
from prometheus import actions, adcs_twin, eps_twin, tcs_twin
from prometheus.agent import SpacecraftState

# Orbit period for the eclipse cycle. A 90 minute low Earth orbit with roughly a
# third of it in shadow, which is what makes the power deficit case periodic rather
# than a switch someone throws.
ORBIT_PERIOD_S = 90 * 60
ECLIPSE_FRACTION = 0.35

# Survival heater thermostat. The heaters exist to keep the pack above its cold
# limit through eclipse, and they are thermostatically controlled, so in sunlight
# they sit off. Modelled as a real deadband rather than a constant wattage because a
# constant one held a healthy battery at 82% of its upper limit - and because the
# thermostat is precisely what a stuck-closed relay defeats. Without it there is
# nothing for that fault to break.
HEATER_ON_BELOW_C = 8.0
HEATER_OFF_ABOVE_C = 15.0
HEATER_FULL_W = 60.0


@dataclass(frozen=True)
class Fault:
    """A way for the spacecraft to be wrong.

    ``ignores`` is the set of commands the fault prevents from taking effect, which
    is how a stuck relay is expressed: the command is accepted and nothing happens.
    """

    key: str
    label: str
    detail: str
    heater_w: float | None = None
    extra_load_w: float = 0.0
    solar_derate: float = 1.0
    wheel_rpm: float | None = None
    attitude_bias_deg: float = 0.0
    snr_offset_db: float = 0.0
    ignores: frozenset[str] = frozenset()
    event_kind: schemas.EventKind = "MODE_CHANGE"
    # Holds the spacecraft in shadow for faults that only exist in eclipse. Without
    # it a power deficit case had to wait most of an orbit for the eclipse to come
    # round, and never developed inside a demonstration.
    force_eclipse: bool = False
    develops_in_s: float = 60.0
    target_solar_current: float | None = None
    target_wheel_rpm: float | None = None
    ramp_duration_s: float = 10.0


FAULTS: dict[str, Fault] = {
    "heater_relay_stuck": Fault(
        key="heater_relay_stuck",
        label="Battery Temperature Fault",
        detail="heater relay B commanded off, no state change confirmed",
        heater_w=58.0,
        ignores=frozenset({"HEATER_OFF", "HEATER_DUTY_REDUCE"}),
        event_kind="CMD_FAILED",
        # Detected at 418 s: the pack has to actually heat up.
        develops_in_s=900.0,
    ),
    "eclipse_power_deficit": Fault(
        key="eclipse_power_deficit",
        label="Bus Voltage Fault",
        detail="solar array string 3 output down 45 percent, spacecraft in eclipse",
        solar_derate=0.55,
        extra_load_w=25.0,
        force_eclipse=True,
        event_kind="MODE_CHANGE",
        # Detected at 1296 s: a pack this size takes most of an eclipse to sag to its
        # floor. The slowest of the four, and the one a shared default missed worst.
        develops_in_s=2400.0,
    ),
    "wheel_saturation": Fault(
        key="wheel_saturation",
        label="Pointer Error",
        detail="wheel 2 momentum at 92 percent of capacity, offload not scheduled",
        wheel_rpm=5600.0,
        attitude_bias_deg=0.35,
        event_kind="MODE_CHANGE",
        # Out of limits on the first tick: the wheel is already saturated.
        develops_in_s=60.0,
    ),
    "comms_pointing": Fault(
        key="comms_pointing",
        # The pointing offset is kept inside the ADCS limit on purpose. Pushed past
        # it, the pointing channel dominates and the anomaly is classified as an
        # attitude fault - which is a different incident from the one this fault is
        # meant to present, a link margin being eaten while the attitude is still
        # legal.
        label="Comms Signal Fault",
        detail="downlink Eb/N0 down 6.2 dB, antenna boresight offset within ADCS limits",
        attitude_bias_deg=0.30,
        snr_offset_db=-6.2,
        event_kind="MODE_CHANGE",
        # Out of limits on the first tick: the boresight is already off.
        develops_in_s=60.0,
    ),
    "solar_degrade": Fault(
        key="solar_degrade",
        label="Solar Power Fault",
        detail="solar array degradation detected, panel output below nominal, output falling",
        target_solar_current=2.0,
        ramp_duration_s=10.0,
        event_kind="MODE_CHANGE",
        develops_in_s=15.0,
    ),
    "wheel_speed_fault": Fault(
        key="wheel_speed_fault",
        label="Wheel Speed Fault",
        detail="reaction wheel approaching momentum saturation limit, offload not scheduled",
        target_wheel_rpm=6200.0,
        ramp_duration_s=10.0,
        event_kind="MODE_CHANGE",
        develops_in_s=15.0,
    ),
}


@dataclass
class Simulator:
    """A spacecraft, ticking forward.

    ``seed`` makes a run reproducible: the same injection at the same tick produces
    the same telemetry, which is what lets an acceptance test assert on a number
    rather than on a range.
    """

    satellite_id: str = config.DEFAULT_SATELLITE_ID
    dt: float = 1.0
    seed: int = 20260301
    noise_v: float = 0.02
    noise_c: float = 0.05

    tick_count: int = 0
    fault: Fault | None = None
    _fault_start_tick: int = 0
    events: list[schemas.EventLogEntry] = field(default_factory=list)

    _eps: eps_twin.EpsState = field(default_factory=lambda: eps_twin.EpsState(soc=0.78))
    _tcs: tcs_twin.TcsState = field(
        default_factory=lambda: tcs_twin.TcsState(temperature_c=21.0)
    )
    _adcs: adcs_twin.AdcsState = field(
        default_factory=lambda: adcs_twin.AdcsState(
            attitude_error_deg=0.04, body_rate_deg_s=0.01, wheel_rpm=1500.0
        )
    )
    _commanded: list[actions.ActionEffect] = field(default_factory=list)
    # Written by every tick, so spacecraft_state() reports the configuration the
    # telemetry was produced under rather than a default that never applied.
    _heater_w: float = 0.0
    _load_w: float = 160.0
    _solar_current: float = 9.2
    _rng: random.Random = field(init=False)
    _start: datetime = field(
        default_factory=lambda: datetime(2026, 3, 1, tzinfo=timezone.utc)
    )

    _heater_on: bool = False
    base_payload_w: float = 95.0
    base_bus_w: float = 65.0
    base_solar_current_a: float = 9.2
    base_snr_db: float = 14.5

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    # ------------------------------------------------------------------
    # Control surface
    # ------------------------------------------------------------------
    def inject(self, key: str) -> Fault:
        if key not in FAULTS:
            raise KeyError(
                f"unknown fault {key!r}; available: {', '.join(sorted(FAULTS))}"
            )
        self.fault = FAULTS[key]
        self._fault_start_tick = self.tick_count
        self.events.append(
            schemas.EventLogEntry(
                satellite_id=self.satellite_id,
                timestamp=self._timestamp(),
                kind=self.fault.event_kind,
                detail=self.fault.detail,
            )
        )
        return self.fault

    def clear(self) -> None:
        """Clear the fault without clearing what it did.

        The state the spacecraft was left in is not reset, because a fault that
        vanishes along with its consequences would make recovery unnecessary.
        """
        self.fault = None

    def command(self, action: str) -> bool:
        """Apply a command, unless the active fault prevents it taking effect.

        Returns whether it was honoured. The distinction between accepted and
        honoured is the whole point of the stuck-relay fault, so it is reported
        rather than hidden.
        """
        action = action.strip().upper()
        if not actions.is_registered(action):
            self.events.append(
                schemas.EventLogEntry(
                    satellite_id=self.satellite_id,
                    timestamp=self._timestamp(),
                    kind="CMD_FAILED",
                    detail=f"{action} rejected: not in the command dictionary",
                )
            )
            return False

        self.events.append(
            schemas.EventLogEntry(
                satellite_id=self.satellite_id,
                timestamp=self._timestamp(),
                kind="CMD_SENT",
                detail=f"{action} uplinked",
            )
        )

        if self.fault and action in self.fault.ignores:
            self.events.append(
                schemas.EventLogEntry(
                    satellite_id=self.satellite_id,
                    timestamp=self._timestamp(),
                    kind="CMD_FAILED",
                    detail=f"{action} acknowledged but no state change observed",
                )
            )
            return False

        self._commanded.append(actions.resolve(action))
        self.events.append(
            schemas.EventLogEntry(
                satellite_id=self.satellite_id,
                timestamp=self._timestamp(),
                kind="CMD_ACK",
                detail=f"{action} acknowledged and effective",
            )
        )
        return True

    def drain_events(self) -> list[schemas.EventLogEntry]:
        drained, self.events = self.events, []
        return drained

    # ------------------------------------------------------------------
    # Physics
    # ------------------------------------------------------------------
    def eclipse(self) -> bool:
        if self.fault and self.fault.force_eclipse:
            return True
        phase = (self.tick_count * self.dt % ORBIT_PERIOD_S) / ORBIT_PERIOD_S
        return phase > (1.0 - ECLIPSE_FRACTION)

    def tick(self) -> schemas.TelemetryUpdate:
        """Advance one step and report telemetry."""
        effect = (
            actions.combine(self._commanded)
            if self._commanded
            else actions.ACTION_REGISTRY["NO_OP"]
        )
        fault = self.fault
        eclipse = self.eclipse()

        heater_w = self._thermostat_heater_w() + effect.heater_delta_w
        if fault and fault.heater_w is not None:
            # A stuck relay overrides the thermostat, which is the whole fault: the
            # controller is asking for heat to stop and the hardware will not comply.
            heater_w = fault.heater_w
        heater_w = max(0.0, min(HEATER_FULL_W, heater_w))

        non_heater_delta = effect.load_delta_w - effect.heater_delta_w
        load_w = max(
            0.0,
            self.base_payload_w
            + self.base_bus_w
            + heater_w
            + non_heater_delta
            + (fault.extra_load_w if fault else 0.0),
        )

        solar_current = 0.0 if eclipse else self.base_solar_current_a * (
            fault.solar_derate if fault else 1.0
        )
        if fault and fault.target_solar_current is not None and not eclipse:
            elapsed_s = (self.tick_count - self._fault_start_tick) * self.dt
            ramp = min(1.0, max(0.0, elapsed_s / fault.ramp_duration_s)) if fault.ramp_duration_s > 0 else 1.0
            solar_current = self.base_solar_current_a + (fault.target_solar_current - self.base_solar_current_a) * ramp

        self._eps = eps_twin.step(
            self._eps,
            eps_twin.EpsInputs(load_w=load_w, solar_current_a=solar_current, eclipse=eclipse),
            eps_twin.EpsParameters(),
            self.dt,
        )
        self._tcs = tcs_twin.step(
            self._tcs,
            tcs_twin.TcsInputs(
                heater_w=heater_w,
                internal_heat_w=effect.internal_heat_delta_w,
                eclipse=eclipse,
            ),
            tcs_twin.TcsParameters(),
            self.dt,
        )
        if fault and fault.target_wheel_rpm is not None:
            elapsed_s = (self.tick_count - self._fault_start_tick) * self.dt
            ramp = min(1.0, max(0.0, elapsed_s / fault.ramp_duration_s)) if fault.ramp_duration_s > 0 else 1.0
            ramped_wheel_rpm = 1500.0 + (fault.target_wheel_rpm - 1500.0) * ramp
            self._adcs = replace(self._adcs, wheel_rpm=ramped_wheel_rpm)
        elif fault and fault.wheel_rpm is not None and self.tick_count == 0:
            self._adcs = replace(self._adcs, wheel_rpm=fault.wheel_rpm)
        self._adcs = adcs_twin.step(
            self._adcs,
            adcs_twin.AdcsInputs(
                commanded_rate_deg_s=effect.commanded_slew_deg_s,
                desaturate=effect.wheel_desaturate,
                torque_authority=effect.torque_authority,
            ),
            adcs_twin.AdcsParameters(),
            self.dt,
        )

        voltage = eps_twin.terminal_voltage(
            self._eps.soc,
            eps_twin.EpsInputs(load_w=load_w, solar_current_a=solar_current, eclipse=eclipse),
            eps_twin.EpsParameters(),
        )
        attitude_error = abs(self._adcs.attitude_error_deg) + (
            fault.attitude_bias_deg if fault else 0.0
        )
        # Link margin falls with pointing error because the antenna is body fixed:
        # off-boresight loss is what actually degrades the downlink, so the SNR is
        # derived from the attitude rather than being an independent channel that
        # could disagree with it.
        snr = (
            self.base_snr_db
            - 3.2 * attitude_error
            + (fault.snr_offset_db if fault else 0.0)
        )

        self.tick_count += 1
        self._heater_w = heater_w
        self._load_w = load_w
        self._solar_current = solar_current

        return schemas.TelemetryUpdate(
            satellite_id=self.satellite_id,
            timestamp=self._timestamp(),
            eclipse=eclipse,
            channels=schemas.TelemetryChannels(
                battery_voltage=round(voltage + self._jitter(self.noise_v), 4),
                battery_temp=round(self._tcs.temperature_c + self._jitter(self.noise_c), 4),
                attitude_error=round(max(0.0, attitude_error + self._jitter(0.004)), 5),
                comms_snr=round(snr + self._jitter(0.08), 4),
                solar_current=round(max(0.0, solar_current + self._jitter(0.03)), 4),
                reaction_wheel_rpm=round(self._adcs.wheel_rpm, 2),
            ),
        )

    def _thermostat_heater_w(self) -> float:
        """Survival heater demand, with a deadband so it does not chatter."""
        temperature = self._tcs.temperature_c
        if temperature <= HEATER_ON_BELOW_C:
            self._heater_on = True
        elif temperature >= HEATER_OFF_ABOVE_C:
            self._heater_on = False
        return HEATER_FULL_W if self._heater_on else 0.0

    def spacecraft_state(self) -> SpacecraftState:
        """The current state, in the form the planner and the twins take.

        This is the seam that lets an anomaly detected in telemetry be planned
        against without a conversion layer inventing values: the simulator already
        holds the physical state, so it hands it over directly.
        """
        return SpacecraftState(
            battery_soc=self._eps.soc,
            battery_temp_c=self._tcs.temperature_c,
            attitude_error_deg=abs(self._adcs.attitude_error_deg)
            + (self.fault.attitude_bias_deg if self.fault else 0.0),
            body_rate_deg_s=abs(self._adcs.body_rate_deg_s),
            wheel_rpm=self._adcs.wheel_rpm,
            total_load_w=self._load_w,
            heater_w=self._heater_w,
            solar_current_a=self._solar_current,
            eclipse=self.eclipse(),
        )

    def _timestamp(self) -> str:
        moment = self._start + timedelta(seconds=self.tick_count * self.dt)
        return moment.isoformat(timespec="seconds").replace("+00:00", "Z")

    def _jitter(self, scale: float) -> float:
        """Sensor noise. Gaussian, seeded, small enough not to mask a real trend."""
        return self._rng.gauss(0.0, scale)


def settle(simulator: Simulator, seconds: float) -> schemas.TelemetryUpdate:
    """Run the simulator forward and return the final telemetry.

    Used to let an injected fault actually develop before it is detected: a fault
    that is scored on the tick it appears has not had time to show up in the
    channels, and detecting it then would be reading the injection rather than the
    telemetry.
    """
    steps = max(1, int(math.ceil(seconds / simulator.dt)))
    update = simulator.tick()
    for _ in range(steps - 1):
        update = simulator.tick()
    return update
