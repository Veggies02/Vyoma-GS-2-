"""How ARES gets a command off the ground, and how it learns what happened.

One interface, three implementations, because the thing that must not vary is the
execution logic:

    SimulatedUplink   commands drive the digital twins forward; the "spacecraft"
                      is the same physics PROMETHEUS validated against
    MqttUplink        commands publish to the broker the simulator or the Pi rig
                      is listening on
    RefusingUplink    every command fails, for proving ARES aborts rather than
                      reporting success it did not get

The simulated transport is not a stub that returns True. It integrates the twins
under the commanded configuration and reports the resulting telemetry, so ARES's
post-execution check is a real measurement of a real model rather than an
assertion that the command must have worked.

Acknowledgement is explicitly separate from effect. A command can be accepted by
the spacecraft and still not achieve anything - a stuck heater relay acknowledges
the command it cannot honour - so ARES checks the parameters afterwards instead of
treating an ack as proof.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import config
from prometheus import actions, adcs_twin, eps_twin, tcs_twin
from prometheus.agent import SpacecraftState


@dataclass(frozen=True)
class UplinkResult:
    """Outcome of one command."""

    command: str
    accepted: bool
    detail: str


@dataclass(frozen=True)
class Telemetry:
    """What the spacecraft reports back after a command sequence."""

    battery_voltage_v: float
    battery_temp_c: float
    attitude_error_deg: float
    wheel_rpm: float
    load_w: float
    battery_soc: float

    def as_dict(self) -> dict[str, float]:
        return {
            "battery_voltage": round(self.battery_voltage_v, 4),
            "battery_temp": round(self.battery_temp_c, 4),
            "attitude_error": round(self.attitude_error_deg, 4),
            "reaction_wheel_rpm": round(self.wheel_rpm, 2),
            "load_w": round(self.load_w, 2),
            "battery_soc": round(self.battery_soc, 4),
        }


class Uplink:
    """The contract ARES executes against."""

    def send(self, command: str) -> UplinkResult:  # pragma: no cover - interface
        raise NotImplementedError

    def telemetry(self) -> Telemetry:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class SimulatedUplink(Uplink):
    """Commands take effect in the digital twins.

    ``settle_steps`` is how long the twins are integrated after each accepted
    command before telemetry is read. It defaults to the full validation horizon,
    so the state ARES verifies is the state PROMETHEUS predicted rather than an
    instant snapshot that has not had time to move.

    ``reject`` names commands the simulated spacecraft refuses, and
    ``accept_without_effect`` names commands it acknowledges but does not honour.
    Both exist so the failure paths can be tested rather than assumed: the second
    is the stuck-relay case, which is the more dangerous of the two because it
    looks like success.
    """

    state: SpacecraftState
    settle_steps: int = config.TWIN_SIM_STEPS
    dt: float = config.TWIN_SIM_DT_S
    reject: frozenset[str] = frozenset()
    accept_without_effect: frozenset[str] = frozenset()
    sent: list[str] = field(default_factory=list)

    # Initialised from ``state`` in __post_init__ rather than defaulted, so a caller
    # cannot hand in twin states that disagree with the spacecraft state.
    _eps: eps_twin.EpsState = field(init=False)
    _tcs: tcs_twin.TcsState = field(init=False)
    _adcs: adcs_twin.AdcsState = field(init=False)
    _last_load_w: float = field(init=False)
    _active: list[actions.ActionEffect] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._eps = eps_twin.EpsState(soc=self.state.battery_soc)
        self._tcs = tcs_twin.TcsState(temperature_c=self.state.battery_temp_c)
        self._adcs = adcs_twin.AdcsState(
            attitude_error_deg=self.state.attitude_error_deg,
            body_rate_deg_s=self.state.body_rate_deg_s,
            wheel_rpm=self.state.wheel_rpm,
        )
        self._last_load_w = self.state.total_load_w

    def send(self, command: str) -> UplinkResult:
        command = command.strip().upper()
        self.sent.append(command)

        if not actions.is_registered(command):
            return UplinkResult(command, False, "rejected: not a known spacecraft command")
        if command in self.reject:
            return UplinkResult(command, False, "rejected by onboard command handler")

        if command in self.accept_without_effect:
            # Acknowledged, not honoured. Nothing is added to the active effects,
            # so the parameter check afterwards is the only thing that can notice.
            self._integrate()
            return UplinkResult(command, True, "acknowledged (no effect observed)")

        self._active.append(actions.resolve(command))
        self._integrate()
        return UplinkResult(command, True, "acknowledged")

    def _integrate(self) -> None:
        effect = (
            actions.combine(self._active)
            if self._active
            else actions.ACTION_REGISTRY["NO_OP"]
        )
        heater_w = min(
            self.state.heater_capacity_w,
            max(0.0, self.state.heater_w + effect.heater_delta_w),
        )
        achieved_heater_delta = heater_w - self.state.heater_w
        non_heater_delta = effect.load_delta_w - effect.heater_delta_w
        load_w = max(
            0.0, self.state.total_load_w + non_heater_delta + achieved_heater_delta
        )

        eps_inputs = eps_twin.EpsInputs(
            load_w=load_w,
            solar_current_a=self.state.solar_current_a,
            eclipse=self.state.eclipse,
        )
        tcs_inputs = tcs_twin.TcsInputs(
            heater_w=heater_w,
            internal_heat_w=effect.internal_heat_delta_w,
            eclipse=self.state.eclipse,
        )
        adcs_inputs = adcs_twin.AdcsInputs(
            commanded_rate_deg_s=effect.commanded_slew_deg_s,
            desaturate=effect.wheel_desaturate,
            torque_authority=effect.torque_authority,
        )

        for _ in range(self.settle_steps):
            self._eps = eps_twin.step(self._eps, eps_inputs, eps_twin.EpsParameters(), self.dt)
            self._tcs = tcs_twin.step(self._tcs, tcs_inputs, tcs_twin.TcsParameters(), self.dt)
            self._adcs = adcs_twin.step(
                self._adcs, adcs_inputs, adcs_twin.AdcsParameters(), self.dt
            )
        self._last_load_w = load_w

    def telemetry(self) -> Telemetry:
        load_w = self._last_load_w
        inputs = eps_twin.EpsInputs(
            load_w=load_w,
            solar_current_a=self.state.solar_current_a,
            eclipse=self.state.eclipse,
        )
        return Telemetry(
            battery_voltage_v=eps_twin.terminal_voltage(
                self._eps.soc, inputs, eps_twin.EpsParameters()
            ),
            battery_temp_c=self._tcs.temperature_c,
            attitude_error_deg=abs(self._adcs.attitude_error_deg),
            wheel_rpm=self._adcs.wheel_rpm,
            load_w=load_w,
            battery_soc=self._eps.soc,
        )

    def final_state(self) -> SpacecraftState:
        """The spacecraft state after execution, for a follow-on incident."""
        telemetry = self.telemetry()
        return replace(
            self.state,
            battery_soc=telemetry.battery_soc,
            battery_temp_c=telemetry.battery_temp_c,
            attitude_error_deg=telemetry.attitude_error_deg,
            wheel_rpm=telemetry.wheel_rpm,
            total_load_w=telemetry.load_w,
        )


@dataclass
class RefusingUplink(Uplink):
    """Rejects everything, so the abort path can be tested rather than assumed."""

    state: SpacecraftState
    sent: list[str] = field(default_factory=list)

    def send(self, command: str) -> UplinkResult:
        self.sent.append(command.strip().upper())
        return UplinkResult(command, False, "no uplink: ground station handover in progress")

    def telemetry(self) -> Telemetry:
        return Telemetry(
            battery_voltage_v=eps_twin.terminal_voltage(
                self.state.battery_soc,
                eps_twin.EpsInputs(
                    load_w=self.state.total_load_w,
                    solar_current_a=self.state.solar_current_a,
                    eclipse=self.state.eclipse,
                ),
                eps_twin.EpsParameters(),
            ),
            battery_temp_c=self.state.battery_temp_c,
            attitude_error_deg=self.state.attitude_error_deg,
            wheel_rpm=self.state.wheel_rpm,
            load_w=self.state.total_load_w,
            battery_soc=self.state.battery_soc,
        )


@dataclass
class MqttUplink(Uplink):
    """Publishes commands to the broker the simulator or the Pi rig listens on.

    Telemetry comes from the last message the caller fed in via ``update``, rather
    than being requested synchronously, because the real transport is a
    publish-subscribe bus and pretending otherwise would hide the latency an
    operator has to live with.
    """

    client: object
    topic: str = "vyoma/commands"
    latest: Telemetry | None = None
    sent: list[str] = field(default_factory=list)

    def send(self, command: str) -> UplinkResult:
        command = command.strip().upper()
        self.sent.append(command)
        if not actions.is_registered(command):
            return UplinkResult(command, False, "rejected: not a known spacecraft command")
        try:
            info = self.client.publish(self.topic, command, qos=1)  # type: ignore[attr-defined]
            published = getattr(info, "rc", 0) == 0
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            return UplinkResult(command, False, f"publish failed: {exc}")
        return UplinkResult(
            command,
            published,
            "published to broker" if published else "broker refused the publish",
        )

    def update(self, telemetry: Telemetry) -> None:
        self.latest = telemetry

    def telemetry(self) -> Telemetry:
        if self.latest is None:
            raise RuntimeError(
                "no telemetry received since the command sequence started; ARES "
                "cannot confirm parameters without it"
            )
        return self.latest
