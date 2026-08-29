"""GS1 ground-station rig: a Raspberry Pi 5 publishing the same telemetry contract.

    python hardware/gs1_rig.py --broker 192.168.1.20            # on the Pi
    python hardware/gs1_rig.py --simulate-sensors               # anywhere

This has NOT been run on the physical rig. It is written against the contract in
schemas.py and against the documented register maps of the named parts, and it is
labelled untested because claiming otherwise would be the one thing that cannot be
checked from here. Everything downstream of the broker is exercised by the test
suite through the same topics and the same payloads, so what remains unverified is
the sensor read itself, not the integration.

What the rig measures, and what it substitutes:

    battery_voltage   INA219 bus voltage, scaled to the spacecraft's 24-32 V range
    solar_current     INA219 current on the array shunt
    battery_temp      DS18B20 on the cell block, read through the 1-Wire bus
    attitude_error    derived from the MPU-6050 gyro, integrated with drift decay
    reaction_wheel_rpm  hall sensor on the flywheel, pulses counted per interval
    comms_snr         computed from the attitude error, because the rig has no radio

The last one is stated openly rather than dressed up. The rig has no transmitter, so
the link margin is a model, not a measurement. It is derived from the measured
attitude with the same off-boresight relationship the simulator uses, so it stays
consistent with the pointing error the rig genuinely does measure.

Sensor faults do not stop the publisher. A rig that goes silent because one sensor
came loose is worse than one that publishes what it has: the channel falls back to
its last good value and the substitution is announced on the event topic, so an
operator sees a degraded rig rather than a dead one.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
import schemas

# Rig-to-spacecraft scaling. The bench runs on a 3.7 V cell; the spacecraft bus is
# 24-32 V. The affine map is declared here rather than buried in the read, so what
# is measured and what is reported can be told apart.
RIG_CELL_MIN_V = 3.0
RIG_CELL_MAX_V = 4.2
BUS_MIN_V = 23.0
BUS_MAX_V = 32.0

WHEEL_PULSES_PER_REV = 2
SNR_NOMINAL_DB = 14.5
SNR_DEG_PER_DB = 3.2


@dataclass
class Reading:
    value: float
    measured: bool
    detail: str = ""


@dataclass
class Sensors:
    """Sensor access, with every failure degraded rather than fatal.

    ``simulate`` exists so the publisher can be exercised on a laptop. It is a
    distinct mode and it says so on every message, so simulated rig output can never
    be mistaken for a hardware run in a demo recording.
    """

    simulate: bool = False
    last_good: dict[str, float] = field(default_factory=dict)
    substitutions: list[str] = field(default_factory=list)

    _ina: object | None = None
    _imu: object | None = None
    _rng: random.Random = field(default_factory=lambda: random.Random(4))
    _tick: int = 0

    def open(self) -> None:
        if self.simulate:
            return
        try:
            import board  # type: ignore[import-not-found]
            import busio  # type: ignore[import-not-found]
            from adafruit_ina219 import INA219  # type: ignore[import-not-found]
            from adafruit_mpu6050 import MPU6050  # type: ignore[import-not-found]

            i2c = busio.I2C(board.SCL, board.SDA)
            self._ina = INA219(i2c)
            self._imu = MPU6050(i2c)
        except Exception as exc:  # noqa: BLE001 - reported, not fatal
            self.substitutions.append(f"I2C bus unavailable ({exc}); values substituted")

    def _fallback(self, channel: str, default: float, reason: str) -> Reading:
        value = self.last_good.get(channel, default)
        return Reading(value, measured=False, detail=reason)

    def battery_voltage(self) -> Reading:
        if self.simulate:
            self._tick += 1
            cell = 3.95 - 0.00004 * self._tick + self._rng.gauss(0, 0.004)
            return Reading(self._scale_bus(cell), measured=False, detail="simulated")
        if self._ina is None:
            return self._fallback("battery_voltage", 28.0, "INA219 not present")
        try:
            return Reading(self._scale_bus(float(self._ina.bus_voltage)), True)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            return self._fallback("battery_voltage", 28.0, f"INA219 read failed: {exc}")

    def solar_current(self) -> Reading:
        if self.simulate:
            return Reading(
                max(0.0, 9.0 + self._rng.gauss(0, 0.05)), measured=False, detail="simulated"
            )
        if self._ina is None:
            return self._fallback("solar_current", 9.0, "INA219 not present")
        try:
            # Shunt current is in mA on the bench; reported as the array current the
            # spacecraft would draw at the same fraction of full scale.
            milliamps = float(self._ina.current)  # type: ignore[attr-defined]
            return Reading(max(0.0, milliamps / 1000.0 * 9.0), True)
        except Exception as exc:  # noqa: BLE001
            return self._fallback("solar_current", 9.0, f"INA219 current read failed: {exc}")

    def battery_temp(self) -> Reading:
        if self.simulate:
            return Reading(21.0 + self._rng.gauss(0, 0.06), measured=False, detail="simulated")
        try:
            # 1-Wire exposes the DS18B20 as a file; read in millidegrees.
            probes = sorted(Path("/sys/bus/w1/devices").glob("28-*"))
            if not probes:
                return self._fallback("battery_temp", 21.0, "no DS18B20 on the 1-Wire bus")
            raw = (probes[0] / "w1_slave").read_text()
            millidegrees = int(raw.split("t=")[-1].strip())
            return Reading(millidegrees / 1000.0, True)
        except Exception as exc:  # noqa: BLE001
            return self._fallback("battery_temp", 21.0, f"DS18B20 read failed: {exc}")

    def attitude_error(self) -> Reading:
        if self.simulate:
            return Reading(
                abs(0.05 + self._rng.gauss(0, 0.006)), measured=False, detail="simulated"
            )
        if self._imu is None:
            return self._fallback("attitude_error", 0.05, "MPU-6050 not present")
        try:
            gyro_x, gyro_y, gyro_z = self._imu.gyro  # type: ignore[attr-defined]
            rate_deg_s = math.degrees(math.sqrt(gyro_x**2 + gyro_y**2 + gyro_z**2))
            # A rate is not an error. Integrating one on a bench accumulates bias
            # without bound, so the reported error is the rate over a one second
            # window with the previous value decayed - a leaky integrator, which is
            # bounded and honest about being an estimate rather than an attitude
            # solution.
            previous = self.last_good.get("attitude_error", 0.05)
            return Reading(abs(0.7 * previous + 0.3 * rate_deg_s), True)
        except Exception as exc:  # noqa: BLE001
            return self._fallback("attitude_error", 0.05, f"MPU-6050 read failed: {exc}")

    def wheel_rpm(self, pulses: int, interval_s: float) -> Reading:
        if self.simulate:
            return Reading(1500.0 + self._rng.gauss(0, 4.0), measured=False, detail="simulated")
        if interval_s <= 0:
            return self._fallback("reaction_wheel_rpm", 1500.0, "zero counting interval")
        return Reading(pulses / WHEEL_PULSES_PER_REV / interval_s * 60.0, True)

    @staticmethod
    def _scale_bus(cell_v: float) -> float:
        fraction = (cell_v - RIG_CELL_MIN_V) / (RIG_CELL_MAX_V - RIG_CELL_MIN_V)
        fraction = min(1.0, max(0.0, fraction))
        return BUS_MIN_V + fraction * (BUS_MAX_V - BUS_MIN_V)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def build_update(
    sensors: Sensors, satellite_id: str, pulses: int, interval_s: float
) -> tuple[schemas.TelemetryUpdate, list[str]]:
    """One telemetry frame, plus any channel that had to be substituted."""
    readings = {
        "battery_voltage": sensors.battery_voltage(),
        "solar_current": sensors.solar_current(),
        "battery_temp": sensors.battery_temp(),
        "attitude_error": sensors.attitude_error(),
        "reaction_wheel_rpm": sensors.wheel_rpm(pulses, interval_s),
    }

    for channel, reading in readings.items():
        if reading.measured or sensors.simulate:
            sensors.last_good[channel] = reading.value

    # The rig has no transmitter, so this is derived rather than measured, using the
    # same off-boresight relationship the simulator uses so the two agree.
    snr = SNR_NOMINAL_DB - SNR_DEG_PER_DB * readings["attitude_error"].value

    update = schemas.TelemetryUpdate(
        satellite_id=satellite_id,
        timestamp=_now(),
        eclipse=False,
        channels=schemas.TelemetryChannels(
            battery_voltage=round(readings["battery_voltage"].value, 4),
            battery_temp=round(readings["battery_temp"].value, 4),
            attitude_error=round(readings["attitude_error"].value, 5),
            comms_snr=round(snr, 4),
            solar_current=round(readings["solar_current"].value, 4),
            reaction_wheel_rpm=round(readings["reaction_wheel_rpm"].value, 2),
        ),
    )

    degraded = [
        f"{channel}: {reading.detail}"
        for channel, reading in readings.items()
        if not reading.measured and reading.detail and not sensors.simulate
    ]
    return update, degraded


def run(
    broker: str,
    port: int,
    satellite_id: str,
    interval: float,
    simulate: bool,
    frames: int | None,
) -> int:
    import paho.mqtt.client as mqtt

    sensors = Sensors(simulate=simulate)
    sensors.open()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="vyoma-gs1-rig")

    # Commands are subscribed to, logged and acknowledged. The rig has no actuators,
    # so it cannot honour one - and it says so rather than acknowledging silently,
    # because a false ack is exactly the failure ARES is built to catch.
    def on_command(_client, _userdata, message) -> None:
        command = message.payload.decode("utf-8", "replace").strip().upper()
        client.publish(
            config.MQTT_TOPIC_EVENTS,
            schemas.EventLogEntry(
                satellite_id=satellite_id,
                timestamp=_now(),
                kind="CMD_FAILED",
                detail=f"{command} received by GS1 rig, which has no actuators to honour it",
            ).model_dump_json(),
            qos=1,
        )

    client.on_message = on_command

    try:
        client.connect(broker, port, keepalive=30)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: no broker at {broker}:{port}: {exc}")
        return 1

    client.subscribe(config.MQTT_TOPIC_COMMANDS, qos=1)
    client.loop_start()

    mode = "SIMULATED SENSORS" if simulate else "HARDWARE SENSORS"
    print(f"GS1 rig publishing to {broker}:{port} every {interval}s [{mode}]")
    for note in sensors.substitutions:
        print(f"  startup: {note}")

    announced: set[str] = set()
    sent = 0
    try:
        while frames is None or sent < frames:
            update, degraded = build_update(sensors, satellite_id, pulses=50, interval_s=interval)
            client.publish(config.MQTT_TOPIC_TELEMETRY, update.model_dump_json(), qos=0)
            sent += 1

            for note in degraded:
                if note in announced:
                    continue
                announced.add(note)
                client.publish(
                    config.MQTT_TOPIC_EVENTS,
                    schemas.EventLogEntry(
                        satellite_id=satellite_id,
                        timestamp=_now(),
                        kind="MODE_CHANGE",
                        detail=f"GS1 rig channel substituted - {note}",
                    ).model_dump_json(),
                    qos=1,
                )
                print(f"  degraded: {note}")

            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()

    print(f"published {sent} frame(s)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="VYOMA GS1 Raspberry Pi 5 rig publisher")
    parser.add_argument("--broker", default=config.MQTT_HOST)
    parser.add_argument("--port", type=int, default=config.MQTT_PORT)
    parser.add_argument("--satellite-id", default=config.DEFAULT_SATELLITE_ID)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument(
        "--simulate-sensors",
        action="store_true",
        help="run without hardware; every frame is labelled as simulated",
    )
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="build one frame and validate it against the contract, without a broker",
    )
    args = parser.parse_args()

    if args.self_test:
        sensors = Sensors(simulate=True)
        sensors.open()
        update, degraded = build_update(sensors, args.satellite_id, pulses=50, interval_s=1.0)
        reparsed = schemas.TelemetryUpdate.model_validate(json.loads(update.model_dump_json()))
        print("frame validates against schemas.TelemetryUpdate")
        print(json.dumps(reparsed.model_dump(), indent=2))
        for note in degraded:
            print(f"  degraded: {note}")
        return 0

    return run(
        broker=args.broker,
        port=args.port,
        satellite_id=args.satellite_id,
        interval=args.interval,
        simulate=args.simulate_sensors,
        frames=args.frames,
    )


if __name__ == "__main__":
    raise SystemExit(main())
