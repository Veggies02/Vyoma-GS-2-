"""MQTT bridge: the seam where hardware and simulated telemetry become identical.

    bridge = TelemetryBridge(on_telemetry=..., on_event=...)
    bridge.start()

    python -m backend.bridge --publish        # run the simulator onto the broker

Every payload is validated against schemas.py before it reaches a callback. A message
that does not fit the contract is counted and dropped with the reason, never passed
on half-checked and never silently discarded. That is the whole value of having the
bridge: downstream code can assume its input is well formed because exactly one place
is responsible for checking, and a rig publishing a malformed field finds out from the
rejection counter instead of from a confusing failure three components later.

The Pi 5 rig and the simulator publish the same topics in the same shape, so nothing
past this point can tell them apart - which is what makes it possible to develop
against the simulator and demonstrate on hardware without changing the agents.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

import paho.mqtt.client as mqtt
from pydantic import ValidationError

import config
import schemas


@dataclass
class BridgeStats:
    telemetry_accepted: int = 0
    events_accepted: int = 0
    rejected: int = 0
    rejections: list[str] = field(default_factory=list)

    def reject(self, topic: str, reason: str) -> None:
        self.rejected += 1
        # Bounded, because a rig stuck in a bad-publish loop would otherwise grow
        # this without limit.
        if len(self.rejections) < 50:
            self.rejections.append(f"{topic}: {reason}")


@dataclass
class TelemetryBridge:
    """Subscribes to the broker, validates, and hands on well-formed messages."""

    on_telemetry: Callable[[schemas.TelemetryUpdate], None] | None = None
    on_event: Callable[[schemas.EventLogEntry], None] | None = None
    on_command: Callable[[str], None] | None = None
    host: str = config.MQTT_HOST
    port: int = config.MQTT_PORT
    client_id: str = "vyoma-bridge"
    stats: BridgeStats = field(default_factory=BridgeStats)
    client: mqtt.Client | None = None

    def start(self, timeout: float = 5.0) -> None:
        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2, client_id=self.client_id, clean_session=True
        )
        client.on_connect = self._on_connect
        client.on_message = self._on_message
        client.connect(self.host, self.port, keepalive=30)
        client.loop_start()
        self.client = client

        deadline = time.monotonic() + timeout
        while not client.is_connected() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not client.is_connected():
            raise ConnectionError(
                f"no MQTT broker at {self.host}:{self.port}; start it with "
                "`docker compose up -d mosquitto`"
            )

    def stop(self) -> None:
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
            self.client = None

    def publish_command(self, command: str) -> bool:
        if not self.client:
            raise RuntimeError("bridge is not started")
        info = self.client.publish(config.MQTT_TOPIC_COMMANDS, command, qos=1)
        return info.rc == mqtt.MQTT_ERR_SUCCESS

    def _on_connect(self, client: mqtt.Client, userdata, flags, reason_code, properties=None) -> None:
        client.subscribe(
            [
                (config.MQTT_TOPIC_TELEMETRY, 0),
                (config.MQTT_TOPIC_EVENTS, 1),
                (config.MQTT_TOPIC_COMMANDS, 1),
            ]
        )

    def _on_message(self, client: mqtt.Client, userdata, message: mqtt.MQTTMessage) -> None:
        topic = message.topic
        raw = message.payload.decode("utf-8", errors="replace")

        if topic == config.MQTT_TOPIC_COMMANDS:
            if self.on_command:
                self.on_command(raw.strip().upper())
            return

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            self.stats.reject(topic, f"not JSON: {exc}")
            return

        try:
            if topic == config.MQTT_TOPIC_TELEMETRY:
                update = schemas.TelemetryUpdate.model_validate(payload)
                self.stats.telemetry_accepted += 1
                if self.on_telemetry:
                    self.on_telemetry(update)
            elif topic == config.MQTT_TOPIC_EVENTS:
                entry = schemas.EventLogEntry.model_validate(payload)
                self.stats.events_accepted += 1
                if self.on_event:
                    self.on_event(entry)
            else:
                self.stats.reject(topic, "unexpected topic")
        except ValidationError as exc:
            # Named fields, so a rig author can see which field is wrong rather than
            # guessing why their telemetry is not appearing.
            fields = ", ".join(
                ".".join(str(part) for part in error["loc"]) for error in exc.errors()
            )
            self.stats.reject(topic, f"schema violation on {fields}")


def publish_simulator(
    host: str = config.MQTT_HOST,
    port: int = config.MQTT_PORT,
    interval: float = 1.0,
    ticks: int | None = None,
    fault: str | None = None,
) -> BridgeStats:
    """Run the simulator and publish it to the broker, as the Pi rig would.

    Lets the whole stack be exercised over real MQTT rather than in-process, which
    is the configuration the hardware runs in.
    """
    from backend import simulator as sim_mod

    simulator = sim_mod.Simulator()
    if fault:
        simulator.inject(fault)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="vyoma-simulator")
    client.connect(host, port, keepalive=30)
    client.loop_start()

    stats = BridgeStats()
    try:
        count = 0
        while ticks is None or count < ticks:
            update = simulator.tick()
            client.publish(
                config.MQTT_TOPIC_TELEMETRY, update.model_dump_json(), qos=0
            )
            stats.telemetry_accepted += 1
            for entry in simulator.drain_events():
                client.publish(config.MQTT_TOPIC_EVENTS, entry.model_dump_json(), qos=1)
                stats.events_accepted += 1
            count += 1
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()
    return stats


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="VYOMA MQTT bridge")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="run the simulator and publish it, instead of subscribing",
    )
    parser.add_argument("--host", default=config.MQTT_HOST)
    parser.add_argument("--port", type=int, default=config.MQTT_PORT)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--ticks", type=int, default=None)
    parser.add_argument("--fault", default=None)
    args = parser.parse_args()

    if args.publish:
        print(f"publishing simulator telemetry to {args.host}:{args.port}")
        stats = publish_simulator(
            host=args.host,
            port=args.port,
            interval=args.interval,
            ticks=args.ticks,
            fault=args.fault,
        )
        print(
            f"published {stats.telemetry_accepted} telemetry and "
            f"{stats.events_accepted} event message(s)"
        )
        return 0

    received: list[str] = []
    bridge = TelemetryBridge(
        host=args.host,
        port=args.port,
        on_telemetry=lambda update: received.append(
            f"{update.timestamp} {update.channels.battery_temp:.2f} C "
            f"{update.channels.battery_voltage:.2f} V"
        ),
        on_event=lambda entry: received.append(f"{entry.timestamp} {entry.kind} {entry.detail}"),
    )
    try:
        bridge.start()
    except ConnectionError as exc:
        print(f"FAILED: {exc}")
        return 1

    print(f"subscribed on {args.host}:{args.port}; Ctrl+C to stop")
    try:
        while True:
            time.sleep(1.0)
            while received:
                print("  " + received.pop(0))
    except KeyboardInterrupt:
        pass
    finally:
        bridge.stop()

    print(
        f"accepted {bridge.stats.telemetry_accepted} telemetry, "
        f"{bridge.stats.events_accepted} events, rejected {bridge.stats.rejected}"
    )
    for reason in bridge.stats.rejections:
        print(f"  rejected: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
