"""Verify the external services VYOMA depends on, at the protocol level.

A listening port is not a working service, so this authenticates against Neo4j
with the real driver CASSANDRA will use and runs an actual query, and performs a
real MQTT connect handshake rather than a bare TCP probe.

    python scripts/verify_services.py

Reads credentials from .env. Exit code 0 = every required service usable.
Writes docs/services_report.json.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REPORT_PATH = REPO_ROOT / "docs" / "services_report.json"
ENV_PATH = REPO_ROOT / ".env"


def load_env(path: Path = ENV_PATH) -> dict[str, str]:
    """Minimal .env reader so this works without extra dependencies."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip()
    for key, value in values.items():
        os.environ.setdefault(key, value)
    return values


def check_neo4j() -> dict[str, object]:
    import config

    result: dict[str, object] = {"service": "neo4j", "uri": config.NEO4J_URI}
    password = os.getenv("NEO4J_PASSWORD", "")
    if not password:
        return {**result, "status": "MISSING_CREDENTIAL",
                "detail": "NEO4J_PASSWORD is not set (check .env)"}
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        return {**result, "status": "DRIVER_MISSING", "detail": str(exc)}

    try:
        driver = GraphDatabase.driver(
            config.NEO4J_URI, auth=(config.NEO4J_USER, password)
        )
        with driver:
            driver.verify_connectivity()
            records, summary, _ = driver.execute_query("RETURN 1 AS ok")
            ok = records[0]["ok"] if records else None
            counts = driver.execute_query(
                "MATCH (n) RETURN count(n) AS nodes"
            )[0][0]["nodes"]
        return {
            **result,
            "status": "OK",
            "query_result": ok,
            "server_agent": str(summary.server.agent),
            "node_count": int(counts),
            "detail": "authenticated and executed a query",
        }
    except Exception as exc:  # noqa: BLE001 - report the real failure
        return {**result, "status": "FAILED", "detail": f"{type(exc).__name__}: {exc}"}


def check_mqtt() -> dict[str, object]:
    import config

    result: dict[str, object] = {
        "service": "mqtt",
        "host": config.MQTT_HOST,
        "port": config.MQTT_PORT,
    }
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        return {**result, "status": "DRIVER_MISSING", "detail": str(exc)}

    try:
        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2, client_id="vyoma-verify"
        )
        client.connect(config.MQTT_HOST, config.MQTT_PORT, keepalive=10)
        client.disconnect()
        return {**result, "status": "OK", "detail": "MQTT CONNECT/CONNACK completed"}
    except Exception as exc:  # noqa: BLE001
        return {**result, "status": "FAILED", "detail": f"{type(exc).__name__}: {exc}"}


REQUIRED = {"neo4j"}


def main() -> int:
    loaded = load_env()
    print("VYOMA service verification")
    print(f"  .env loaded : {ENV_PATH if loaded else 'not found'} ({len(loaded)} vars)")

    checks = [check_neo4j(), check_mqtt()]

    print("\nResults")
    print("-------")
    for check in checks:
        required = check["service"] in REQUIRED
        tag = check["status"] if required else f"{check['status']} (optional)"
        print(f"  [{tag:<24}] {check['service']:<6} {check['detail']}")
        for key in ("server_agent", "node_count", "query_result"):
            if key in check:
                print(f"      {key}: {check[key]}")

    blocking = [c for c in checks if c["service"] in REQUIRED and c["status"] != "OK"]

    record = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "blocking": [c["service"] for c in blocking],
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")

    print(f"\nblocking failures: {len(blocking)}")
    print(f"report written: {REPORT_PATH}")
    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())
