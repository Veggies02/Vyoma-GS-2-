"""Step 2 - environment verification.

Reports the actual state of this machine: interpreter, installed packages,
external tools, credentials and service reachability. Uses the standard library
only, so it runs before anything has been installed.

Everything printed here is observed at run time. Nothing is assumed, and a
missing item is reported as missing rather than worked around.

    python scripts/verify_env.py

Exit code 0 = every required item present. Exit code 1 = something required is
missing (details in the report and in docs/env_report.json).
"""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import json
import os
import platform
import shutil
import socket
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "docs" / "env_report.json"

MIN_PYTHON = (3, 11)

# (import name, distribution name, why it is needed, required?)
PACKAGES: tuple[tuple[str, str, str, bool], ...] = (
    ("numpy", "numpy", "telemetry arrays, windowing", True),
    ("pandas", "pandas", "labeled_anomalies.csv parsing", True),
    ("scipy", "scipy", "PROMETHEUS twin ODE integration", True),
    ("matplotlib", "matplotlib", "exploration plots", True),
    ("torch", "torch", "ARGUS LSTM autoencoder", True),
    ("sklearn", "scikit-learn", "precision/recall/F1/AUC in metrics.json", True),
    ("fastapi", "fastapi", "backend HTTP + WebSocket", True),
    ("uvicorn", "uvicorn", "ASGI server", True),
    ("pydantic", "pydantic", "shared schema validation", True),
    ("multipart", "python-multipart", "FastAPI form handling", False),
    ("langgraph", "langgraph", "agent pipeline + approval interrupt", True),
    ("langchain_core", "langchain-core", "LangGraph message primitives", True),
    ("neo4j", "neo4j", "CASSANDRA causal graph driver", True),
    ("paho.mqtt", "paho-mqtt", "telemetry transport bridge", True),
    ("reportlab", "reportlab", "CHRONICLE PDF runbook export", True),
    ("pytest", "pytest", "gate tests", True),
    ("pytest_asyncio", "pytest-asyncio", "async backend tests", False),
    ("httpx", "httpx", "backend endpoint tests", False),
    ("anthropic", "anthropic", "LLM synthesis (template fallback if absent)", False),
)

TOOLS: tuple[tuple[str, str, bool], ...] = (
    ("git", "version control", True),
    ("docker", "Neo4j (and optional Mosquitto) containers", True),
    ("node", "frontend tooling (optional, dashboard is static)", False),
)

CREDENTIALS: tuple[tuple[str, str, bool], ...] = (
    ("ANTHROPIC_API_KEY", "CASSANDRA/HERMES LLM synthesis", False),
    ("NEO4J_PASSWORD", "CASSANDRA graph auth", True),
)

# Reachability probes only: a TCP connect, no protocol handshake, no writes.
SERVICES: tuple[tuple[str, str, int, bool], ...] = (
    ("Neo4j (bolt)", "localhost", 7687, True),
    ("MQTT broker", "localhost", 1883, True),
)

EXPECTED_DIRS = (
    "argus/trained_models",
    "backend",
    "cassandra",
    "chronicle",
    "data/test",
    "data/train",
    "docs",
    "exploration",
    "frontend",
    "hardware/gs1/firmware",
    "hermes",
    "orchestration",
    "prometheus",
    "scripts",
    "tests",
)

OK = "OK"
MISSING = "MISSING"
UNREACHABLE = "UNREACHABLE"


@dataclass
class Check:
    name: str
    status: str
    required: bool
    detail: str = ""

    @property
    def blocking(self) -> bool:
        return self.required and self.status != OK


@dataclass
class Report:
    generated_at: str
    python: dict[str, object] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)


def _version(distribution: str) -> str:
    try:
        return md.version(distribution)
    except md.PackageNotFoundError:
        return "unknown"


def check_python() -> tuple[dict[str, object], Check]:
    info: dict[str, object] = {
        "version": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "store_python": "WindowsApps" in sys.executable,
    }
    if sys.version_info[:2] < MIN_PYTHON:
        need = ".".join(str(p) for p in MIN_PYTHON)
        check = Check("python>=%s" % need, MISSING, True, f"found {info['version']}")
    else:
        check = Check("python", OK, True, str(info["version"]))
    return info, check


def check_packages() -> list[Check]:
    results: list[Check] = []
    for import_name, dist, why, required in PACKAGES:
        try:
            found = importlib.util.find_spec(import_name) is not None
        except (ImportError, ValueError):
            found = False
        if found:
            results.append(Check(dist, OK, required, _version(dist)))
        else:
            results.append(Check(dist, MISSING, required, why))
    return results


def check_torch_device() -> Check | None:
    """Only meaningful once torch is installed; decides CPU vs GPU epoch budget."""
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - report, never swallow silently
        return Check("torch device", MISSING, False, f"import failed: {exc}")
    if torch.cuda.is_available():
        return Check("torch device", OK, False, f"CUDA: {torch.cuda.get_device_name(0)}")
    return Check("torch device", OK, False, "CPU only (no CUDA device visible)")


def check_tools() -> list[Check]:
    results: list[Check] = []
    for tool, why, required in TOOLS:
        path = shutil.which(tool)
        results.append(
            Check(tool, OK if path else MISSING, required, path or f"not on PATH - {why}")
        )
    return results


def check_credentials() -> list[Check]:
    results: list[Check] = []
    for var, why, required in CREDENTIALS:
        present = bool(os.getenv(var, "").strip())
        results.append(
            Check(
                var,
                OK if present else MISSING,
                required,
                "set (value not printed)" if present else f"unset - {why}",
            )
        )
    return results


def check_services(timeout: float = 1.0) -> list[Check]:
    results: list[Check] = []
    for label, host, port, required in SERVICES:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                status, detail = OK, f"{host}:{port} accepting connections"
        except OSError as exc:
            status, detail = UNREACHABLE, f"{host}:{port} - {exc.strerror or exc}"
        results.append(Check(label, status, required, detail))
    return results


def check_dirs() -> list[Check]:
    results: list[Check] = []
    for rel in EXPECTED_DIRS:
        path = REPO_ROOT / rel
        results.append(
            Check(
                f"dir {rel}",
                OK if path.is_dir() else MISSING,
                True,
                str(path) if path.is_dir() else "not created",
            )
        )
    return results


def _print_section(title: str, checks: list[Check]) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    width = max((len(c.name) for c in checks), default=0)
    for c in checks:
        tag = c.status if c.status == OK else f"{c.status}{'' if c.required else ' (optional)'}"
        print(f"  [{tag:<22}] {c.name:<{width}}  {c.detail}")


def main() -> int:
    py_info, py_check = check_python()

    sections: list[tuple[str, list[Check]]] = [("Interpreter", [py_check])]

    packages = check_packages()
    device = check_torch_device()
    if device is not None:
        packages.append(device)
    sections.append(("Python packages", packages))
    sections.append(("External tools", check_tools()))
    sections.append(("Credentials", check_credentials()))
    sections.append(("Service reachability (TCP connect only)", check_services()))
    sections.append(("Repository layout", check_dirs()))

    print("VYOMA environment verification")
    print(f"repo: {REPO_ROOT}")
    print(f"python: {py_info['version']}  ({py_info['executable']})")
    print(f"virtualenv: {py_info['in_virtualenv']}")
    if py_info["store_python"] and not py_info["in_virtualenv"]:
        print(
            "  note: this is the Microsoft Store Python and no virtualenv is active;\n"
            "        installs land in a sandboxed per-user path. A venv is recommended."
        )

    all_checks: list[Check] = []
    for title, checks in sections:
        _print_section(title, checks)
        all_checks.extend(checks)

    blocking = [c for c in all_checks if c.blocking]
    optional_missing = [c for c in all_checks if not c.required and c.status != OK]

    print("\nSummary")
    print("-------")
    print(f"  checks run          : {len(all_checks)}")
    print(f"  blocking failures   : {len(blocking)}")
    print(f"  optional not present: {len(optional_missing)}")
    for c in blocking:
        print(f"    BLOCKING  {c.name}: {c.status} ({c.detail})")

    report = Report(
        generated_at=datetime.now(timezone.utc).isoformat(),
        python=py_info,
        checks=all_checks,
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(f"\nreport written: {REPORT_PATH}")

    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())
