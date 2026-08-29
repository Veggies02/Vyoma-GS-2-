"""Measure how long each injectable fault takes to become detectable.

    python scripts/measure_faults.py

This exists because the settling time per fault in `backend/simulator.py` is a
number that has to come from somewhere, and a guess is how the slow faults came to
be missed: one shared default was long enough for a saturated wheel, which is out of
limits on the first tick, and far too short for a battery that has to physically heat
up or a pack that has to discharge. Each `Fault.develops_in_s` is set from the
detection time this script reports, with margin.

Re-run it after changing the thermal model, the mission limits or the monitor. If a
measured time creeps up past the settling time declared for that fault, injecting it
will report a healthy spacecraft, and `tests/test_backend_gate.py` fails on exactly
that.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import monitor as monitor_mod
from backend import simulator as simulator_mod

# Long enough that a fault which never develops is reported as such rather than
# being cut off by the limit of the search.
HORIZON_S = 6000.0


def measure(key: str) -> dict[str, object]:
    simulator = simulator_mod.Simulator()
    monitor = monitor_mod.LiveMonitor()
    fault = simulator.inject(key)

    steps = int(HORIZON_S / simulator.dt)
    early_at: float | None = None
    detected_at: float | None = None
    update = None

    for step in range(1, steps + 1):
        update = simulator.tick()
        reading = monitor.observe(update)
        if early_at is None and reading.early_warning is not None:
            early_at = step * simulator.dt
        if reading.opens_incident:
            detected_at = step * simulator.dt
            break

    channels = update.channels if update is not None else None
    return {
        "fault": key,
        "label": fault.label,
        "declared_develops_in_s": fault.develops_in_s,
        "early_warning_at_s": early_at,
        "detected_at_s": detected_at,
        "margin_s": (
            None if detected_at is None else round(fault.develops_in_s - detected_at, 1)
        ),
        "sufficient": detected_at is not None and detected_at <= fault.develops_in_s,
        "channels_at_detection": (
            None if channels is None else json.loads(channels.model_dump_json())
        ),
    }


def main() -> int:
    results = [measure(key) for key in simulator_mod.FAULTS]

    print("fault development times")
    print("-" * 78)
    print(f"{'fault':24s} {'early':>8s} {'detected':>9s} {'declared':>9s} {'margin':>8s}")
    for row in results:
        early = "-" if row["early_warning_at_s"] is None else f"{row['early_warning_at_s']:.0f}"
        found = "never" if row["detected_at_s"] is None else f"{row['detected_at_s']:.0f}"
        margin = "-" if row["margin_s"] is None else f"{row['margin_s']:.0f}"
        flag = "" if row["sufficient"] else "   <-- settling time too short"
        print(
            f"{row['fault']:24s} {early:>8s} {found:>9s} "
            f"{row['declared_develops_in_s']:>9.0f} {margin:>8s}{flag}"
        )

    short = [row["fault"] for row in results if not row["sufficient"]]
    report = REPO_ROOT / "docs" / "fault_development.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps({"horizon_s": HORIZON_S, "faults": results}, indent=2), encoding="utf-8"
    )
    print()
    print(f"report written: {report}")

    if short:
        print()
        print(
            "these faults are not detectable within their declared settling time, so "
            f"injecting them reports a healthy spacecraft: {', '.join(short)}"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
