"""Run every PROMETHEUS scenario and print what the twins actually decided.

This is the evidence behind the claim that the digital twin can reject a plan.
It runs real ODE integrations and prints the verdict, the margins and the exact
step at which any limit was breached, plus the list of options that would be
offered to an operator.

    python scripts/prometheus_demo.py

Writes docs/prometheus_validation.json for the record.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from prometheus import agent, scenarios  # noqa: E402

REPORT_PATH = REPO_ROOT / "docs" / "prometheus_validation.json"


def main() -> int:
    print("PROMETHEUS digital-twin validation")
    print(f"horizon: {config.TWIN_SIM_STEPS} steps at {config.TWIN_SIM_DT_S}s resolution")
    print(
        "hard limits: "
        f"Vbatt >= {config.BATTERY_VOLTAGE_MIN_V}V, "
        f"Tbatt <= {config.BATTERY_TEMP_MAX_C}C, "
        f"attitude error <= {config.ATTITUDE_ERROR_MAX_DEG}deg, "
        f"sunlit power deficit <= {config.POWER_DEFICIT_MAX_W}W"
    )

    record: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "horizon_steps": config.TWIN_SIM_STEPS,
        "dt_s": config.TWIN_SIM_DT_S,
        "limits": {
            "battery_voltage_min_v": config.BATTERY_VOLTAGE_MIN_V,
            "battery_temp_max_c": config.BATTERY_TEMP_MAX_C,
            "attitude_error_max_deg": config.ATTITUDE_ERROR_MAX_DEG,
            "power_deficit_max_w": config.POWER_DEFICIT_MAX_W,
        },
        "scenarios": [],
    }

    exit_code = 0

    for scenario in scenarios.all_scenarios():
        print(f"\n{'=' * 78}")
        print(f"{scenario.scenario_id}  [{scenario.anomaly_type}]")
        print(f"{scenario.description}")
        print("=" * 78)

        started = time.perf_counter()
        results = agent.validate_options(scenario.options, scenario.state)
        elapsed = time.perf_counter() - started

        offered = agent.safe_options(results)
        offered_ids = [option.option.option_id for option in offered]

        scenario_record: dict[str, object] = {
            "scenario_id": scenario.scenario_id,
            "anomaly_type": scenario.anomaly_type,
            "description": scenario.description,
            "wall_clock_s": round(elapsed, 3),
            "options": [],
            "offered_to_operator": offered_ids,
        }

        for result in results:
            marker = "TWIN_OK  " if result.is_safe else "UNSAFE   "
            print(f"\n  [{marker}] {result.option.option_id}: {result.option.name}")
            print(f"      risk={result.option.risk_level}  steps={len(result.option.steps)}")
            for step in result.option.steps:
                print(f"        {step.step_id}  {step.action}  ({step.target_subsystem})")
            if result.margins:
                print(
                    "      min V={:.2f}  max T={:.2f}C  max att err={:.3f}deg  "
                    "peak load={:.0f}W".format(
                        result.margins["min_battery_voltage_v"],
                        result.margins["max_battery_temp_c"],
                        result.margins["max_attitude_error_deg"],
                        result.margins["peak_load_w"],
                    )
                )
            for violation in result.violations:
                print(
                    f"      VIOLATION {violation.constraint}: observed "
                    f"{violation.observed:.3f} vs limit {violation.limit:.3f} "
                    f"at step {violation.step_index}"
                )
            print(f"      {result.twin_summary}")

            scenario_record["options"].append(
                {
                    "option_id": result.option.option_id,
                    "name": result.option.name,
                    "verdict": result.verdict,
                    "margins": {k: round(v, 4) for k, v in result.margins.items()},
                    "violations": [v.model_dump() for v in result.violations],
                    "twin_summary": result.twin_summary,
                    "trajectory_steps": len(result.trajectory),
                }
            )

        print(f"\n  simulated {len(results)} option(s) in {elapsed:.2f}s")
        print(f"  offered to operator : {offered_ids or 'NONE'}")
        rejected = [r.option.option_id for r in results if not r.is_safe]
        print(f"  withheld as UNSAFE  : {rejected or 'NONE'}")

        # The gate must discriminate: reject what should fail, pass what should not.
        for option_id, expected_constraint in scenario.expected_unsafe.items():
            result = next(r for r in results if r.option.option_id == option_id)
            breached = {v.constraint for v in result.violations}
            if result.is_safe:
                print(f"  GATE FAILURE: {option_id} should have been rejected but passed")
                exit_code = 1
            elif expected_constraint not in breached:
                print(
                    f"  GATE FAILURE: {option_id} was rejected on {sorted(breached)}, "
                    f"expected {expected_constraint}"
                )
                exit_code = 1
            if option_id in offered_ids:
                print(f"  GATE FAILURE: {option_id} reached the operator despite being UNSAFE")
                exit_code = 1
        if not offered_ids:
            print("  NOTE: no option survived - a twin that rejects everything is useless")

        record["scenarios"].append(scenario_record)

    record["gate_status"] = "PASS" if exit_code == 0 else "FAIL"

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\n{'=' * 78}")
    print(f"gate status: {record['gate_status']}")
    print(f"report written: {REPORT_PATH}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
