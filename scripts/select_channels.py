"""Choose the ARGUS starter channels and record why each was chosen.

Telemanom channel IDs are anonymised. The official telemanom README documents
only two prefix meanings - P is power and R is radiation - so any other
subsystem reading is an assignment we make for the demo narrative, not a fact
about the data. This script keeps that distinction explicit in its output so a
mapping we invented can never be presented as documented NASA semantics.

    python scripts/select_channels.py --inventory   # list every family
    python scripts/select_channels.py               # select and record

Writes docs/channel_selection.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from exploration import utils  # noqa: E402

REPORT_PATH = REPO_ROOT / "docs" / "channel_selection.json"

# Prefix meanings stated in the telemanom README.
DOCUMENTED_PREFIXES = {"P": "power", "R": "radiation"}

# VYOMA subsystem for each channel family. Only P carries a documented meaning;
# the rest are assigned so the demo can tell a coherent subsystem story.
SUBSYSTEM_MAP: dict[str, str] = {
    "P": "EPS",
    "T": "TCS",
    "E": "ADCS",
    "D": "COMM",
}

# A channel is only useful for the demo if it has labelled anomalies to detect,
# enough history to train on, and an anomaly fraction that is neither trivial
# nor so large that "always anomalous" would score well.
MIN_TRAIN_LENGTH = config.WINDOW_LENGTH * 20
MIN_ANOMALY_FRACTION = 0.005
MAX_ANOMALY_FRACTION = 0.35

# A flat or nearly flat training series is reconstructed perfectly, driving the
# validation error and therefore the percentile threshold to zero. Every test
# window then exceeds it, which looks like excellent recall and means nothing.
# D-14 was selected before this filter existed and produced exactly that. The
# limits live in config so argus/train.py rejects on the same rule.
MIN_TRAIN_STD = config.MIN_TRAIN_STD
MIN_TRAIN_UNIQUE_VALUES = config.MIN_TRAIN_UNIQUE_VALUES

# Training-side variability is not sufficient. D-6 passed every filter above and
# still produced a near-worthless channel: its test series sits at -0.997 with a
# standard deviation of 0.0016 outside its single anomaly, a full 2.0 training
# sigma below the training baseline. A model fitted on the training period is
# then answering a question about a different operating regime, and its error
# measures that shift instead of the anomaly. Both sides of the split have to
# carry signal, and the two baselines have to be comparable.
MIN_TEST_STD = config.MIN_TRAIN_STD
MIN_TEST_UNIQUE_VALUES = config.MIN_TRAIN_UNIQUE_VALUES
MAX_MEAN_SHIFT_SIGMA = 1.5


def load_summaries() -> list[dict]:
    """Prefer the verified dataset report; fall back to recomputing it."""
    report_path = REPO_ROOT / "docs" / "dataset_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        summaries = report.get("channel_summaries")
        if summaries:
            return summaries
    labels = utils.load_labeled_anomalies()
    channels = sorted(set(utils.list_channels("train")) & set(utils.list_channels("test")))
    from dataclasses import asdict

    return [
        asdict(utils.summarize_channel(c, labels))
        for c in channels
        if not labels.loc[labels["chan_id"] == c].empty
    ]


def score(summary: dict) -> tuple:
    """Rank candidates: usable anomaly fraction first, then longest history."""
    fraction = summary["anomaly_fraction"]
    balanced = abs(fraction - 0.08)
    return (round(balanced, 3), -summary["train_length"])


REQUIRED_FIELDS = (
    "train_std",
    "train_unique_values",
    "test_std",
    "test_unique_values",
    "mean_shift_sigma",
)


def is_usable(summary: dict) -> bool:
    missing = [field for field in REQUIRED_FIELDS if summary.get(field) is None]
    if missing:
        raise SystemExit(
            f"docs/dataset_report.json is missing {', '.join(missing)}.\n"
            "re-run: python scripts/verify_dataset.py"
        )
    return (
        not summary["problems"]
        and not summary["has_nan"]
        and not summary.get("is_constant_train", False)
        and summary["n_anomaly_sequences"] > 0
        and summary["train_length"] >= MIN_TRAIN_LENGTH
        and summary["train_std"] >= MIN_TRAIN_STD
        and summary["train_unique_values"] >= MIN_TRAIN_UNIQUE_VALUES
        and summary["test_std"] >= MIN_TEST_STD
        and summary["test_unique_values"] >= MIN_TEST_UNIQUE_VALUES
        and summary["mean_shift_sigma"] <= MAX_MEAN_SHIFT_SIGMA
        and MIN_ANOMALY_FRACTION <= summary["anomaly_fraction"] <= MAX_ANOMALY_FRACTION
    )


def print_inventory(families: dict[str, list[dict]]) -> None:
    print("\nChannel family inventory")
    print("-" * 96)
    print(
        f"{'fam':<4} {'chans':>5} {'usable':>6} {'craft':<9} {'meaning':<22} "
        f"best candidate (train/test/seqs/frac)"
    )
    print("-" * 96)
    for family in sorted(families):
        entries = families[family]
        usable = [e for e in entries if is_usable(e)]
        crafts = ",".join(sorted({e["spacecraft"] for e in entries}))
        if family in DOCUMENTED_PREFIXES:
            meaning = f"{DOCUMENTED_PREFIXES[family]} (documented)"
        else:
            meaning = "undocumented"
        if usable:
            best = min(usable, key=score)
            detail = (
                f"{best['channel_id']:<6} {best['train_length']:>5}/"
                f"{best['test_length']:>5}/{best['n_anomaly_sequences']}/"
                f"{best['anomaly_fraction']:.3f}"
            )
        else:
            detail = "none usable"
        print(
            f"{family:<4} {len(entries):>5} {len(usable):>6} {crafts:<9} "
            f"{meaning:<22} {detail}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory", action="store_true", help="list channel families and exit"
    )
    args = parser.parse_args()

    summaries = load_summaries()
    families: dict[str, list[dict]] = defaultdict(list)
    for summary in summaries:
        families[summary["channel_id"].split("-")[0]].append(summary)

    print("ARGUS starter channel selection")
    print(f"channels available : {len(summaries)}")
    print(f"selection filters  : train_length >= {MIN_TRAIN_LENGTH}, ")
    print(
        f"                     {MIN_ANOMALY_FRACTION} <= anomaly_fraction "
        f"<= {MAX_ANOMALY_FRACTION}, labelled anomalies present"
    )
    print(
        f"                     train_std and test_std >= {MIN_TRAIN_STD:g}, "
        f">= {MIN_TRAIN_UNIQUE_VALUES} distinct values on both splits"
    )
    print(
        f"                     train/test mean shift <= {MAX_MEAN_SHIFT_SIGMA} "
        "training sigma"
    )

    print_inventory(families)

    if args.inventory:
        return 0

    selection: list[dict] = []
    problems: list[str] = []

    print("\nSelected channels")
    print("-" * 96)
    for family, subsystem in SUBSYSTEM_MAP.items():
        candidates = [e for e in families.get(family, []) if is_usable(e)]
        if not candidates:
            problems.append(
                f"family {family} (mapped to {subsystem}) has no channel meeting the filters"
            )
            print(f"  {subsystem:<5} <- {family}-*   NO USABLE CHANNEL")
            continue
        best = min(candidates, key=score)
        documented = family in DOCUMENTED_PREFIXES
        provenance = (
            f"prefix '{family}' documented as {DOCUMENTED_PREFIXES[family]} in the "
            "telemanom README"
            if documented
            else (
                f"prefix '{family}' has no documented meaning; mapped to {subsystem} "
                "for the VYOMA demo narrative only"
            )
        )
        selection.append(
            {
                "channel_id": best["channel_id"],
                "subsystem": subsystem,
                "family": family,
                "spacecraft": best["spacecraft"],
                "n_columns": best["n_columns"],
                "train_length": best["train_length"],
                "test_length": best["test_length"],
                "n_anomaly_sequences": best["n_anomaly_sequences"],
                "anomaly_fraction": best["anomaly_fraction"],
                "subsystem_mapping_is_documented": documented,
                "provenance": provenance,
            }
        )
        flag = "documented" if documented else "ASSIGNED"
        print(
            f"  {subsystem:<5} <- {best['channel_id']:<6} {best['spacecraft']:<5} "
            f"train={best['train_length']:>5} test={best['test_length']:>5} "
            f"seqs={best['n_anomaly_sequences']} frac={best['anomaly_fraction']:.3f} "
            f"[{flag}]"
        )

    print("\nProvenance")
    print("-" * 96)
    for entry in selection:
        print(f"  {entry['channel_id']:<6} {entry['provenance']}")

    record = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_length": config.WINDOW_LENGTH,
        "filters": {
            "min_train_length": MIN_TRAIN_LENGTH,
            "min_anomaly_fraction": MIN_ANOMALY_FRACTION,
            "max_anomaly_fraction": MAX_ANOMALY_FRACTION,
        },
        "documented_prefixes": DOCUMENTED_PREFIXES,
        "selection": selection,
        "problems": problems,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")

    print(f"\nselected {len(selection)} channel(s)")
    for problem in problems:
        print(f"  PROBLEM {problem}")
    print(f"report written: {REPORT_PATH}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
