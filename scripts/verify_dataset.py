"""Step 3 - dataset verification for the NASA SMAP/MSL Telemanom data.

Confirms the real dataset is on disk in the exact layout the rest of VYOMA
assumes, and cross-checks the arrays against labeled_anomalies.csv:

    data/train/<CHAN>.npy   shape (n, 25)
    data/test/<CHAN>.npy    shape (n, 25)
    labeled_anomalies.csv   at the repo root

    python scripts/verify_dataset.py [--limit N]

Exit code 0 = dataset present and usable. Exit code 1 = missing or malformed;
nothing downstream (training, evaluation, metrics) may run until this passes.
This script never creates, fills in or fabricates data - it only reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from exploration import utils  # noqa: E402

REPORT_PATH = REPO_ROOT / "docs" / "dataset_report.json"

# Reference figures published with the telemanom dataset. Treated as a sanity
# hint only: a mismatch is a warning to investigate, not an automatic failure.
# The CSV has 82 rows but 81 unique channels - P-2 is listed twice, once per
# expert anomaly report, and those windows are unioned into its ground truth.
REFERENCE_CSV_ROWS = 82
REFERENCE_UNIQUE_CHANNELS = 81
REFERENCE_ANOMALY_SEQUENCES = 105
REFERENCE_PER_SPACECRAFT = {"SMAP": 55, "MSL": 27}

DOWNLOAD_HINT = """
The dataset is not in this repository by design (it is gitignored). To supply it:

  1. Primary source (telemanom data.zip):
       https://s3-us-west-2.amazonaws.com/telemanom/data.zip
     Kaggle mirror if that URL is unreachable:
       patrickfleith/nasa-anomaly-detection-dataset-smap-msl
  2. Unzip so the .npy files land directly in:
       {train}
       {test}
     with no extra nesting (not data/data/train/...).
  3. labeled_anomalies.csv comes from the telemanom GitHub repo itself
     (github.com/khundman/telemanom), not from data.zip. Place it at:
       {csv}
  4. Re-run: python scripts/verify_dataset.py
"""


def find_stray_npy(limit: int = 5) -> list[Path]:
    """Detect .npy files nested deeper than data/train and data/test."""
    if not config.DATA_DIR.is_dir():
        return []
    expected = {config.TRAIN_DIR.resolve(), config.TEST_DIR.resolve()}
    stray: list[Path] = []
    for path in config.DATA_DIR.rglob("*.npy"):
        if path.parent.resolve() not in expected:
            stray.append(path)
            if len(stray) >= limit:
                break
    return stray


def select_starter_channels(summaries: list[utils.ChannelSummary], count: int) -> list[str]:
    """Pick training channels from the real data: one per channel-letter family,
    preferring clean, long series that contain labelled anomalies."""
    usable = [
        s
        for s in summaries
        if not s.problems and s.n_anomaly_sequences > 0 and not s.has_nan
    ]
    usable.sort(key=lambda s: (-s.train_length, s.channel_id))
    chosen: list[str] = []
    seen_families: set[str] = set()
    for summary in usable:
        family = summary.channel_id.split("-")[0]
        if family in seen_families:
            continue
        seen_families.add(family)
        chosen.append(summary.channel_id)
        if len(chosen) >= count:
            break
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="only inspect the first N channels (0 = all)",
    )
    args = parser.parse_args()

    print("VYOMA dataset verification")
    print(f"repo        : {REPO_ROOT}")
    print(f"data dir    : {config.DATA_DIR}")
    print(f"labels csv  : {config.LABELED_ANOMALIES_CSV}")

    problems: list[str] = []
    warnings: list[str] = []
    report: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(config.DATA_DIR),
        "labels_csv": str(config.LABELED_ANOMALIES_CSV),
    }

    # ---- presence -------------------------------------------------------
    train_exists = config.TRAIN_DIR.is_dir()
    test_exists = config.TEST_DIR.is_dir()
    csv_exists = config.LABELED_ANOMALIES_CSV.is_file()

    train_files = sorted(config.TRAIN_DIR.glob("*.npy")) if train_exists else []
    test_files = sorted(config.TEST_DIR.glob("*.npy")) if test_exists else []

    print("\nPresence")
    print("--------")
    print(f"  data/train exists     : {train_exists}  ({len(train_files)} .npy files)")
    print(f"  data/test exists      : {test_exists}  ({len(test_files)} .npy files)")
    print(f"  labeled_anomalies.csv : {csv_exists}")

    report["train_file_count"] = len(train_files)
    report["test_file_count"] = len(test_files)
    report["labels_csv_present"] = csv_exists

    if not train_files:
        problems.append(f"no .npy files in {config.TRAIN_DIR}")
    if not test_files:
        problems.append(f"no .npy files in {config.TEST_DIR}")
    if not csv_exists:
        problems.append(f"labeled_anomalies.csv not found at {config.LABELED_ANOMALIES_CSV}")

    stray = find_stray_npy()
    if stray:
        warnings.append(
            "found .npy files outside data/train and data/test - the archive may be "
            "nested one level too deep: " + ", ".join(str(p) for p in stray)
        )
        report["stray_npy_examples"] = [str(p) for p in stray]

    if problems:
        print("\nBlocking problems")
        print("-----------------")
        for p in problems:
            print(f"  - {p}")
        for w in warnings:
            print(f"  ! {w}")
        print(
            DOWNLOAD_HINT.format(
                train=config.TRAIN_DIR, test=config.TEST_DIR, csv=config.LABELED_ANOMALIES_CSV
            )
        )
        report["status"] = "MISSING"
        report["problems"] = problems
        report["warnings"] = warnings
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report written: {REPORT_PATH}")
        return 1

    # ---- labels ---------------------------------------------------------
    labels = utils.load_labeled_anomalies()
    csv_channels = sorted(labels["chan_id"].astype(str).unique())
    total_sequences = int(labels["anomaly_sequences"].apply(len).sum())
    per_spacecraft = labels["spacecraft"].value_counts().to_dict()

    duplicated = sorted(labels.loc[labels.duplicated("chan_id", keep=False), "chan_id"].unique())

    print("\nlabeled_anomalies.csv")
    print("---------------------")
    print(f"  rows                : {len(labels)}")
    print(f"  unique channels     : {len(csv_channels)}")
    print(f"  anomaly sequences   : {total_sequences}")
    print(f"  rows per spacecraft : {per_spacecraft}")
    print(f"  duplicated channels : {duplicated or 'none'}")
    for channel in duplicated:
        rows = labels.loc[labels["chan_id"] == channel]
        windows = [seq for entry in rows["anomaly_sequences"] for seq in entry]
        print(f"    {channel}: {len(rows)} rows, windows {windows} (unioned into ground truth)")

    report["csv_rows"] = int(len(labels))
    report["csv_unique_channels"] = len(csv_channels)
    report["csv_anomaly_sequences"] = total_sequences
    report["csv_rows_per_spacecraft"] = {str(k): int(v) for k, v in per_spacecraft.items()}
    report["csv_duplicated_channels"] = duplicated

    if len(labels) != REFERENCE_CSV_ROWS:
        warnings.append(
            f"csv has {len(labels)} rows; the published dataset has {REFERENCE_CSV_ROWS}"
        )
    if len(csv_channels) != REFERENCE_UNIQUE_CHANNELS:
        warnings.append(
            f"csv lists {len(csv_channels)} unique channels; the published dataset has "
            f"{REFERENCE_UNIQUE_CHANNELS} across {REFERENCE_CSV_ROWS} rows"
        )
    if total_sequences != REFERENCE_ANOMALY_SEQUENCES:
        warnings.append(
            f"csv lists {total_sequences} anomaly sequences; the published dataset has "
            f"{REFERENCE_ANOMALY_SEQUENCES}"
        )
    for craft, expected in REFERENCE_PER_SPACECRAFT.items():
        actual = int(per_spacecraft.get(craft, 0))
        if actual != expected:
            warnings.append(f"{craft}: {actual} rows, published dataset has {expected}")

    # ---- channel set agreement -----------------------------------------
    train_channels = set(utils.list_channels("train"))
    test_channels = set(utils.list_channels("test"))
    csv_set = set(csv_channels)

    missing_train = sorted(csv_set - train_channels)
    missing_test = sorted(csv_set - test_channels)
    unlabelled = sorted((train_channels | test_channels) - csv_set)

    print("\nChannel set agreement")
    print("---------------------")
    print(f"  in csv but no train file : {len(missing_train)} {missing_train[:8]}")
    print(f"  in csv but no test file  : {len(missing_test)} {missing_test[:8]}")
    print(f"  files with no csv row    : {len(unlabelled)} {unlabelled[:8]}")

    report["missing_train_files"] = missing_train
    report["missing_test_files"] = missing_test
    report["unlabelled_files"] = unlabelled

    if missing_train:
        problems.append(f"{len(missing_train)} labelled channels have no train file")
    if missing_test:
        problems.append(f"{len(missing_test)} labelled channels have no test file")
    if unlabelled:
        warnings.append(f"{len(unlabelled)} .npy files have no labeled_anomalies.csv row")

    # ---- per-channel inspection ----------------------------------------
    inspectable = [c for c in csv_channels if c in train_channels and c in test_channels]
    if args.limit:
        inspectable = inspectable[: args.limit]

    print(f"\nInspecting {len(inspectable)} channels (loading arrays)")
    print("-" * 46)

    summaries: list[utils.ChannelSummary] = []
    failed: list[str] = []
    for channel in inspectable:
        try:
            summaries.append(utils.summarize_channel(channel, labels))
        except utils.DatasetError as exc:
            failed.append(f"{channel}: {exc}")

    flagged = [s for s in summaries if s.problems]
    total_train_rows = sum(s.train_length for s in summaries)
    total_test_rows = sum(s.test_length for s in summaries)

    width_counts: dict[str, int] = {}
    for summary in summaries:
        key = f"{summary.spacecraft}:{summary.n_columns}col"
        width_counts[key] = width_counts.get(key, 0) + 1

    constant_train = [s for s in summaries if s.is_constant_train]

    print(f"  loaded ok           : {len(summaries)}")
    print(f"  failed to load      : {len(failed)}")
    print(f"  flagged with issues : {len(flagged)}")
    print(f"  constant train series: {len(constant_train)} "
          f"{[s.channel_id for s in constant_train][:10]}")
    print(f"  total train samples : {total_train_rows:,}")
    print(f"  total test samples  : {total_test_rows:,}")
    print(f"  array widths        : {width_counts}")

    for entry in failed:
        print(f"    LOAD FAILED  {entry}")
    for summary in flagged:
        for issue in summary.problems:
            print(f"    ISSUE  {summary.channel_id}: {issue}")

    report["channels_inspected"] = len(summaries)
    report["channels_failed"] = failed
    report["channels_flagged"] = {s.channel_id: s.problems for s in flagged}
    report["total_train_samples"] = total_train_rows
    report["total_test_samples"] = total_test_rows
    report["array_widths"] = width_counts
    report["constant_train_channels"] = [s.channel_id for s in constant_train]

    if constant_train:
        warnings.append(
            f"{len(constant_train)} channels have a constant training series and are "
            "unusable for reconstruction-based detection: "
            + ", ".join(s.channel_id for s in constant_train)
        )
    report["channel_summaries"] = [asdict(s) for s in summaries]

    if failed:
        problems.append(f"{len(failed)} channels failed to load")

    # ---- starter channel recommendation --------------------------------
    starters = select_starter_channels(summaries, config.STARTER_CHANNEL_COUNT)
    print(f"\nRecommended starter channels ({config.STARTER_CHANNEL_COUNT} for the first ARGUS run)")
    print("-" * 46)
    by_id = {s.channel_id: s for s in summaries}
    for channel in starters:
        s = by_id[channel]
        print(
            f"  {channel:<6} {s.spacecraft:<5} train={s.train_length:>6} "
            f"test={s.test_length:>6} anomaly_seqs={s.n_anomaly_sequences} "
            f"anomaly_frac={s.anomaly_fraction:.3f}"
        )
    report["recommended_starter_channels"] = starters

    # ---- verdict --------------------------------------------------------
    status = "MISSING" if problems else "OK"
    report["status"] = status
    report["problems"] = problems
    report["warnings"] = warnings

    print("\nSummary")
    print("-------")
    print(f"  status   : {status}")
    print(f"  problems : {len(problems)}")
    print(f"  warnings : {len(warnings)}")
    for p in problems:
        print(f"    BLOCKING {p}")
    for w in warnings:
        print(f"    warning  {w}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport written: {REPORT_PATH}")

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
