"""Loading utilities for the NASA SMAP/MSL Telemanom dataset.

Layout this module expects (confirmed by scripts/verify_dataset.py):

    data/train/<CHAN>.npy      nominal-ish training series, shape (n, 25)
    data/test/<CHAN>.npy       test series with labelled anomalies, shape (n, 25)
    labeled_anomalies.csv      chan_id, spacecraft, anomaly_sequences, class, num_values

Column 0 of each array is the telemetry value; columns 1-24 are one-hot encoded
commands issued in that timestep. ARGUS trains on column 0 by default.

Every function here raises on missing or malformed data. Nothing is synthesised
to stand in for absent real data.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config

Split = str  # "train" | "test"

REQUIRED_CSV_COLUMNS = ("chan_id", "spacecraft", "anomaly_sequences", "class", "num_values")


class DatasetError(RuntimeError):
    """Raised when the dataset on disk does not match the expected contract."""


def split_dir(split: Split) -> Path:
    if split == "train":
        return config.TRAIN_DIR
    if split == "test":
        return config.TEST_DIR
    raise ValueError(f"split must be 'train' or 'test', got {split!r}")


def list_channels(split: Split) -> list[str]:
    """Channel IDs present on disk for a split, e.g. ['A-1', 'A-2', ...]."""
    directory = split_dir(split)
    if not directory.is_dir():
        raise DatasetError(f"missing directory: {directory}")
    return sorted(p.stem for p in directory.glob("*.npy"))


def channel_path(channel_id: str, split: Split) -> Path:
    return split_dir(split) / f"{channel_id}.npy"


def load_channel(channel_id: str, split: Split, expected_columns: int | None = None) -> np.ndarray:
    """Full (n, 1 + n_commands) array for one channel.

    Width is 25 for SMAP channels and 55 for MSL channels; pass
    ``expected_columns`` to assert one specific width.
    """
    path = channel_path(channel_id, split)
    if not path.is_file():
        raise DatasetError(f"missing channel file: {path}")
    array = np.load(path)
    if array.ndim != 2:
        raise DatasetError(f"{path} has ndim {array.ndim}, expected 2")
    width = array.shape[1]
    if expected_columns is not None:
        if width != expected_columns:
            raise DatasetError(
                f"{path} has {width} columns, expected {expected_columns} for this spacecraft"
            )
    elif width not in config.TELEMANOM_VALID_COLUMN_COUNTS:
        valid = sorted(config.TELEMANOM_VALID_COLUMN_COUNTS)
        raise DatasetError(f"{path} has {width} columns, expected one of {valid}")
    return array.astype(np.float32, copy=False)


def load_values(channel_id: str, split: Split) -> np.ndarray:
    """1-D telemetry signal (column 0) for one channel."""
    return load_channel(channel_id, split)[:, config.TELEMANOM_VALUE_COLUMN]


def load_commands(channel_id: str, split: Split) -> np.ndarray:
    """(n, 24) one-hot command context accompanying the telemetry signal."""
    return load_channel(channel_id, split)[:, config.TELEMANOM_VALUE_COLUMN + 1 :]


def load_labeled_anomalies() -> pd.DataFrame:
    """labeled_anomalies.csv with anomaly_sequences parsed into list[list[int]]."""
    path = config.LABELED_ANOMALIES_CSV
    if not path.is_file():
        raise DatasetError(
            f"missing {path.name} at {path} - it ships with the telemanom GitHub repo, "
            "not with data.zip"
        )
    frame = pd.read_csv(path)
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in frame.columns]
    if missing:
        raise DatasetError(f"{path.name} is missing columns: {missing}")
    frame["anomaly_sequences"] = frame["anomaly_sequences"].apply(_parse_sequences)
    return frame


def _parse_sequences(raw: object) -> list[list[int]]:
    if isinstance(raw, list):
        return [[int(a), int(b)] for a, b in raw]
    parsed = ast.literal_eval(str(raw))
    return [[int(a), int(b)] for a, b in parsed]


def anomaly_sequences_for(channel_id: str, labels: pd.DataFrame | None = None) -> list[list[int]]:
    """Labelled [start, end] index pairs for a channel's test series."""
    frame = load_labeled_anomalies() if labels is None else labels
    rows = frame.loc[frame["chan_id"] == channel_id]
    if rows.empty:
        raise DatasetError(f"{channel_id} has no row in labeled_anomalies.csv")
    sequences: list[list[int]] = []
    for entry in rows["anomaly_sequences"]:
        sequences.extend(entry)
    return sequences


def anomaly_mask(channel_id: str, labels: pd.DataFrame | None = None) -> np.ndarray:
    """Boolean ground-truth mask over the test series, True inside an anomaly."""
    length = len(load_values(channel_id, "test"))
    mask = np.zeros(length, dtype=bool)
    for start, end in anomaly_sequences_for(channel_id, labels):
        lo = max(0, start)
        hi = min(length - 1, end)
        if lo <= hi:
            mask[lo : hi + 1] = True
    return mask


@dataclass
class ChannelSummary:
    channel_id: str
    spacecraft: str
    n_columns: int
    train_length: int
    test_length: int
    csv_num_values: int
    n_anomaly_sequences: int
    anomaly_fraction: float
    train_min: float
    train_max: float
    train_mean: float
    train_std: float
    train_unique_values: int
    test_mean: float
    test_std: float
    test_unique_values: int
    # How far the test series baseline sits from the training baseline, in units
    # of training standard deviation. A model fitted on the training period is
    # being asked about a different operating regime when this is large, so its
    # error reflects the shift rather than any anomaly.
    mean_shift_sigma: float
    # A constant training series is fatal for reconstruction-based detection:
    # the model learns the constant exactly, so validation error and any
    # percentile threshold derived from it collapse to zero.
    is_constant_train: bool
    has_nan: bool
    problems: list[str]


def summarize_channel(channel_id: str, labels: pd.DataFrame) -> ChannelSummary:
    """Load one channel and cross-check it against labeled_anomalies.csv."""
    problems: list[str] = []

    row = labels.loc[labels["chan_id"] == channel_id]
    if row.empty:
        raise DatasetError(f"{channel_id} has no row in labeled_anomalies.csv")
    record = row.iloc[0]
    spacecraft = str(record["spacecraft"])
    csv_num_values = int(record["num_values"])

    expected_columns = config.TELEMANOM_COLUMNS_BY_SPACECRAFT.get(spacecraft)
    train_array = load_channel(channel_id, "train")
    test_array = load_channel(channel_id, "test")
    train = train_array[:, config.TELEMANOM_VALUE_COLUMN]
    test = test_array[:, config.TELEMANOM_VALUE_COLUMN]

    if expected_columns is None:
        problems.append(f"unknown spacecraft {spacecraft!r}, cannot check column width")
    elif train_array.shape[1] != expected_columns:
        problems.append(
            f"train width {train_array.shape[1]} but {spacecraft} channels should have "
            f"{expected_columns} columns"
        )
    if train_array.shape[1] != test_array.shape[1]:
        problems.append(
            f"train width {train_array.shape[1]} does not match test width {test_array.shape[1]}"
        )

    if csv_num_values != len(test):
        problems.append(
            f"num_values={csv_num_values} but test series length is {len(test)}"
        )

    sequences = anomaly_sequences_for(channel_id, labels)
    for start, end in sequences:
        if start < 0 or end >= len(test):
            problems.append(f"anomaly sequence [{start}, {end}] outside test range 0..{len(test) - 1}")
        if start > end:
            problems.append(f"anomaly sequence [{start}, {end}] has start > end")

    has_nan = bool(np.isnan(train).any() or np.isnan(test).any())
    if has_nan:
        problems.append("contains NaN values")

    if len(train) <= config.WINDOW_LENGTH:
        problems.append(
            f"train length {len(train)} is not longer than window {config.WINDOW_LENGTH}"
        )

    mask = anomaly_mask(channel_id, labels)

    return ChannelSummary(
        channel_id=channel_id,
        spacecraft=spacecraft,
        n_columns=int(train_array.shape[1]),
        train_length=int(len(train)),
        test_length=int(len(test)),
        csv_num_values=csv_num_values,
        n_anomaly_sequences=len(sequences),
        anomaly_fraction=float(mask.mean()),
        train_min=float(train.min()),
        train_max=float(train.max()),
        train_mean=float(train.mean()),
        train_std=float(train.std()),
        train_unique_values=int(len(np.unique(train))),
        test_mean=float(test.mean()),
        test_std=float(test.std()),
        test_unique_values=int(len(np.unique(test))),
        mean_shift_sigma=float(
            abs(float(test.mean()) - float(train.mean())) / max(float(train.std()), 1e-12)
        ),
        is_constant_train=bool(float(train.std()) == 0.0),
        has_nan=has_nan,
        problems=problems,
    )
