"""Windowed datasets over real NASA Telemanom channels.

ARGUS is trained as a reconstruction model on nominal history, so the training
split comes from data/train (the telemanom training series, which carries no
anomaly labels and is treated as nominal) and evaluation comes from data/test
against labeled_anomalies.csv.

Two choices worth stating plainly, because they affect every metric downstream:

* Univariate. Only column 0, the telemetry value, is used. The one-hot command
  columns are 24 wide for SMAP and 54 for MSL, so ignoring them lets a single
  architecture serve every channel without a per-spacecraft code path.
* The train/validation split is chronological, not random. Neighbouring windows
  of a time series overlap by 49 of 50 samples, so a random split would leak
  almost-identical windows across it and flatter the threshold.

Two window layouts are provided. Reconstruction windows (`load_training_windows`,
`load_test_windows`) feed the autoencoder baseline. Forecast pairs
(`load_forecast_training_windows`, `load_forecast_test_windows`) feed the
forecaster and attribute each label to the timestep actually being predicted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config
from exploration import utils


def make_windows(series: np.ndarray, window: int = config.WINDOW_LENGTH) -> np.ndarray:
    """Sliding windows, stride 1, shape (n_windows, window)."""
    if series.ndim != 1:
        raise ValueError(f"expected a 1-D series, got shape {series.shape}")
    if len(series) <= window:
        raise ValueError(
            f"series of length {len(series)} is too short for window {window}"
        )
    return np.lib.stride_tricks.sliding_window_view(series, window).copy()


class WindowDataset(Dataset):
    """Windows shaped (window, n_features) for a reconstruction model."""

    def __init__(self, windows: np.ndarray) -> None:
        self.windows = torch.from_numpy(
            windows.astype(np.float32, copy=False)
        ).unsqueeze(-1)

    def __len__(self) -> int:
        return int(self.windows.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.windows[index]


@dataclass(frozen=True)
class TrainingWindows:
    channel_id: str
    train: WindowDataset
    validation: WindowDataset
    train_min: float
    train_max: float
    split_index: int

    @property
    def n_train(self) -> int:
        return len(self.train)

    @property
    def n_validation(self) -> int:
        return len(self.validation)


def load_training_windows(
    channel_id: str,
    window: int = config.WINDOW_LENGTH,
    validation_split: float = config.VALIDATION_SPLIT,
) -> TrainingWindows:
    """Chronological split of a channel's training series."""
    series = utils.load_values(channel_id, "train")
    windows = make_windows(series, window)

    split_index = int(len(windows) * (1.0 - validation_split))
    if split_index < 1 or split_index >= len(windows):
        raise ValueError(
            f"{channel_id}: {len(windows)} windows cannot be split at {validation_split}"
        )

    return TrainingWindows(
        channel_id=channel_id,
        train=WindowDataset(windows[:split_index]),
        validation=WindowDataset(windows[split_index:]),
        train_min=float(series.min()),
        train_max=float(series.max()),
        split_index=split_index,
    )


class ForecastDataset(Dataset):
    """(history window, next value) pairs for one-step-ahead prediction."""

    def __init__(self, windows: np.ndarray, targets: np.ndarray) -> None:
        if len(windows) != len(targets):
            raise ValueError(
                f"{len(windows)} windows but {len(targets)} targets"
            )
        self.windows = torch.from_numpy(
            windows.astype(np.float32, copy=False)
        ).unsqueeze(-1)
        self.targets = torch.from_numpy(
            targets.astype(np.float32, copy=False)
        ).unsqueeze(-1)

    def __len__(self) -> int:
        return int(self.windows.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.windows[index], self.targets[index]


def make_forecast_pairs(
    series: np.ndarray, window: int = config.WINDOW_LENGTH
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows, the sample immediately after each, and that sample's index.

    Returning the target indices matters: a prediction is scored against the
    timestep it predicted, so labels are attributed to that timestep and not to
    the end of the history window.
    """
    if series.ndim != 1:
        raise ValueError(f"expected a 1-D series, got shape {series.shape}")
    if len(series) <= window:
        raise ValueError(
            f"series of length {len(series)} is too short for window {window}"
        )
    windows = np.lib.stride_tricks.sliding_window_view(series, window)[:-1].copy()
    targets = series[window:].copy()
    target_indices = np.arange(window, len(series))
    return windows, targets, target_indices


@dataclass(frozen=True)
class ForecastTrainingWindows:
    channel_id: str
    train: ForecastDataset
    validation: ForecastDataset
    split_index: int

    @property
    def n_train(self) -> int:
        return len(self.train)

    @property
    def n_validation(self) -> int:
        return len(self.validation)


def load_forecast_training_windows(
    channel_id: str,
    window: int = config.WINDOW_LENGTH,
    validation_split: float = config.VALIDATION_SPLIT,
) -> ForecastTrainingWindows:
    """Chronological split of a channel's training series into forecast pairs."""
    series = utils.load_values(channel_id, "train")
    windows, targets, _ = make_forecast_pairs(series, window)

    split_index = int(len(windows) * (1.0 - validation_split))
    if split_index < 1 or split_index >= len(windows):
        raise ValueError(
            f"{channel_id}: {len(windows)} windows cannot be split at {validation_split}"
        )

    return ForecastTrainingWindows(
        channel_id=channel_id,
        train=ForecastDataset(windows[:split_index], targets[:split_index]),
        validation=ForecastDataset(windows[split_index:], targets[split_index:]),
        split_index=split_index,
    )


@dataclass(frozen=True)
class ForecastTestWindows:
    channel_id: str
    dataset: ForecastDataset
    labels: np.ndarray
    target_indices: np.ndarray
    series: np.ndarray

    @property
    def n_windows(self) -> int:
        return len(self.dataset)

    @property
    def n_anomalous(self) -> int:
        return int(self.labels.sum())

    @property
    def series_length(self) -> int:
        return int(len(self.series))


def load_forecast_test_windows(
    channel_id: str,
    window: int = config.WINDOW_LENGTH,
    labels: pd.DataFrame | None = None,
) -> ForecastTestWindows:
    """Test forecast pairs, each labelled by the timestep being predicted."""
    series = utils.load_values(channel_id, "test")
    windows, targets, target_indices = make_forecast_pairs(series, window)

    mask = utils.anomaly_mask(channel_id, labels)
    return ForecastTestWindows(
        channel_id=channel_id,
        dataset=ForecastDataset(windows, targets),
        labels=mask[target_indices].astype(np.int8),
        target_indices=target_indices,
        series=series,
    )


@dataclass(frozen=True)
class TestWindows:
    channel_id: str
    dataset: WindowDataset
    labels: np.ndarray
    end_indices: np.ndarray
    series_length: int

    @property
    def n_windows(self) -> int:
        return len(self.dataset)

    @property
    def n_anomalous_windows(self) -> int:
        return int(self.labels.sum())


def load_test_windows(
    channel_id: str,
    window: int = config.WINDOW_LENGTH,
    labels: pd.DataFrame | None = None,
) -> TestWindows:
    """Test windows with ground truth attributed to each window's final sample.

    A window is labelled anomalous when its last timestep falls inside a
    labelled anomaly sequence. Attributing to the last sample is what a live
    detector can actually do: at the moment it sees that window, the final
    sample is the present.
    """
    series = utils.load_values(channel_id, "test")
    windows = make_windows(series, window)

    mask = utils.anomaly_mask(channel_id, labels)
    end_indices = np.arange(window - 1, window - 1 + len(windows))
    window_labels = mask[end_indices].astype(np.int8)

    return TestWindows(
        channel_id=channel_id,
        dataset=WindowDataset(windows),
        labels=window_labels,
        end_indices=end_indices,
        series_length=int(len(series)),
    )
