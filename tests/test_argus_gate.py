"""Gate tests for ARGUS.

The gate is not "does a metric look good". A detector can score well for the
wrong reasons, so these tests attack the ways this component could be quietly
fake:

* leakage - validation data that overlaps what was trained on
* label fabrication - labels that do not follow labeled_anomalies.csv
* an indiscriminate detector - flagging most of the series and banking the recall
* a silent detector - flagging nothing, which posts perfect precision
* untrained weights - a metric reported for a model that was never fitted
* regression - the forecaster must actually beat the baseline it replaced

Everything is checked against the real NASA arrays. Tests needing the dataset or
trained weights are marked so the suite still runs without them.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import config
from argus import dataset as argus_dataset
from argus import detect as argus_detect
from argus import evaluate as argus_evaluate
from argus import train as argus_train
from exploration import utils

pytestmark = pytest.mark.gate

# D-14's training series is a single repeated value in the real dataset. It is
# the concrete case the variability guard exists for.
FLAT_CHANNEL = "D-14"

# What ARGUS has to clear to count as working. Sequence-level scoring is the
# telemanom convention and the one an operator cares about - one alert per event.
MIN_SEQUENCE_PRECISION = 0.80
MIN_SEQUENCE_RECALL = 0.50
MAX_FLAGGED_FRACTION = 0.25
MAX_FALSE_ALARMS_PER_CHANNEL = 1


def selected_channels() -> list[str]:
    path = config.REPO_ROOT / "docs" / "channel_selection.json"
    if not path.is_file():
        pytest.skip("no docs/channel_selection.json; run scripts/select_channels.py")
    record = json.loads(path.read_text(encoding="utf-8"))
    return [entry["channel_id"] for entry in record["selection"]]


def trained_forecasters() -> list[str]:
    if not config.ARGUS_FORECASTER_DIR.is_dir():
        pytest.skip("no trained forecasters; run python argus/train.py")
    channels = sorted(p.stem for p in config.ARGUS_FORECASTER_DIR.glob("*.pt"))
    if not channels:
        pytest.skip("no trained forecasters; run python argus/train.py")
    return channels


def load_metrics() -> dict:
    if not config.METRICS_JSON.is_file():
        pytest.skip("no docs/metrics.json; run python argus/evaluate.py")
    return json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Windowing: the arithmetic every metric rests on
# --------------------------------------------------------------------------
def test_windows_are_exact_slices_of_the_series() -> None:
    series = np.arange(10, dtype=np.float32)
    windows = argus_dataset.make_windows(series, window=4)

    assert windows.shape == (7, 4)
    for index in range(windows.shape[0]):
        np.testing.assert_array_equal(windows[index], series[index : index + 4])


def test_forecast_pairs_predict_the_next_sample() -> None:
    series = np.arange(10, dtype=np.float32)
    windows, targets, indices = argus_dataset.make_forecast_pairs(series, window=4)

    assert windows.shape == (6, 4)
    assert targets.shape == (6,)
    for index in range(windows.shape[0]):
        np.testing.assert_array_equal(windows[index], series[index : index + 4])
        # The target is the sample immediately after the history window, and its
        # index is recorded so labels attach to the timestep being predicted.
        assert targets[index] == series[index + 4]
        assert indices[index] == index + 4


def test_window_shorter_than_series_is_refused() -> None:
    with pytest.raises(ValueError):
        argus_dataset.make_windows(np.arange(4, dtype=np.float32), window=4)
    with pytest.raises(ValueError):
        argus_dataset.make_forecast_pairs(np.arange(4, dtype=np.float32), window=4)


def test_forecast_dataset_shapes() -> None:
    windows, targets, _ = argus_dataset.make_forecast_pairs(
        np.arange(20, dtype=np.float32), window=5
    )
    dataset = argus_dataset.ForecastDataset(windows, targets)

    history, target = dataset[0]
    assert tuple(history.shape) == (5, 1)
    assert tuple(target.shape) == (1,)


def test_forecast_dataset_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        argus_dataset.ForecastDataset(np.zeros((4, 5)), np.zeros(3))


# --------------------------------------------------------------------------
# Leakage: the split must be chronological, not random
# --------------------------------------------------------------------------
@pytest.mark.needs_data
def test_forecast_train_and_validation_are_a_single_clean_cut() -> None:
    channel = selected_channels()[0]
    windows = argus_dataset.load_forecast_training_windows(channel)
    series = utils.load_values(channel, "train")

    all_windows, all_targets, _ = argus_dataset.make_forecast_pairs(
        series, config.WINDOW_LENGTH
    )
    split = windows.split_index

    np.testing.assert_array_equal(
        windows.train.windows.squeeze(-1).numpy(), all_windows[:split]
    )
    np.testing.assert_array_equal(
        windows.validation.windows.squeeze(-1).numpy(), all_windows[split:]
    )
    np.testing.assert_array_equal(
        windows.validation.targets.squeeze(-1).numpy(), all_targets[split:]
    )
    assert windows.n_train + windows.n_validation == len(all_windows)
    assert windows.n_validation > 0


@pytest.mark.needs_data
def test_training_never_reads_the_test_split() -> None:
    channel = selected_channels()[0]
    train_series = utils.load_values(channel, "train")
    test_series = utils.load_values(channel, "test")

    assert len(train_series) != len(test_series) or not np.array_equal(
        train_series, test_series
    )

    windows = argus_dataset.load_forecast_training_windows(channel)
    trained_on = windows.train.windows.squeeze(-1).numpy()
    assert trained_on.shape[0] <= len(train_series)


# --------------------------------------------------------------------------
# Labels: ground truth must come from labeled_anomalies.csv, not from us
# --------------------------------------------------------------------------
@pytest.mark.needs_data
def test_forecast_labels_follow_the_published_anomaly_sequences() -> None:
    channel = selected_channels()[0]
    windows = argus_dataset.load_forecast_test_windows(channel)
    sequences = utils.anomaly_sequences_for(channel)

    assert sequences, f"{channel} has no labelled anomaly sequences"

    expected = np.zeros(windows.series_length, dtype=np.int8)
    for start, end in sequences:
        expected[start : end + 1] = 1

    np.testing.assert_array_equal(windows.labels, expected[windows.target_indices])
    assert windows.target_indices[0] == config.WINDOW_LENGTH
    assert windows.target_indices[-1] == windows.series_length - 1
    assert 0 < windows.n_anomalous < windows.n_windows


@pytest.mark.needs_data
def test_predicted_sequences_are_reported_in_series_coordinates() -> None:
    """Predictions and labels must share one coordinate system.

    Predicted timesteps start at the history length, so a flagged index has to be
    shifted before it is compared against a labelled sequence. Without the shift
    every channel would appear to detect one window too early.
    """
    metrics = load_metrics()
    for entry in metrics["channels"]:
        windows = argus_dataset.load_forecast_test_windows(entry["channel_id"])
        for start, end in entry["predicted_sequences"]:
            assert start >= config.WINDOW_LENGTH
            assert end < windows.series_length


# --------------------------------------------------------------------------
# The degenerate-channel guard
# --------------------------------------------------------------------------
@pytest.mark.needs_data
def test_flat_channel_is_refused_before_any_epoch_runs() -> None:
    with pytest.raises(argus_train.DegenerateChannelError):
        argus_train.check_channel_trainable(FLAT_CHANNEL)


@pytest.mark.needs_data
def test_selected_channels_pass_the_variability_guard() -> None:
    for channel in selected_channels():
        stats = argus_train.check_channel_trainable(channel)
        assert stats["train_std"] >= config.MIN_TRAIN_STD
        assert stats["train_unique_values"] >= config.MIN_TRAIN_UNIQUE_VALUES


@pytest.mark.needs_data
def test_no_weights_exist_for_a_refused_channel() -> None:
    assert not (config.ARGUS_FORECASTER_DIR / f"{FLAT_CHANNEL}.pt").exists()
    assert not (config.ARGUS_MODEL_DIR / f"{FLAT_CHANNEL}.pt").exists()


# --------------------------------------------------------------------------
# Trained artefacts
# --------------------------------------------------------------------------
@pytest.mark.needs_model
def test_every_forecaster_records_its_own_provenance() -> None:
    for channel in trained_forecasters():
        metadata = json.loads(
            (config.ARGUS_FORECASTER_DIR / f"{channel}.json").read_text(encoding="utf-8")
        )
        assert metadata["channel_id"] == channel
        assert metadata["architecture"] == "lstm_forecaster"
        assert metadata["epochs_run"] >= 1
        assert metadata["best_val_loss"] < float("inf")
        assert metadata["validation_error_mean"] > 0.0
        assert metadata["train_series_std"] >= config.MIN_TRAIN_STD
        assert metadata["model"]["prediction_horizon"] == 1


@pytest.mark.needs_model
def test_saved_weights_load_into_the_recorded_architecture() -> None:
    device = torch.device("cpu")
    for channel in trained_forecasters():
        model, metadata = argus_evaluate.load_forecaster(channel, device)
        assert model.describe()["trainable_parameters"] == (
            metadata["model"]["trainable_parameters"]
        )
        assert not model.training

        batch = torch.zeros(2, config.WINDOW_LENGTH, 1)
        with torch.no_grad():
            output = model(batch)
        # One prediction per sequence, not a reconstruction of the input.
        assert output.shape == (2, 1)


@pytest.mark.needs_model
def test_evaluation_refuses_a_channel_with_no_weights() -> None:
    with pytest.raises(FileNotFoundError):
        argus_evaluate.load_forecaster("NOT-A-CHANNEL", torch.device("cpu"))


# --------------------------------------------------------------------------
# The detection gate
# --------------------------------------------------------------------------
@pytest.mark.needs_model
@pytest.mark.needs_data
def test_every_channel_detects_at_least_one_real_anomaly() -> None:
    """A silent detector posts perfect precision and is worthless."""
    metrics = load_metrics()
    for entry in metrics["channels"]:
        sequence = entry["sequence_level"]
        assert sequence["true_positive"] >= 1, (
            f"{entry['channel_id']}: found none of its "
            f"{entry['n_labelled_sequences']} labelled anomaly sequences"
        )


@pytest.mark.needs_model
@pytest.mark.needs_data
def test_detector_is_not_indiscriminate() -> None:
    """The anti-cheat: high recall bought by flagging everything does not count."""
    metrics = load_metrics()
    for entry in metrics["channels"]:
        assert entry["flagged_fraction"] < MAX_FLAGGED_FRACTION, (
            f"{entry['channel_id']}: flagged {entry['flagged_fraction']:.1%} of the "
            "series, which is indiscriminate rather than detection"
        )
        assert entry["sequence_level"]["false_positive"] <= MAX_FALSE_ALARMS_PER_CHANNEL


@pytest.mark.needs_model
@pytest.mark.needs_data
def test_sequence_level_performance_clears_the_bar() -> None:
    metrics = load_metrics()
    macro = metrics["macro_average"]["sequence_level"]

    assert macro["precision"] >= MIN_SEQUENCE_PRECISION, (
        f"sequence-level precision {macro['precision']:.4f} below "
        f"{MIN_SEQUENCE_PRECISION}"
    )
    assert macro["recall"] >= MIN_SEQUENCE_RECALL, (
        f"sequence-level recall {macro['recall']:.4f} below {MIN_SEQUENCE_RECALL}"
    )

    detection = metrics["sequence_detection"]
    assert detection["found"] >= 1
    assert detection["found"] <= detection["total"]


@pytest.mark.needs_model
@pytest.mark.needs_data
def test_forecaster_beats_the_autoencoder_baseline_it_replaced() -> None:
    """The architecture change has to be justified by measurement, not assertion."""
    if not config.BASELINE_METRICS_JSON.is_file():
        pytest.skip("no baseline metrics to compare against")

    baseline = json.loads(config.BASELINE_METRICS_JSON.read_text(encoding="utf-8"))
    current = load_metrics()

    baseline_f1 = baseline["macro_average"]["f1"]
    current_f1 = current["macro_average"]["point_wise"]["f1"]

    assert current_f1 > baseline_f1, (
        f"forecaster point-wise F1 {current_f1:.4f} does not improve on the "
        f"autoencoder baseline's {baseline_f1:.4f}"
    )

    baseline_found = baseline["sequence_detection"]["detected"]
    current_found = current["sequence_detection"]["found"]
    assert current_found >= baseline_found


@pytest.mark.needs_model
@pytest.mark.needs_data
def test_metrics_json_matches_the_models_on_disk() -> None:
    """docs/metrics.json must describe the current weights, not an earlier run."""
    metrics = load_metrics()
    reported = {entry["channel_id"]: entry for entry in metrics["channels"]}

    for channel in trained_forecasters():
        assert channel in reported, f"{channel} trained but absent from metrics.json"
        metadata = json.loads(
            (config.ARGUS_FORECASTER_DIR / f"{channel}.json").read_text(encoding="utf-8")
        )
        assert reported[channel]["trained_at"] == metadata["trained_at"], (
            f"{channel}: metrics.json describes a different training run"
        )


@pytest.mark.needs_model
@pytest.mark.needs_data
def test_reported_flags_are_reproducible_from_the_saved_model() -> None:
    """Re-scoring one channel must reproduce what metrics.json claims.

    This is the end-to-end check that the reported numbers came from these
    weights through this detector, rather than from any intermediate state.
    """
    metrics = load_metrics()
    entry = metrics["channels"][0]
    channel = entry["channel_id"]

    device = torch.device("cpu")
    model, _ = argus_evaluate.load_forecaster(channel, device)
    windows = argus_dataset.load_forecast_test_windows(channel)
    errors = argus_evaluate.forecast_errors(model, windows, device)
    smoothed = argus_detect.smooth_errors(errors)
    result = argus_detect.detect_anomalies(
        smoothed, windows.series[windows.target_indices], already_smoothed=True
    )

    offset = int(windows.target_indices[0])
    rebuilt = [(start + offset, end + offset) for start, end in result.sequences]
    assert rebuilt == [tuple(pair) for pair in entry["predicted_sequences"]]
