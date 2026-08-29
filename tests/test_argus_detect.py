"""Unit tests for the dynamic thresholding in argus/detect.py.

This module decides what counts as an anomaly, so it is tested on synthetic
streams where the right answer is known by construction rather than on real
telemetry where it would have to be argued.

Most tests override the published constants with small, explicit settings. The
point is to prove each mechanism works - buffering, per-batch thresholds,
inverted error, pruning - not to re-measure the paper's tuning, and a 100-sample
buffer on a 200-sample fixture would flag everything and prove nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from argus import detect

# Small deterministic settings: no warmup blanking, no magnitude floor, a narrow
# buffer, so a fixture's behaviour is entirely attributable to the mechanism
# under test.
UNIT = detect.DetectorSettings(
    batch_size=50,
    window_size=10,
    error_buffer=3,
    history_length=0,
    min_error_magnitude=0.0,
)


def quiet_stream(n: int, seed: int, level: float = 0.01, scale: float = 0.002):
    rng = np.random.default_rng(seed)
    return np.abs(rng.normal(level, scale, size=n))


# --------------------------------------------------------------------------
# Smoothing
# --------------------------------------------------------------------------
def test_smoothing_preserves_length_and_damps_a_single_spike() -> None:
    errors = np.full(200, 0.01)
    errors[100] = 5.0

    smoothed = detect.smooth_errors(errors, UNIT, span=30)

    assert smoothed.shape == errors.shape
    assert smoothed[100] < errors[100]
    # A lone spike must not dominate: that is the point of smoothing.
    assert smoothed[100] < 1.0


def test_smoothing_lets_a_sustained_deviation_accumulate() -> None:
    errors = np.full(200, 0.01)
    errors[100:150] = 1.0

    smoothed = detect.smooth_errors(errors, UNIT, span=30)

    # Late in a sustained excursion the smoothed value approaches the true level,
    # so a persistent deviation survives smoothing while a spike does not.
    assert smoothed[145] > 0.5
    assert smoothed[145] > smoothed[101]


def test_smoothing_blanks_the_unreliable_opening_samples() -> None:
    """Early smoothed values see almost no history and would fire spuriously."""
    errors = np.concatenate(([9.0], np.full(499, 0.01)))
    settings = detect.DetectorSettings(history_length=50)

    smoothed = detect.smooth_errors(errors, settings, span=30)

    assert len(np.unique(smoothed[:50])) == 1
    assert smoothed[0] < 9.0


def test_smoothing_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        detect.smooth_errors(np.zeros((5, 5)))
    with pytest.raises(ValueError):
        detect.smooth_errors(np.zeros(5), span=0)


# --------------------------------------------------------------------------
# Sequence extraction
# --------------------------------------------------------------------------
def test_contiguous_sequences_finds_inclusive_runs() -> None:
    flags = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
    assert detect.contiguous_sequences(flags) == [(1, 2), (5, 5), (7, 9)]


def test_contiguous_sequences_can_drop_single_points() -> None:
    flags = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
    assert detect.contiguous_sequences(flags, drop_single_points=True) == [(1, 2), (7, 9)]


def test_contiguous_sequences_handles_edges() -> None:
    assert detect.contiguous_sequences(np.zeros(5, dtype=bool)) == []
    assert detect.contiguous_sequences(np.ones(5, dtype=bool)) == [(0, 4)]


def test_widening_expands_and_clips_to_range() -> None:
    widened = detect._widen(np.array([0, 50]), length=52, buffer=3)

    assert widened.min() == 0
    assert widened.max() == 51
    assert set(range(0, 4)).issubset(set(widened.tolist()))
    assert set(range(47, 52)).issubset(set(widened.tolist()))


# --------------------------------------------------------------------------
# Threshold search
# --------------------------------------------------------------------------
def test_threshold_lands_between_baseline_and_excursion() -> None:
    errors = quiet_stream(1000, seed=0)
    errors[400:450] = 0.5

    smoothed = detect.smooth_errors(errors, UNIT, span=30)
    search = detect.find_threshold(smoothed, UNIT)

    assert search.threshold > float(np.median(smoothed))
    assert search.threshold < float(smoothed.max())
    assert search.n_flagged > 0
    assert search.z >= UNIT.z_start


def test_threshold_search_finds_nothing_in_a_constant_stream() -> None:
    search = detect.find_threshold(np.full(500, 0.02), UNIT)

    assert search.n_flagged == 0
    assert search.score == 0.0


def test_threshold_search_rejects_cuts_that_flag_too_much() -> None:
    """A cut admitting half the window is not discriminating and is discarded."""
    errors = quiet_stream(2000, seed=1, scale=0.003)
    errors[1000:1100] = 0.4

    smoothed = detect.smooth_errors(errors, UNIT, span=30)
    search = detect.find_threshold(smoothed, UNIT)

    assert search.n_flagged < 0.5 * len(smoothed)


def test_threshold_search_rejects_cuts_producing_too_many_sequences() -> None:
    """Scattered excursions describe a threshold that has stopped separating."""
    errors = quiet_stream(3000, seed=7)
    for start in range(100, 2900, 200):
        errors[start : start + 5] = 0.4

    smoothed = detect.smooth_errors(errors, UNIT, span=30)
    settings = detect.DetectorSettings(
        error_buffer=3, history_length=0, min_error_magnitude=0.0, max_sequences=5
    )
    search = detect.find_threshold(smoothed, settings)

    assert search.n_sequences <= settings.max_sequences


# --------------------------------------------------------------------------
# Pruning
# --------------------------------------------------------------------------
def test_pruning_keeps_a_group_that_stands_above_ordinary_error() -> None:
    smoothed = np.zeros(100)
    smoothed[10:20] = 1.0
    smoothed[40:50] = 0.95
    sequences = [(10, 19), (40, 49)]

    assert detect.prune_sequences(smoothed, sequences, baseline=0.2) == sequences


def test_pruning_drops_sequences_indistinguishable_from_ordinary_error() -> None:
    smoothed = np.zeros(100)
    smoothed[10:20] = 1.0
    smoothed[40:50] = 0.95
    sequences = [(10, 19), (40, 49)]

    # The highest unflagged error sits right underneath both peaks, so neither
    # sequence is distinctive.
    assert detect.prune_sequences(smoothed, sequences, baseline=0.94) == []


def test_pruning_without_a_baseline_would_never_prune() -> None:
    """Guards the bug this function was corrected for.

    With zero at the bottom of the ranking the final comparison is always a 100%
    drop, which resets the discard list and keeps everything. Passing the real
    unflagged maximum is what makes pruning function at all.
    """
    smoothed = np.zeros(100)
    smoothed[10:20] = 1.0
    smoothed[40:50] = 0.99
    sequences = [(10, 19), (40, 49)]

    assert detect.prune_sequences(smoothed, sequences, baseline=0.0) == sequences
    assert detect.prune_sequences(smoothed, sequences, baseline=0.98) == []


def test_pruning_of_empty_input() -> None:
    assert detect.prune_sequences(np.zeros(10), [], baseline=0.0) == []


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------
def test_detection_isolates_an_injected_excursion() -> None:
    errors = quiet_stream(1500, seed=2)
    errors[600:700] = 0.6
    values = np.zeros(1500)
    values[600:700] = 1.0

    result = detect.detect_anomalies(errors, values, UNIT)

    assert result.sequences, "an obvious excursion was not detected"
    assert result.flags[600:700].any()
    assert result.n_flagged < 0.5 * len(errors)


def test_detection_returns_nothing_for_a_flat_error_stream() -> None:
    result = detect.detect_anomalies(
        np.full(500, 0.02), np.linspace(-1.0, 1.0, 500), UNIT
    )

    assert result.sequences == []
    assert result.n_flagged == 0


def test_detection_flags_agree_with_its_sequences() -> None:
    errors = quiet_stream(1200, seed=3)
    errors[300:340] = 0.5
    errors[800:840] = 0.5
    values = np.linspace(-1.0, 1.0, 1200)

    result = detect.detect_anomalies(errors, values, UNIT)

    assert detect.contiguous_sequences(result.flags, drop_single_points=True) == (
        result.sequences
    )


def test_detection_requires_aligned_errors_and_values() -> None:
    with pytest.raises(ValueError):
        detect.detect_anomalies(np.zeros(10), np.zeros(9))
    with pytest.raises(ValueError):
        detect.detect_anomalies(np.zeros((4, 4)), np.zeros(16))


def test_magnitude_floor_suppresses_trivial_errors_on_a_still_channel() -> None:
    """An error can clear a statistical threshold and still be physically trivial."""
    errors = quiet_stream(1000, seed=4, level=0.001, scale=0.0002)
    errors[500:540] = 0.02
    values = np.full(1000, 0.5)  # a channel that does not move

    strict = detect.DetectorSettings(
        batch_size=50, window_size=10, error_buffer=3, history_length=0,
        min_error_magnitude=0.05,
    )
    result = detect.detect_anomalies(errors, values, strict)

    assert result.sequences == []


def test_inverted_error_catches_an_unusually_quiet_stretch() -> None:
    """A frozen sensor is predicted perfectly, so its error drops rather than rises.

    This is the failure that inverted the autoencoder baseline's ROC-AUC on P-1,
    and it is invisible to a detector that only looks upwards.
    """
    errors = quiet_stream(1500, seed=5, level=0.2, scale=0.02)
    errors[700:800] = 0.0005  # prediction becomes near-perfect: signal froze
    values = np.linspace(-1.0, 1.0, 1500)

    result = detect.detect_anomalies(errors, values, UNIT)

    assert result.flags[700:800].any(), "a collapse in error was not detected"
    assert result.inverse_contribution > 0


def test_thresholds_are_recomputed_per_window() -> None:
    """More than one threshold is used across a long series."""
    errors = quiet_stream(2000, seed=6)
    errors[1500:1560] = 0.5
    values = np.linspace(-1.0, 1.0, 2000)

    result = detect.detect_anomalies(errors, values, UNIT)

    assert result.n_windows > 1
    assert len(result.window_thresholds) == result.n_windows


# --------------------------------------------------------------------------
# Sequence-level scoring
# --------------------------------------------------------------------------
def test_sequence_scoring_counts_overlap_not_exact_match() -> None:
    scores = detect.sequence_scores(predicted=[(105, 130)], truth=[(100, 200)])

    assert scores["true_positive"] == 1
    assert scores["false_negative"] == 0
    assert scores["false_positive"] == 0
    assert scores["recall"] == 1.0
    assert scores["precision"] == 1.0


def test_sequence_scoring_counts_a_missed_event_and_a_false_alarm() -> None:
    scores = detect.sequence_scores(
        predicted=[(500, 510)], truth=[(100, 200), (300, 400)]
    )

    assert scores["true_positive"] == 0
    assert scores["false_negative"] == 2
    assert scores["false_positive"] == 1
    assert scores["recall"] == 0.0
    assert scores["f1"] == 0.0


def test_sequence_scoring_with_no_predictions() -> None:
    scores = detect.sequence_scores(predicted=[], truth=[(10, 20)])

    assert scores["true_positive"] == 0
    assert scores["false_negative"] == 1
    assert scores["precision"] == 0.0
    assert scores["recall"] == 0.0


def test_two_predictions_inside_one_event_are_one_true_positive() -> None:
    """An event is found once; splitting an alert does not multiply credit."""
    scores = detect.sequence_scores(predicted=[(110, 120), (150, 160)], truth=[(100, 200)])

    assert scores["true_positive"] == 1
    assert scores["false_positive"] == 0
    assert scores["recall"] == 1.0
