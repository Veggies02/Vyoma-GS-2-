"""Turn a stream of prediction errors into anomaly flags.

A fixed threshold does not survive contact with this dataset. Measured on the
autoencoder baseline, test error ran between 2.3x and 9.5x the validation error
that its 99th-percentile threshold was computed from, so a cut that was correct
on validation data was badly misplaced on test data - T-13's error ranking
supported F1 0.42 while the fixed threshold delivered 0.061.

This module implements the nonparametric dynamic thresholding of Hundman et al.
2018 (arXiv:1802.04431), following the reference implementation. Five mechanisms
carry the work, and dropping any one of them measurably breaks detection:

1. Exponential smoothing, so a single mispredicted sample is not an event.
2. A threshold recomputed for each new batch from a trailing window of errors.
   The error level of a long series drifts; one global cut cannot follow it.
3. A search over candidate cuts at mu + z sigma, keeping the cut whose removal
   most reduces the mean and standard deviation of what remains, charged against
   the number of points and the square of the number of sequences admitted.
4. A pass over *inverted* errors, mirrored about the mean, which catches
   anomalies whose error is unusually low. A sensor that freezes is predicted
   almost perfectly, so its error drops instead of rising - the exact failure
   that sent the autoencoder baseline's ROC-AUC on P-1 to 0.280.
5. Pruning of flagged sequences that are not clearly separated from the largest
   unflagged error, which is what keeps precision up.

    result = detect_anomalies(errors, values)
    result.flags        # bool per predicted timestep
    result.sequences    # inclusive (start, end) index pairs

One property to state plainly: thresholds are computed from the errors of the
series being scored, including the test series. No labels are read - the search
sees only error magnitudes and telemetry values - but the detector does adapt to
the run it is judging. That is how the published method works, and it is what a
live detector does with a buffer of recent telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

import config


@dataclass(frozen=True)
class DetectorSettings:
    """Detection parameters. Defaults are the published telemanom values."""

    batch_size: int = config.DETECTOR_BATCH_SIZE
    window_size: int = config.DETECTOR_WINDOW_SIZE
    smoothing_perc: float = config.ERROR_SMOOTHING_PERC
    error_buffer: int = config.ERROR_BUFFER
    prune_min_decrease: float = config.SEQUENCE_PRUNE_MIN_DECREASE
    z_start: float = config.THRESHOLD_Z_START
    z_step: float = config.THRESHOLD_Z_STEP
    sd_limit: float = config.THRESHOLD_SD_LIMIT
    max_sequences: int = config.THRESHOLD_MAX_SEQUENCES
    min_error_magnitude: float = config.MIN_ERROR_MAGNITUDE
    history_length: int = config.WINDOW_LENGTH

    @property
    def smoothing_span(self) -> int:
        span = int(self.batch_size * self.window_size * self.smoothing_perc)
        return max(1, span)


DEFAULT_SETTINGS = DetectorSettings()


def smooth_errors(
    errors: np.ndarray,
    settings: DetectorSettings = DEFAULT_SETTINGS,
    span: int | None = None,
) -> np.ndarray:
    """Exponentially weighted moving average of the error stream.

    The opening `history_length` samples are replaced by the mean of the opening
    stretch. Early smoothed values are computed from almost no history, so they
    swing wildly and would otherwise produce a burst of spurious detections at
    the start of every channel.
    """
    if errors.ndim != 1:
        raise ValueError(f"expected a 1-D error stream, got shape {errors.shape}")
    effective_span = settings.smoothing_span if span is None else span
    if effective_span < 1:
        raise ValueError(f"span must be >= 1, got {effective_span}")

    smoothed = np.array(
        pd.Series(errors, dtype="float64").ewm(span=effective_span).mean().to_numpy(),
        dtype="float64",
        copy=True,
    )

    warmup = settings.history_length
    if warmup > 0 and len(smoothed) > warmup:
        smoothed[:warmup] = float(np.mean(smoothed[: min(warmup * 2, len(smoothed))]))
    return smoothed


def contiguous_sequences(
    flags: np.ndarray, drop_single_points: bool = False
) -> list[tuple[int, int]]:
    """Inclusive [start, end] index pairs for each run of True in `flags`."""
    if flags.ndim != 1:
        raise ValueError(f"expected a 1-D flag array, got shape {flags.shape}")
    if not flags.any():
        return []
    padded = np.concatenate(([False], flags.astype(bool), [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    pairs = [
        (int(start), int(end - 1)) for start, end in zip(edges[::2], edges[1::2])
    ]
    if drop_single_points:
        pairs = [(start, end) for start, end in pairs if start != end]
    return pairs


def _sequences_from_indices(
    indices: np.ndarray, drop_single_points: bool = True
) -> list[tuple[int, int]]:
    """Group sorted indices into inclusive runs of consecutive values."""
    if indices.size == 0:
        return []
    ordered = np.unique(indices.astype(int))
    breaks = np.flatnonzero(np.diff(ordered) != 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [len(ordered) - 1]))
    pairs = [(int(ordered[s]), int(ordered[e])) for s, e in zip(starts, ends)]
    if drop_single_points:
        pairs = [(start, end) for start, end in pairs if start != end]
    return pairs


def _widen(indices: np.ndarray, length: int, buffer: int) -> np.ndarray:
    """Expand each index by `buffer` samples on both sides, clipped to range."""
    if indices.size == 0 or buffer <= 0:
        return np.unique(indices.astype(int))
    offsets = np.arange(-buffer, buffer + 1)
    widened = (indices.astype(int)[:, None] + offsets[None, :]).ravel()
    widened = widened[(widened >= 0) & (widened < length)]
    return np.unique(widened)


@dataclass(frozen=True)
class ThresholdSearch:
    threshold: float
    z: float
    score: float
    n_flagged: int
    n_sequences: int
    considered: int
    mean_error: float
    std_error: float
    # Whether any candidate cut survived the search. This has to be explicit: on
    # a constant error stream sigma is zero, so mu + z sigma collapses to mu and
    # a naive comparison against it would flag every single sample.
    found: bool = False


def find_threshold(
    smoothed: np.ndarray, settings: DetectorSettings = DEFAULT_SETTINGS
) -> ThresholdSearch:
    """Search candidate cuts at mu + z sigma and return the best one.

    Removing the points above a good threshold should sharply reduce the mean and
    standard deviation of what remains - that is what makes those points
    exceptional rather than ordinary. The reduction is divided by the number of
    points and by the square of the number of sequences admitted, so a cut that
    flags a scatter of unrelated regions cannot win by explaining more variance.
    A candidate is discarded outright if it produces more than `max_sequences`
    sequences or flags more than half the window.
    """
    mean = float(np.mean(smoothed))
    std = float(np.std(smoothed))

    no_detection = ThresholdSearch(
        threshold=float(mean + settings.sd_limit * std),
        z=float(settings.sd_limit),
        score=0.0,
        n_flagged=0,
        n_sequences=0,
        considered=0,
        mean_error=mean,
        std_error=std,
    )
    if std <= 0.0 or mean <= 0.0:
        return no_detection

    best = no_detection
    best_score = -np.inf
    considered = 0

    for z in np.arange(settings.z_start, settings.sd_limit, settings.z_step):
        threshold = mean + z * std
        above = np.flatnonzero(smoothed >= threshold)
        if above.size == 0:
            continue

        widened = _widen(above, len(smoothed), settings.error_buffer)
        sequences = _sequences_from_indices(widened)
        remainder = smoothed[smoothed < threshold]
        if remainder.size == 0:
            continue

        if len(sequences) > settings.max_sequences:
            continue
        if widened.size >= 0.5 * len(smoothed):
            continue

        considered += 1
        delta_mean = (mean - float(np.mean(remainder))) / mean
        delta_std = (std - float(np.std(remainder))) / std
        score = (delta_mean + delta_std) / (len(sequences) ** 2 + widened.size)

        if score >= best_score:
            best_score = score
            best = ThresholdSearch(
                threshold=float(threshold),
                z=float(z),
                score=float(score),
                n_flagged=int(widened.size),
                n_sequences=len(sequences),
                considered=considered,
                mean_error=mean,
                std_error=std,
                found=True,
            )

    return replace(best, considered=considered)


def prune_sequences(
    smoothed: np.ndarray,
    sequences: list[tuple[int, int]],
    baseline: float,
    min_decrease: float = config.SEQUENCE_PRUNE_MIN_DECREASE,
) -> list[tuple[int, int]]:
    """Drop flagged sequences that are not clearly separated from ordinary error.

    Flagged sequences are ranked by peak smoothed error and walked downwards,
    with `baseline` - the largest error that was *not* flagged - appended at the
    bottom. That final comparison is what makes the step work: a sequence whose
    peak is barely above ordinary error is not distinctive and is discarded.
    Wherever a large relative drop appears, everything above it is genuinely
    separated from what follows, so the discard list resets.

    Without `baseline` the walk would always end by comparing the weakest peak
    against zero, a drop of 100% that resets the list every time and prunes
    nothing at all.
    """
    if not sequences:
        return []

    peaks = np.array([float(smoothed[start : end + 1].max()) for start, end in sequences])
    order = np.argsort(peaks)[::-1]
    ranked = np.append(peaks[order], float(baseline))

    to_remove: list[int] = []
    for i in range(len(ranked) - 1):
        if ranked[i] <= 0.0:
            continue
        decrease = (ranked[i] - ranked[i + 1]) / ranked[i]
        if decrease < min_decrease:
            to_remove.append(int(order[i]))
        else:
            to_remove = []

    removed = set(to_remove)
    return [seq for index, seq in enumerate(sequences) if index not in removed]


def _flag_window(
    smoothed: np.ndarray,
    values: np.ndarray,
    settings: DetectorSettings,
    inverse: bool,
) -> tuple[np.ndarray, ThresholdSearch]:
    """Indices flagged within one trailing window, for normal or inverted error.

    Inverting about the mean turns an unusually *low* error into a high one. A
    frozen sensor is predicted almost perfectly, so without this pass the
    detector is blind to exactly the failure mode that inverted the baseline's
    ROC-AUC on P-1.
    """
    stream = smoothed
    if inverse:
        mean = float(np.mean(smoothed))
        stream = 2.0 * mean - smoothed

    search = find_threshold(stream, settings)
    if not search.found:
        return np.array([], dtype=int), search

    # An error can clear a statistical threshold and still be physically
    # meaningless on a channel that barely moves.
    high, low = np.percentile(values, [95, 5])
    inter_range = float(high - low)
    magnitude_floor = settings.min_error_magnitude * inter_range
    if float(np.std(smoothed)) <= settings.min_error_magnitude * float(
        np.std(values)
    ) and float(smoothed.max()) <= magnitude_floor:
        return np.array([], dtype=int), search
    if float(smoothed.max()) <= settings.min_error_magnitude:
        return np.array([], dtype=int), search

    above = np.flatnonzero((stream >= search.threshold) & (stream > magnitude_floor))
    if above.size == 0:
        return np.array([], dtype=int), search

    widened = _widen(above, len(stream), settings.error_buffer)
    sequences = _sequences_from_indices(widened)
    if not sequences:
        return np.array([], dtype=int), search

    unflagged = np.setdiff1d(np.arange(len(stream)), widened)
    baseline = float(stream[unflagged].max()) if unflagged.size else 0.0
    kept = prune_sequences(stream, sequences, baseline, settings.prune_min_decrease)

    if not kept:
        return np.array([], dtype=int), search

    flagged = np.concatenate([np.arange(start, end + 1) for start, end in kept])
    return np.unique(flagged), search


@dataclass(frozen=True)
class DetectionResult:
    flags: np.ndarray
    sequences: list[tuple[int, int]]
    search: ThresholdSearch
    n_windows: int = 0
    inverse_contribution: int = 0
    settings: DetectorSettings = DEFAULT_SETTINGS
    window_thresholds: list[float] = field(default_factory=list)

    @property
    def threshold(self) -> float:
        return self.search.threshold

    @property
    def n_flagged(self) -> int:
        return int(self.flags.sum())


def detect_anomalies(
    errors: np.ndarray,
    values: np.ndarray,
    settings: DetectorSettings = DEFAULT_SETTINGS,
    already_smoothed: bool = False,
) -> DetectionResult:
    """Flag anomalies in a prediction-error stream.

    `errors` is the per-timestep absolute prediction error and `values` the
    telemetry actually observed at those timesteps, which is needed to judge
    whether an error is large enough to matter physically.

    The stream is walked in batches. For each batch the threshold is recomputed
    from a trailing window of errors and only that batch's samples can be
    flagged, so the detector behaves the way it would online rather than being
    handed the whole series at once.
    """
    if errors.ndim != 1:
        raise ValueError(f"expected a 1-D error stream, got shape {errors.shape}")
    if len(errors) != len(values):
        raise ValueError(
            f"{len(errors)} errors but {len(values)} values; they must be aligned"
        )

    smoothed = errors if already_smoothed else smooth_errors(errors, settings)
    n_samples = len(smoothed)

    # Shrink the trailing window until it fits the series, rather than failing on
    # a short channel.
    window_size = settings.window_size
    span = settings.batch_size * window_size
    while window_size > 1 and span > n_samples:
        window_size -= 1
        span = settings.batch_size * window_size
    span = min(span, n_samples)

    n_windows = max(0, (n_samples - span) // settings.batch_size)

    flagged: set[int] = set()
    inverse_only: set[int] = set()
    thresholds: list[float] = []
    last_search: ThresholdSearch | None = None

    for index in range(n_windows + 1):
        start = index * settings.batch_size
        end = n_samples if index == n_windows else span + index * settings.batch_size
        window_errors = smoothed[start:end]
        window_values = values[start:end]
        if window_errors.size < 2:
            continue

        normal, search = _flag_window(
            window_errors, window_values, settings, inverse=False
        )
        inverted, _ = _flag_window(
            window_errors, window_values, settings, inverse=True
        )
        thresholds.append(float(search.threshold))
        last_search = search

        # The first window may report anywhere within itself; later windows only
        # report on the newest batch, which is the part not yet judged.
        if index == 0:
            horizon_start = 0
        else:
            horizon_start = max(0, window_errors.size - settings.batch_size)

        for local in normal:
            if local >= horizon_start:
                flagged.add(int(local) + start)
        for local in inverted:
            if local >= horizon_start:
                absolute = int(local) + start
                if absolute not in flagged:
                    inverse_only.add(absolute)
                flagged.add(absolute)

    flags = np.zeros(n_samples, dtype=bool)
    if flagged:
        flags[np.fromiter(flagged, dtype=int, count=len(flagged))] = True

    sequences = contiguous_sequences(flags, drop_single_points=True)
    # Re-derive flags from surviving sequences so the two can never disagree.
    flags = np.zeros(n_samples, dtype=bool)
    for start, end in sequences:
        flags[start : end + 1] = True

    if last_search is None:
        last_search = ThresholdSearch(
            threshold=float("inf"),
            z=float("nan"),
            score=0.0,
            n_flagged=0,
            n_sequences=0,
            considered=0,
            mean_error=float(np.mean(smoothed)) if n_samples else 0.0,
            std_error=float(np.std(smoothed)) if n_samples else 0.0,
        )

    return DetectionResult(
        flags=flags,
        sequences=sequences,
        search=last_search,
        n_windows=n_windows + 1,
        inverse_contribution=len(inverse_only),
        settings=settings,
        window_thresholds=thresholds,
    )


def sequence_scores(
    predicted: list[tuple[int, int]], truth: list[tuple[int, int]]
) -> dict[str, float | int]:
    """Sequence-level precision and recall, telemanom's scoring convention.

    A labelled anomaly counts as found when any part of it is flagged, because an
    operator needs one alert per event, not an alert on every sample of it. A
    flagged sequence overlapping no labelled anomaly is a false positive.
    Reported alongside point-wise metrics, never instead of them: this convention
    is far more forgiving and the difference belongs in the open.
    """

    def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return a[0] <= b[1] and b[0] <= a[1]

    true_positive = sum(
        1 for actual in truth if any(overlaps(actual, guess) for guess in predicted)
    )
    false_negative = len(truth) - true_positive
    false_positive = sum(
        1 for guess in predicted if not any(overlaps(actual, guess) for actual in truth)
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive)
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative)
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }
