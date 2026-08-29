"""Evaluate ARGUS against the labelled NASA test set and write docs/metrics.json.

This file is the only source of detection performance numbers in VYOMA. Nothing
here is typed by hand: every figure is computed from a trained model's own errors
against labeled_anomalies.csv.

    python argus/evaluate.py                          # forecaster (shipped)
    python argus/evaluate.py --architecture autoencoder   # baseline, for comparison
    python argus/evaluate.py --channels P-1

Two scoring conventions are reported for the forecaster, because quoting only one
would be misleading:

* point-wise - every predicted timestep is a sample, judged against whether that
  timestep is inside a labelled anomaly. Strict, and it punishes a detector that
  alerts at the onset of a long anomaly and then falls silent.
* sequence-level - a labelled anomaly counts as found if any part of it is
  flagged, and a flagged run overlapping no labelled anomaly is a false positive.
  This is the convention the telemanom paper reports, so it is the one to compare
  published numbers against. It is also much more forgiving.

Refuses to run for any channel without trained weights, rather than reporting a
number for an untrained model.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from argus import dataset as argus_dataset  # noqa: E402
from argus import detect as argus_detect  # noqa: E402
from argus.model import (  # noqa: E402
    LSTMAutoencoder,
    LSTMForecaster,
    prediction_errors,
    reconstruction_errors,
)
from exploration import utils  # noqa: E402


def load_trained(channel_id: str, device: torch.device) -> tuple[LSTMAutoencoder, dict]:
    weights_path = config.ARGUS_MODEL_DIR / f"{channel_id}.pt"
    meta_path = config.ARGUS_MODEL_DIR / f"{channel_id}.json"
    if not weights_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"{channel_id}: no trained model at {weights_path}\n"
            "run: python argus/train.py"
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    model = LSTMAutoencoder(
        use_attention=bool(metadata["model"]["use_temporal_attention"])
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model, metadata


def channel_errors(
    model: LSTMAutoencoder, windows: argus_dataset.TestWindows, device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    loader = DataLoader(windows.dataset, batch_size=batch_size, shuffle=False)
    errors: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            errors.append(reconstruction_errors(model, batch).cpu().numpy())
    return np.concatenate(errors)


def evaluate_channel(
    channel_id: str, device: torch.device, labels_frame=None
) -> dict[str, object]:
    model, metadata = load_trained(channel_id, device)
    threshold = float(metadata["threshold"])

    windows = argus_dataset.load_test_windows(channel_id, labels=labels_frame)
    errors = channel_errors(model, windows, device)
    truth = windows.labels.astype(int)
    predicted = (errors > threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0
    )

    n_positive = int(truth.sum())
    # AUC is undefined when only one class is present; report null, never a guess.
    if n_positive == 0 or n_positive == len(truth):
        roc_auc = None
        pr_auc = None
    else:
        roc_auc = float(roc_auc_score(truth, errors))
        pr_auc = float(average_precision_score(truth, errors))

    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(v) for v in matrix.ravel()
    )

    detected_sequences = 0
    sequences = utils.anomaly_sequences_for(channel_id, labels_frame)
    for start, end in sequences:
        in_range = (windows.end_indices >= start) & (windows.end_indices <= end)
        if bool(np.any(predicted[in_range] == 1)):
            detected_sequences += 1

    return {
        "channel_id": channel_id,
        "threshold": threshold,
        "threshold_source": metadata["threshold_source"],
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "n_test_windows": int(len(truth)),
        "n_anomalous_windows": n_positive,
        "anomalous_window_fraction": float(truth.mean()),
        "n_labelled_sequences": len(sequences),
        "n_sequences_detected": detected_sequences,
        "test_error_mean": float(errors.mean()),
        "test_error_max": float(errors.max()),
        "trained_at": metadata["trained_at"],
        "best_val_loss": metadata["best_val_loss"],
        "epochs_run": metadata["epochs_run"],
    }


def load_forecaster(channel_id: str, device: torch.device) -> tuple[LSTMForecaster, dict]:
    weights_path = config.ARGUS_FORECASTER_DIR / f"{channel_id}.pt"
    meta_path = config.ARGUS_FORECASTER_DIR / f"{channel_id}.json"
    if not weights_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"{channel_id}: no trained forecaster at {weights_path}\n"
            "run: python argus/train.py"
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    described = metadata["model"]
    model = LSTMForecaster(
        hidden_size=int(described["hidden_size"]),
        n_layers=int(described["n_layers"]),
        dropout=float(described["dropout"]),
        window_length=int(described["window_length"]),
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model, metadata


def forecast_errors(
    model: LSTMForecaster,
    windows: argus_dataset.ForecastTestWindows,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    loader = DataLoader(windows.dataset, batch_size=batch_size, shuffle=False)
    errors: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            errors.append(prediction_errors(model, inputs, targets).cpu().numpy())
    return np.concatenate(errors)


def evaluate_forecast_channel(
    channel_id: str, device: torch.device, labels_frame=None
) -> dict[str, object]:
    """Score one channel's forecaster under both scoring conventions."""
    model, metadata = load_forecaster(channel_id, device)
    windows = argus_dataset.load_forecast_test_windows(channel_id, labels=labels_frame)

    raw_errors = forecast_errors(model, windows, device)
    observed = windows.series[windows.target_indices]
    smoothed = argus_detect.smooth_errors(raw_errors)
    detection = argus_detect.detect_anomalies(
        smoothed, observed, already_smoothed=True
    )

    truth = windows.labels.astype(int)
    predicted = detection.flags.astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0
    )

    # The detector flags error that departs from the local mean in *either*
    # direction, so the distance from the mean is the statistic it actually
    # ranks by. Reporting AUC on the raw error alone understates a channel whose
    # anomalies suppress error, which is exactly the case the inverted pass
    # exists for - P-1 scores 0.195 one-sided while being detectable two-sided.
    two_sided = np.abs(smoothed - float(smoothed.mean()))

    n_positive = int(truth.sum())
    if n_positive == 0 or n_positive == len(truth):
        roc_auc = None
        pr_auc = None
        roc_auc_two_sided = None
    else:
        roc_auc = float(roc_auc_score(truth, smoothed))
        pr_auc = float(average_precision_score(truth, smoothed))
        roc_auc_two_sided = float(roc_auc_score(truth, two_sided))

    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(v) for v in matrix.ravel()
    )

    # Labelled sequences are indexed against the raw test series; predictions are
    # indexed against predicted timesteps, which start at the window length.
    # Shifting the predictions back into series coordinates keeps the two
    # comparable instead of silently off by one window.
    offset = int(windows.target_indices[0])
    predicted_in_series = [
        (start + offset, end + offset) for start, end in detection.sequences
    ]
    labelled = [
        (int(start), int(end))
        for start, end in utils.anomaly_sequences_for(channel_id, labels_frame)
    ]
    sequence_metrics = argus_detect.sequence_scores(predicted_in_series, labelled)

    return {
        "channel_id": channel_id,
        "architecture": "lstm_forecaster",
        "threshold": float(detection.threshold),
        "threshold_source": (
            "dynamic: mu + z sigma of the smoothed error, recomputed per batch "
            "from a trailing window by nonparametric search"
        ),
        "final_window_threshold_z": float(detection.search.z),
        "n_threshold_windows": int(detection.n_windows),
        "window_threshold_min": (
            float(min(detection.window_thresholds)) if detection.window_thresholds else None
        ),
        "window_threshold_max": (
            float(max(detection.window_thresholds)) if detection.window_thresholds else None
        ),
        "timesteps_from_inverted_error": int(detection.inverse_contribution),
        "point_wise": {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": roc_auc,
            "roc_auc_two_sided": roc_auc_two_sided,
            "pr_auc": pr_auc,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "true_negative": true_negative,
            "false_negative": false_negative,
        },
        "sequence_level": sequence_metrics,
        "n_predicted_timesteps": int(len(truth)),
        "n_anomalous_timesteps": n_positive,
        "anomalous_fraction": float(truth.mean()),
        "n_flagged_timesteps": int(predicted.sum()),
        "flagged_fraction": float(predicted.mean()),
        "n_labelled_sequences": len(labelled),
        "n_predicted_sequences": len(predicted_in_series),
        "predicted_sequences": predicted_in_series,
        "labelled_sequences": labelled,
        "test_error_mean": float(raw_errors.mean()),
        "test_error_max": float(raw_errors.max()),
        "validation_error_mean": float(metadata["validation_error_mean"]),
        "test_over_validation_error": float(
            raw_errors.mean() / max(float(metadata["validation_error_mean"]), 1e-12)
        ),
        "trained_at": metadata["trained_at"],
        "best_val_loss": metadata["best_val_loss"],
        "epochs_run": metadata["epochs_run"],
    }


def _report_forecaster(results: list[dict[str, object]]) -> dict[str, object]:
    for result in results:
        point = result["point_wise"]
        seq = result["sequence_level"]
        auc = "n/a" if point["roc_auc"] is None else f"{point['roc_auc']:.4f}"
        two_sided = (
            "n/a"
            if point["roc_auc_two_sided"] is None
            else f"{point['roc_auc_two_sided']:.4f}"
        )
        print(
            f"\n  {result['channel_id']}: {result['n_threshold_windows']} threshold "
            f"window(s), final cut at mu + {result['final_window_threshold_z']:.2f} sigma"
        )
        print(
            f"    point-wise      precision {point['precision']:.4f}  "
            f"recall {point['recall']:.4f}  F1 {point['f1']:.4f}"
        )
        print(f"    ROC-AUC         {auc} one-sided, {two_sided} two-sided")
        print(
            f"    sequence-level  precision {seq['precision']:.4f}  "
            f"recall {seq['recall']:.4f}  F1 {seq['f1']:.4f}  "
            f"({seq['true_positive']}/{result['n_labelled_sequences']} found, "
            f"{seq['false_positive']} false)"
        )
        print(
            f"    flagged {result['n_flagged_timesteps']}/"
            f"{result['n_predicted_timesteps']} timesteps "
            f"({result['flagged_fraction']:.1%}) in "
            f"{result['n_predicted_sequences']} sequence(s); "
            f"{result['timesteps_from_inverted_error']} found only by inverted error"
        )

    def mean_of(section: str, key: str) -> float:
        return float(np.mean([r[section][key] for r in results]))

    macro = {
        "point_wise": {
            "precision": mean_of("point_wise", "precision"),
            "recall": mean_of("point_wise", "recall"),
            "f1": mean_of("point_wise", "f1"),
        },
        "sequence_level": {
            "precision": mean_of("sequence_level", "precision"),
            "recall": mean_of("sequence_level", "recall"),
            "f1": mean_of("sequence_level", "f1"),
        },
    }
    aucs = [
        r["point_wise"]["roc_auc"] for r in results if r["point_wise"]["roc_auc"] is not None
    ]
    macro["point_wise"]["roc_auc"] = float(np.mean(aucs)) if aucs else None
    two_sided_aucs = [
        r["point_wise"]["roc_auc_two_sided"]
        for r in results
        if r["point_wise"]["roc_auc_two_sided"] is not None
    ]
    macro["point_wise"]["roc_auc_two_sided"] = (
        float(np.mean(two_sided_aucs)) if two_sided_aucs else None
    )

    found = sum(r["sequence_level"]["true_positive"] for r in results)
    total = sum(r["n_labelled_sequences"] for r in results)
    false_alarms = sum(r["sequence_level"]["false_positive"] for r in results)

    print("\nmacro average")
    print("-------------")
    print(
        f"  point-wise      precision {macro['point_wise']['precision']:.4f}  "
        f"recall {macro['point_wise']['recall']:.4f}  F1 {macro['point_wise']['f1']:.4f}"
    )
    if macro["point_wise"]["roc_auc"] is not None:
        print(
            f"  point-wise      ROC-AUC {macro['point_wise']['roc_auc']:.4f} one-sided, "
            f"{macro['point_wise']['roc_auc_two_sided']:.4f} two-sided"
        )
    print(
        f"  sequence-level  precision {macro['sequence_level']['precision']:.4f}  "
        f"recall {macro['sequence_level']['recall']:.4f}  "
        f"F1 {macro['sequence_level']['f1']:.4f}"
    )
    print(f"  anomaly sequences found: {found}/{total}, {false_alarms} false alarm(s)")

    return {
        "macro_average": macro,
        "sequence_detection": {
            "found": found,
            "total": total,
            "false_alarms": false_alarms,
            "rate": (found / total) if total else None,
        },
    }


def _report_autoencoder(results: list[dict[str, object]]) -> dict[str, object]:
    for result in results:
        auc = "n/a" if result["roc_auc"] is None else f"{result['roc_auc']:.4f}"
        print(
            f"\n  {result['channel_id']}: precision {result['precision']:.4f}  "
            f"recall {result['recall']:.4f}  F1 {result['f1']:.4f}  ROC-AUC {auc}"
        )
        print(
            f"    TP {result['true_positive']}  FP {result['false_positive']}  "
            f"FN {result['false_negative']}  TN {result['true_negative']}  "
            f"({result['n_anomalous_windows']}/{result['n_test_windows']} windows anomalous)"
        )
        print(
            f"    labelled sequences detected: "
            f"{result['n_sequences_detected']}/{result['n_labelled_sequences']}"
        )

    macro = {
        "precision": float(np.mean([r["precision"] for r in results])),
        "recall": float(np.mean([r["recall"] for r in results])),
        "f1": float(np.mean([r["f1"] for r in results])),
    }
    aucs = [r["roc_auc"] for r in results if r["roc_auc"] is not None]
    macro["roc_auc"] = float(np.mean(aucs)) if aucs else None

    total_sequences = sum(r["n_labelled_sequences"] for r in results)
    total_detected = sum(r["n_sequences_detected"] for r in results)

    print("\nmacro average")
    print("-------------")
    print(f"  precision {macro['precision']:.4f}")
    print(f"  recall    {macro['recall']:.4f}")
    print(f"  F1        {macro['f1']:.4f}")
    if macro["roc_auc"] is not None:
        print(f"  ROC-AUC   {macro['roc_auc']:.4f}")
    print(f"  anomaly sequences detected: {total_detected}/{total_sequences}")

    return {
        "macro_average": macro,
        "sequence_detection": {
            "detected": total_detected,
            "total": total_sequences,
            "rate": (total_detected / total_sequences) if total_sequences else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", nargs="*", default=None)
    parser.add_argument(
        "--architecture",
        choices=("forecaster", "autoencoder"),
        default="forecaster",
        help="forecaster writes docs/metrics.json; autoencoder writes the baseline file",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    forecasting = args.architecture == "forecaster"
    model_dir = config.ARGUS_FORECASTER_DIR if forecasting else config.ARGUS_MODEL_DIR
    output_path = config.METRICS_JSON if forecasting else config.BASELINE_METRICS_JSON

    if args.channels:
        channels = args.channels
    else:
        trained = sorted(p.stem for p in model_dir.glob("*.pt"))
        if not trained:
            raise SystemExit(
                f"no trained {args.architecture} models in {model_dir}\n"
                f"run: python argus/train.py --architecture {args.architecture}"
            )
        channels = trained

    print("ARGUS evaluation")
    print(f"device   : {device}")
    print(f"model    : {args.architecture}")
    print(f"channels : {channels}")
    if forecasting:
        print(
            "scoring  : point-wise and sequence-level, threshold derived from the "
            "error stream"
        )
    else:
        print("scoring  : point-wise, fixed p99 threshold from validation error")

    labels_frame = utils.load_labeled_anomalies()

    if forecasting:
        results = [
            evaluate_forecast_channel(channel, device, labels_frame)
            for channel in channels
        ]
        summary = _report_forecaster(results)
        scoring = {
            "modes": ["point-wise", "sequence-level"],
            "label_attribution": "the timestep being predicted",
            "decision_rule": (
                "smoothed absolute prediction error > dynamic threshold, "
                "then weakly separated sequences pruned"
            ),
            "threshold_provenance": (
                "recomputed per batch from a trailing window of the series being "
                "scored, using error magnitudes and telemetry values only; "
                "no labels are read"
            ),
            "detector_settings": asdict(argus_detect.DEFAULT_SETTINGS),
            "smoothing_span": argus_detect.DEFAULT_SETTINGS.smoothing_span,
            "reference": (
                "Hundman et al. 2018, arXiv:1802.04431, nonparametric dynamic "
                "thresholding"
            ),
        }
    else:
        results = [
            evaluate_channel(channel, device, labels_frame) for channel in channels
        ]
        summary = _report_autoencoder(results)
        scoring = {
            "modes": ["point-wise"],
            "label_attribution": "window's final sample",
            "decision_rule": "reconstruction error > fixed per-channel threshold",
            "threshold_percentile": config.THRESHOLD_PERCENTILE,
        }

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generated_by": "argus/evaluate.py",
        "architecture": args.architecture,
        "dataset": "NASA SMAP/MSL Telemanom",
        "scoring": scoring,
        "window_length": config.WINDOW_LENGTH,
        "device": str(device),
        "torch_version": torch.__version__,
        "channels": results,
        **summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nwritten: {output_path}")
    print("this file is the only source of ARGUS performance numbers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
