"""Diagnose why ARGUS scores the way it does, using the trained models.

Poor metrics are a symptom. This script asks which cause is producing them, so
the fix is chosen from evidence instead of guessed:

* train/test distribution shift - the model is reconstructing a series whose
  baseline moved, so error is high everywhere and carries no anomaly signal
* inverted anomalies - the labelled anomalies are flatter or smoother than
  nominal data, so a reconstruction model finds them *easier*, pushing error
  down exactly where it should rise (this drives ROC-AUC below 0.5)
* threshold placement - the ranking is informative but the cut is in the
  wrong place

    python scripts/diagnose_argus.py

Writes docs/argus_diagnosis.json. Trains nothing and changes no weights.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from argus import dataset as argus_dataset  # noqa: E402
from argus import evaluate as argus_evaluate  # noqa: E402
from exploration import utils  # noqa: E402


def flat_run_fraction(series: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of masked samples whose value repeats the previous sample.

    A stuck sensor or a flat-lined signal is trivial for a reconstruction model,
    which is how an anomaly ends up with lower error than nominal data.
    """
    if mask.sum() == 0:
        return float("nan")
    repeats = np.zeros(len(series), dtype=bool)
    repeats[1:] = series[1:] == series[:-1]
    return float(repeats[mask].mean())


def diagnose(channel_id: str, device: torch.device, labels_frame) -> dict[str, object]:
    train_series = utils.load_values(channel_id, "train")
    test_series = utils.load_values(channel_id, "test")

    model, metadata = argus_evaluate.load_trained(channel_id, device)
    windows = argus_dataset.load_test_windows(channel_id, labels=labels_frame)
    errors = argus_evaluate.channel_errors(model, windows, device)

    anomalous = windows.labels.astype(bool)
    nominal = ~anomalous

    sample_mask = utils.anomaly_mask(channel_id, labels_frame).astype(bool)

    error_in = float(errors[anomalous].mean()) if anomalous.any() else float("nan")
    error_out = float(errors[nominal].mean()) if nominal.any() else float("nan")

    auc = (
        float(roc_auc_score(windows.labels, errors))
        if 0 < anomalous.sum() < len(anomalous)
        else None
    )

    return {
        "channel_id": channel_id,
        "threshold": float(metadata["threshold"]),
        "roc_auc": auc,
        "inverted": bool(auc is not None and auc < 0.5),
        "distribution": {
            "train_mean": float(train_series.mean()),
            "train_std": float(train_series.std()),
            "train_min": float(train_series.min()),
            "train_max": float(train_series.max()),
            "test_mean": float(test_series.mean()),
            "test_std": float(test_series.std()),
            "test_min": float(test_series.min()),
            "test_max": float(test_series.max()),
            "mean_shift_in_train_sigma": float(
                abs(test_series.mean() - train_series.mean())
                / max(train_series.std(), 1e-12)
            ),
            "test_values_outside_train_range_fraction": float(
                np.mean(
                    (test_series < train_series.min()) | (test_series > train_series.max())
                )
            ),
        },
        "error_separation": {
            "mean_error_on_anomalous_windows": error_in,
            "mean_error_on_nominal_windows": error_out,
            "ratio_anomalous_over_nominal": (
                float(error_in / error_out) if error_out else None
            ),
            "validation_error_mean_at_training": float(
                metadata["validation_error_mean"]
            ),
            "test_error_mean": float(errors.mean()),
            "test_over_validation_error": float(
                errors.mean() / max(metadata["validation_error_mean"], 1e-12)
            ),
        },
        "anomaly_shape": {
            "flat_run_fraction_inside_anomalies": flat_run_fraction(
                test_series, sample_mask
            ),
            "flat_run_fraction_outside_anomalies": flat_run_fraction(
                test_series, ~sample_mask
            ),
            "std_inside_anomalies": float(test_series[sample_mask].std())
            if sample_mask.any()
            else float("nan"),
            "std_outside_anomalies": float(test_series[~sample_mask].std()),
        },
        "best_achievable_f1_on_this_ranking": best_f1(windows.labels, errors),
    }


def best_f1(truth: np.ndarray, errors: np.ndarray) -> dict[str, float]:
    """Best F1 any threshold could reach on this error ranking.

    Separates "the model cannot rank anomalies" from "the threshold is misplaced".
    This is an oracle number for diagnosis only and is never used as a metric.
    """
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(truth, errors)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best = int(np.argmax(f1))
    return {
        "f1": float(f1[best]),
        "at_threshold": float(thresholds[min(best, len(thresholds) - 1)]),
        "precision": float(precision[best]),
        "recall": float(recall[best]),
    }


def main() -> int:
    device = torch.device("cpu")
    channels = sorted(p.stem for p in config.ARGUS_MODEL_DIR.glob("*.pt"))
    if not channels:
        raise SystemExit("no trained models; run python argus/train.py")

    labels_frame = utils.load_labeled_anomalies()
    results = [diagnose(channel, device, labels_frame) for channel in channels]

    print("ARGUS diagnosis")
    print("=" * 78)
    for entry in results:
        dist = entry["distribution"]
        sep = entry["error_separation"]
        shape = entry["anomaly_shape"]
        auc = "n/a" if entry["roc_auc"] is None else f"{entry['roc_auc']:.4f}"
        print(f"\n{entry['channel_id']}  ROC-AUC {auc}"
              f"{'   <-- INVERTED' if entry['inverted'] else ''}")
        print(f"  train  mean {dist['train_mean']:+.4f} std {dist['train_std']:.4f} "
              f"range [{dist['train_min']:+.3f}, {dist['train_max']:+.3f}]")
        print(f"  test   mean {dist['test_mean']:+.4f} std {dist['test_std']:.4f} "
              f"range [{dist['test_min']:+.3f}, {dist['test_max']:+.3f}]")
        print(f"  mean shift {dist['mean_shift_in_train_sigma']:.2f} train-sigma, "
              f"{dist['test_values_outside_train_range_fraction']:.1%} of test "
              "outside train range")
        print(f"  error on anomalous windows {sep['mean_error_on_anomalous_windows']:.5f} "
              f"vs nominal {sep['mean_error_on_nominal_windows']:.5f} "
              f"(ratio {sep['ratio_anomalous_over_nominal']:.2f})")
        print(f"  test error is {sep['test_over_validation_error']:.2f}x the "
              "validation error the threshold came from")
        print(f"  repeated-value fraction inside anomalies "
              f"{shape['flat_run_fraction_inside_anomalies']:.1%} vs outside "
              f"{shape['flat_run_fraction_outside_anomalies']:.1%}")
        print(f"  std inside anomalies {shape['std_inside_anomalies']:.4f} vs "
              f"outside {shape['std_outside_anomalies']:.4f}")
        best = entry["best_achievable_f1_on_this_ranking"]
        print(f"  best F1 any threshold could reach on this ranking: {best['f1']:.4f} "
              f"(P {best['precision']:.3f} R {best['recall']:.3f})")

    inverted = [e["channel_id"] for e in results if e["inverted"]]
    shifted = [
        e["channel_id"]
        for e in results
        if e["distribution"]["mean_shift_in_train_sigma"] > 1.0
    ]

    print("\n" + "=" * 78)
    print("summary")
    print(f"  inverted channels (error lower on anomalies): {inverted or 'none'}")
    print(f"  channels with >1 sigma train/test mean shift : {shifted or 'none'}")

    output = REPO_ROOT / "docs" / "argus_diagnosis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "generated_by": "scripts/diagnose_argus.py",
                "purpose": "explain ARGUS metrics; not a source of reported metrics",
                "channels": results,
                "inverted_channels": inverted,
                "shifted_channels": shifted,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwritten: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
