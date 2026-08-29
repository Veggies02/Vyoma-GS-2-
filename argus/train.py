"""Train ARGUS on real NASA Telemanom channels.

One model per channel. Training uses nominal history only; the anomaly
threshold is the 99th percentile of validation reconstruction error, computed
from the model's own held-out predictions rather than chosen by hand.

    python argus/train.py --benchmark          # time one epoch, save nothing
    python argus/train.py                      # train the selected channels
    python argus/train.py --channels P-1 T-13  # train specific channels

Every checkpoint is written with a metadata sidecar recording the measured
epoch count, losses, threshold and wall clock, so any later claim about this
model traces to this run.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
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
from exploration import utils as exploration_utils  # noqa: E402

SELECTION_PATH = REPO_ROOT / "docs" / "channel_selection.json"
DEFAULT_SEED = 1729

# Any percentile threshold at or below this is treated as collapsed, not strict.
DEGENERATE_THRESHOLD = 1e-9


class DegenerateChannelError(RuntimeError):
    """Raised when a channel cannot yield a meaningful detection threshold."""


def check_channel_trainable(channel_id: str) -> dict[str, float]:
    """Refuse a flat training series before spending an epoch on it.

    Checking the threshold after training is too late and too weak: a partly
    trained model still has some reconstruction error, so the threshold looks
    non-zero for a channel that is fundamentally undetectable. The property that
    actually disqualifies a channel is a property of the data, so it is measured
    on the data.
    """
    series = exploration_utils.load_channel(channel_id, "train")[
        :, config.TELEMANOM_VALUE_COLUMN
    ]
    train_std = float(series.std())
    unique_values = int(np.unique(series).size)
    if train_std < config.MIN_TRAIN_STD or unique_values < config.MIN_TRAIN_UNIQUE_VALUES:
        raise DegenerateChannelError(
            f"{channel_id}: training series has std {train_std:.3e} and "
            f"{unique_values} distinct value(s), below the required "
            f"std {config.MIN_TRAIN_STD:g} / {config.MIN_TRAIN_UNIQUE_VALUES} values. "
            "A reconstruction-error threshold learned from this is meaningless. "
            "Run scripts/select_channels.py to pick a channel with real variability."
        )
    return {"train_std": train_std, "train_unique_values": unique_values}


def selected_channels() -> list[str]:
    """Channels chosen by scripts/select_channels.py, never hardcoded here."""
    if not SELECTION_PATH.is_file():
        raise SystemExit(
            f"no channel selection at {SELECTION_PATH}\n"
            "run: python scripts/select_channels.py"
        )
    record = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    channels = [entry["channel_id"] for entry in record.get("selection", [])]
    if not channels:
        raise SystemExit(f"{SELECTION_PATH} contains no selected channels")
    return channels


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> float:
    """One pass. Training when an optimizer is supplied, evaluation otherwise.

    Handles both objectives: the autoencoder's target is its own input, so the
    loader yields bare windows, while the forecaster's loader yields
    (history, next value) pairs.
    """
    training = optimizer is not None
    model.train(training)

    total = 0.0
    count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            if isinstance(batch, (tuple, list)):
                inputs, targets = batch[0].to(device), batch[1].to(device)
            else:
                inputs = batch.to(device)
                targets = inputs

            output = model(inputs)
            loss = criterion(output, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += float(loss.item()) * inputs.size(0)
            count += inputs.size(0)
    return total / max(1, count)


def validation_errors(
    model: LSTMAutoencoder, loader: DataLoader, device: torch.device
) -> np.ndarray:
    model.eval()
    errors: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            errors.append(reconstruction_errors(model, batch).cpu().numpy())
    return np.concatenate(errors) if errors else np.array([])


def train_channel(
    channel_id: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    device: torch.device,
    seed: int = DEFAULT_SEED,
    save: bool = True,
    use_attention: bool = config.USE_TEMPORAL_ATTENTION,
) -> dict[str, object]:
    """Train one channel and return the measured record of that run."""
    set_seed(seed)

    variability = check_channel_trainable(channel_id)
    windows = argus_dataset.load_training_windows(channel_id)
    train_loader = DataLoader(windows.train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(windows.validation, batch_size=batch_size, shuffle=False)

    model = LSTMAutoencoder(use_attention=use_attention).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    print(
        f"\n{channel_id}: {windows.n_train} train / {windows.n_validation} validation "
        f"windows, {model.describe()['trainable_parameters']:,} parameters"
    )

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epoch_times: list[float] = []
    history: list[dict[str, float]] = []
    epochs_without_improvement = 0

    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss = _epoch(model, train_loader, criterion, optimizer, device)
        val_loss = _epoch(model, val_loader, criterion, None, device)
        epoch_time = time.perf_counter() - epoch_start
        epoch_times.append(epoch_time)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
             "seconds": round(epoch_time, 3)}
        )

        improved = val_loss < best_val - 1e-7
        if improved:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"  epoch {epoch:>3}/{epochs}  train {train_loss:.6f}  val {val_loss:.6f}"
            f"  {epoch_time:.2f}s{'  *' if improved else ''}"
        )

        if epochs_without_improvement >= patience:
            print(f"  early stop: no improvement for {patience} epochs")
            break

    wall_clock = time.perf_counter() - started

    if best_state is not None:
        model.load_state_dict(best_state)

    errors = validation_errors(model, val_loader, device)
    if errors.size == 0:
        raise RuntimeError(f"{channel_id}: no validation errors produced")
    threshold = float(np.percentile(errors, config.THRESHOLD_PERCENTILE))

    # A threshold at zero is not a strict detector, it is a broken one: every
    # test window with any reconstruction error at all exceeds it, so recall goes
    # to 1.0 and the number is meaningless. This happens when the training series
    # is flat enough to be reconstructed exactly. Refuse to save such a model
    # rather than let a metric be computed from it.
    if threshold <= DEGENERATE_THRESHOLD:
        raise DegenerateChannelError(
            f"{channel_id}: threshold collapsed to {threshold:.3e} "
            f"(validation error max {errors.max():.3e}). The training series is "
            "too flat for reconstruction-based detection. Re-run "
            "scripts/select_channels.py to pick a channel with real variability."
        )

    record: dict[str, object] = {
        "channel_id": channel_id,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "epochs_requested": epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "threshold": threshold,
        "threshold_percentile": config.THRESHOLD_PERCENTILE,
        "threshold_source": "99th percentile of held-out validation reconstruction error",
        "validation_error_mean": float(errors.mean()),
        "validation_error_max": float(errors.max()),
        "train_series_std": variability["train_std"],
        "train_series_unique_values": variability["train_unique_values"],
        "n_train_windows": windows.n_train,
        "n_validation_windows": windows.n_validation,
        "window_length": config.WINDOW_LENGTH,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "device": str(device),
        "wall_clock_s": round(wall_clock, 2),
        "mean_epoch_s": round(float(np.mean(epoch_times)), 3) if epoch_times else None,
        "history": history,
        "model": model.describe(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
    }

    if save:
        config.ARGUS_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        weights_path = config.ARGUS_MODEL_DIR / f"{channel_id}.pt"
        meta_path = config.ARGUS_MODEL_DIR / f"{channel_id}.json"
        torch.save(model.state_dict(), weights_path)
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"  saved {weights_path.name} and {meta_path.name}")
        print(f"  threshold {threshold:.6f} (p{config.THRESHOLD_PERCENTILE:g} of validation error)")

    return record


def forecast_validation_errors(
    model: LSTMForecaster, loader: DataLoader, device: torch.device
) -> np.ndarray:
    model.eval()
    errors: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            errors.append(prediction_errors(model, inputs, targets).cpu().numpy())
    return np.concatenate(errors) if errors else np.array([])


def train_forecaster_channel(
    channel_id: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    device: torch.device,
    seed: int = DEFAULT_SEED,
    save: bool = True,
) -> dict[str, object]:
    """Train the one-step forecaster for a channel and record the run."""
    set_seed(seed)

    variability = check_channel_trainable(channel_id)
    windows = argus_dataset.load_forecast_training_windows(channel_id)
    train_loader = DataLoader(windows.train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(windows.validation, batch_size=batch_size, shuffle=False)

    model = LSTMForecaster().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    print(
        f"\n{channel_id}: {windows.n_train} train / {windows.n_validation} validation "
        f"pairs, {model.describe()['trainable_parameters']:,} parameters"
    )

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epoch_times: list[float] = []
    history: list[dict[str, float]] = []
    epochs_without_improvement = 0

    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss = _epoch(model, train_loader, criterion, optimizer, device)
        val_loss = _epoch(model, val_loader, criterion, None, device)
        epoch_time = time.perf_counter() - epoch_start
        epoch_times.append(epoch_time)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
             "seconds": round(epoch_time, 3)}
        )

        improved = val_loss < best_val - 1e-7
        if improved:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"  epoch {epoch:>3}/{epochs}  train {train_loss:.6f}  val {val_loss:.6f}"
            f"  {epoch_time:.2f}s{'  *' if improved else ''}"
        )

        if epochs_without_improvement >= patience:
            print(f"  early stop: no improvement for {patience} epochs")
            break

    wall_clock = time.perf_counter() - started

    if best_state is not None:
        model.load_state_dict(best_state)

    errors = forecast_validation_errors(model, val_loader, device)
    if errors.size == 0:
        raise RuntimeError(f"{channel_id}: no validation errors produced")

    # Recorded for comparison against the test error stream, which is how the
    # baseline's threshold-transfer failure was found. Detection itself does not
    # use a fixed threshold: argus/detect.py derives one from the error stream
    # being scored.
    smoothed = argus_detect.smooth_errors(errors)
    fallback_threshold = float(np.percentile(errors, config.THRESHOLD_PERCENTILE))
    if fallback_threshold <= DEGENERATE_THRESHOLD:
        raise DegenerateChannelError(
            f"{channel_id}: validation prediction error collapsed to "
            f"{fallback_threshold:.3e}. The channel is predictable to machine "
            "precision, so no error signal exists to threshold."
        )

    record: dict[str, object] = {
        "channel_id": channel_id,
        "architecture": "lstm_forecaster",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "epochs_requested": epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "detection": "dynamic threshold from argus/detect.py, not a fixed cut",
        "fallback_threshold": fallback_threshold,
        "threshold_percentile": config.THRESHOLD_PERCENTILE,
        "validation_error_mean": float(errors.mean()),
        "validation_error_std": float(errors.std()),
        "validation_error_max": float(errors.max()),
        "validation_smoothed_error_mean": float(smoothed.mean()),
        "validation_smoothed_error_std": float(smoothed.std()),
        "error_smoothing_span": argus_detect.DEFAULT_SETTINGS.smoothing_span,
        "train_series_std": variability["train_std"],
        "train_series_unique_values": variability["train_unique_values"],
        "n_train_windows": windows.n_train,
        "n_validation_windows": windows.n_validation,
        "window_length": config.WINDOW_LENGTH,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "device": str(device),
        "wall_clock_s": round(wall_clock, 2),
        "mean_epoch_s": round(float(np.mean(epoch_times)), 3) if epoch_times else None,
        "history": history,
        "model": model.describe(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
    }

    if save:
        config.ARGUS_FORECASTER_DIR.mkdir(parents=True, exist_ok=True)
        weights_path = config.ARGUS_FORECASTER_DIR / f"{channel_id}.pt"
        meta_path = config.ARGUS_FORECASTER_DIR / f"{channel_id}.json"
        torch.save(model.state_dict(), weights_path)
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"  saved forecaster/{weights_path.name} and forecaster/{meta_path.name}")
        print(
            f"  validation error mean {errors.mean():.6f} "
            f"std {errors.std():.6f} max {errors.max():.6f}"
        )

    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", nargs="*", default=None, help="channel IDs to train")
    parser.add_argument(
        "--architecture",
        choices=("forecaster", "autoencoder"),
        default="forecaster",
        help="forecaster is the shipped detector; autoencoder reproduces the baseline",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--attention",
        action="store_true",
        help="enable temporal attention (off by default until the baseline is proven)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="train one epoch on one channel to measure epoch cost, saving nothing",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    channels = args.channels or selected_channels()
    forecasting = args.architecture == "forecaster"

    def fit(channel: str, epochs: int, save: bool) -> dict[str, object]:
        if forecasting:
            return train_forecaster_channel(
                channel_id=channel,
                epochs=epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                patience=args.patience,
                device=device,
                seed=args.seed,
                save=save,
            )
        return train_channel(
            channel_id=channel,
            epochs=epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            patience=args.patience,
            device=device,
            seed=args.seed,
            save=save,
            use_attention=args.attention,
        )

    def window_count(channel: str) -> int:
        if forecasting:
            return argus_dataset.load_forecast_training_windows(channel).n_train
        return argus_dataset.load_training_windows(channel).n_train

    print("ARGUS training")
    print(f"device   : {device}" + ("" if device.type == "cuda" else " (no CUDA device visible)"))
    print(f"channels : {channels}")
    print(f"model    : {args.architecture}")
    if forecasting:
        print(
            f"window   : {config.WINDOW_LENGTH} history -> 1 step ahead, "
            "detection threshold is dynamic (argus/detect.py)"
        )
    else:
        print(f"window   : {config.WINDOW_LENGTH}, attention: {args.attention}")

    if args.benchmark:
        channel = channels[0]
        print(f"\nbenchmark: 1 epoch on {channel}, nothing will be saved")
        record = fit(channel, epochs=1, save=False)
        per_epoch = record["mean_epoch_s"]
        measured_windows = int(record["n_train_windows"])
        print("\nmeasured")
        print("--------")
        print(f"  epoch time        : {per_epoch}s on {channel}")
        print(f"  train windows     : {measured_windows}")
        print(f"  parameters        : {record['model']['trainable_parameters']:,}")

        # Cost scales with window count, which differs per channel, so extrapolate
        # from the real per-window rate rather than assuming every channel
        # matches the one just benchmarked.
        window_counts: dict[str, int] = {}
        for name in channels:
            try:
                window_counts[name] = window_count(name)
            except (ValueError, OSError) as exc:
                print(f"  cannot size {name}: {exc}")
        total_windows = sum(window_counts.values())

        print("\n  train windows per channel")
        for name, count in window_counts.items():
            print(f"    {name:<6} {count:>6}")
        print(f"    {'total':<6} {total_windows:>6}")

        if isinstance(per_epoch, float) and measured_windows:
            per_window = per_epoch / measured_windows
            print(f"\n  rate              : {per_window * 1000:.3f} ms per window per epoch")
            print("  estimated wall clock for all channels:")
            for budget in (20, 30, 60):
                total = per_window * total_windows * budget
                print(f"    {budget:>3} epochs : {total / 60.0:>5.1f} min")
            print(
                f"  early stopping (patience {args.patience}) will usually cut this,"
                " so treat these as ceilings"
            )
        print("\nnothing was saved. no metrics.json is produced by benchmarking.")
        return 0

    records = []
    rejected: list[str] = []
    for channel in channels:
        try:
            records.append(fit(channel, epochs=args.epochs, save=True))
        except DegenerateChannelError as exc:
            print(f"  REJECTED {exc}")
            rejected.append(channel)

    print("\ntrained")
    print("-------")
    for record in records:
        detail = (
            f"val error mean {record['validation_error_mean']:.6f}"
            if forecasting
            else f"threshold {record['threshold']:.6f}"
        )
        print(
            f"  {record['channel_id']:<6} best val {record['best_val_loss']:.6f} "
            f"at epoch {record['best_epoch']}/{record['epochs_run']}, "
            f"{detail}, {record['wall_clock_s']}s"
        )
    for channel in rejected:
        print(f"  {channel:<6} REJECTED, nothing saved")

    if not records:
        print("\nno channel produced a usable model")
        return 1
    print("\nnext: python argus/evaluate.py   (writes docs/metrics.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
