"""ARGUS detection models.

Two architectures live here, and the difference between them is the whole reason
ARGUS works at all:

`LSTMAutoencoder` rebuilds the window it is given and scores by reconstruction
error. Measured on real NASA channels it reached macro F1 0.224, and P-1 scored
ROC-AUC 0.280 - worse than chance. The cause is structural, not a tuning
problem: 44.5% of the samples inside P-1's labelled anomalies simply repeat the
previous sample, and a flat run is *easier* to rebuild than live telemetry, so
error falls exactly where it should rise. It is kept because that result is
evidence, and deleting the baseline would erase it.

`LSTMForecaster` predicts the next sample from the preceding window and scores by
prediction error. A signal that stops moving contradicts what the recent past
predicted, so a stuck sensor produces a large error instead of a small one. This
is the approach the telemanom authors published for this dataset.
"""

from __future__ import annotations

import torch
from torch import nn

import config


class TemporalAttention(nn.Module):
    """Additive attention pooling the encoder sequence into one context vector.

    Off by default. The baseline must be measured before this is enabled, so any
    improvement it brings can be attributed rather than assumed.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, encoder_outputs: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(encoder_outputs), dim=1)
        return torch.sum(weights * encoder_outputs, dim=1)


class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        n_features: int = 1,
        hidden_units: tuple[int, int] = config.ENCODER_HIDDEN_UNITS,
        window_length: int = config.WINDOW_LENGTH,
        use_attention: bool = config.USE_TEMPORAL_ATTENTION,
    ) -> None:
        super().__init__()
        outer, inner = hidden_units
        self.n_features = n_features
        self.window_length = window_length
        self.use_attention = use_attention
        self.hidden_units = hidden_units

        self.encoder_outer = nn.LSTM(n_features, outer, batch_first=True)
        self.encoder_inner = nn.LSTM(outer, inner, batch_first=True)

        self.attention = TemporalAttention(inner) if use_attention else None

        self.decoder_inner = nn.LSTM(inner, inner, batch_first=True)
        self.decoder_outer = nn.LSTM(inner, outer, batch_first=True)
        self.output = nn.Linear(outer, n_features)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.encoder_outer(x)
        outputs, (hidden, _) = self.encoder_inner(outputs)
        if self.attention is not None:
            return self.attention(outputs)
        return hidden[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encode(x)
        repeated = latent.unsqueeze(1).repeat(1, self.window_length, 1)
        decoded, _ = self.decoder_inner(repeated)
        decoded, _ = self.decoder_outer(decoded)
        return self.output(decoded)

    def describe(self) -> dict[str, object]:
        """Architecture facts recorded alongside every trained checkpoint."""
        return {
            "architecture": "lstm_autoencoder",
            "n_features": self.n_features,
            "encoder_hidden_units": list(self.hidden_units),
            "window_length": self.window_length,
            "use_temporal_attention": self.use_attention,
            "trainable_parameters": sum(
                p.numel() for p in self.parameters() if p.requires_grad
            ),
        }


def reconstruction_errors(model: LSTMAutoencoder, windows: torch.Tensor) -> torch.Tensor:
    """Per-window mean squared reconstruction error."""
    reconstruction = model(windows)
    return torch.mean((reconstruction - windows) ** 2, dim=(1, 2))


class LSTMForecaster(nn.Module):
    """Predicts the next telemetry sample from the preceding window.

    Two stacked LSTM layers with dropout between them, then a linear head on the
    final hidden state. Width and depth follow the telemanom paper (80 units,
    2 layers, dropout 0.3) because that configuration is published against this
    exact dataset; deviating from it would put the burden of proof on us.
    """

    def __init__(
        self,
        n_features: int = 1,
        hidden_size: int = config.FORECASTER_HIDDEN_UNITS,
        n_layers: int = config.FORECASTER_LAYERS,
        dropout: float = config.FORECASTER_DROPOUT,
        window_length: int = config.WINDOW_LENGTH,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.dropout = dropout
        self.window_length = window_length

        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, window, features) -> (batch, features) prediction of step t+1."""
        outputs, _ = self.lstm(x)
        return self.output(outputs[:, -1, :])

    def describe(self) -> dict[str, object]:
        return {
            "architecture": "lstm_forecaster",
            "n_features": self.n_features,
            "hidden_size": self.hidden_size,
            "n_layers": self.n_layers,
            "dropout": self.dropout,
            "window_length": self.window_length,
            "prediction_horizon": 1,
            "trainable_parameters": sum(
                p.numel() for p in self.parameters() if p.requires_grad
            ),
        }


def prediction_errors(
    model: LSTMForecaster, windows: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Absolute error between the predicted next sample and the observed one.

    Absolute rather than squared: the dynamic threshold downstream is expressed
    in standard deviations of this error stream, and squaring inflates the tail
    so heavily that the threshold search is dominated by a handful of points.
    """
    predicted = model(windows)
    return torch.abs(predicted - targets).mean(dim=-1)
