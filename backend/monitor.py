"""Live-telemetry anomaly monitor, and why it is not the trained ARGUS model.

    monitor = LiveMonitor()
    reading = monitor.observe(update)       # -> Reading(detection, early_warning)

ARGUS's trained LSTM forecaster scores the NASA SMAP/MSL channels, which are
dimensionless and per-channel normalised. The simulator and the Pi rig publish volts,
degrees Celsius and degrees of pointing error. There is no honest mapping between
the two: applying the trained model to a voltage would require inventing a scale
factor, and the resulting "anomaly score" would be an artefact of that invention
rather than a measurement.

So the live stream is monitored on its own terms - proximity to mission limits, and
the rate at which a channel is closing on one. That is a weaker detector than the
forecaster, and it is labelled as such in everything it emits. What it is not is a
fabricated number wearing the forecaster's name.

Both paths produce the same ``ArgusDetection`` contract, so CASSANDRA onwards cannot
tell them apart and the pipeline is identical either way. The trained model's
evidence lives in docs/metrics.json; this module makes no claim on it.

Early warning comes from the trend term: a channel heading for a limit is reported
before it arrives, with the projected time to breach, which is the difference
between an alarm and a warning.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import config
import schemas

# How close to a limit counts as anomalous, as a fraction of the span between
# nominal and the limit. Set from the operational limits rather than tuned: at 80%
# of the way to a limit there is still time to plan, and below that the channel is
# inside its normal working range.
LIMIT_FRACTION = 0.80

# Enough history to estimate a slope without reacting to a single noisy sample.
TREND_WINDOW = 20

# A projected breach further out than this is not worth waking anyone for.
EARLY_WARNING_HORIZON_S = 900.0

# How far into its range a channel must already be before a projection is believed.
# Without this, a healthy spacecraft warming towards its thermal equilibrium produces
# a projected overtemperature: the approach is exponential, a straight line through
# its early slope crosses the limit, and the monitor warned about a battery sitting at
# 2% of the way to it. Requiring the channel to be genuinely elevated is what
# separates a trend that means something from the first derivative of settling.
EARLY_WARNING_MIN_FRACTION = 0.40


@dataclass(frozen=True)
class ChannelLimit:
    """One monitored channel: where it sits normally, and where it must not go."""

    channel: str
    nominal: float
    limit: float
    # True when exceeding the limit is the fault, False when falling below it is.
    upper: bool
    anomaly_type: schemas.AnomalyType

    def severity_fraction(self, value: float) -> float:
        """0 at nominal, 1 at the limit, above 1 past it."""
        span = (self.limit - self.nominal) if self.upper else (self.nominal - self.limit)
        if span <= 0:
            return 0.0
        travelled = (value - self.nominal) if self.upper else (self.nominal - value)
        return travelled / span


LIMITS: tuple[ChannelLimit, ...] = (
    ChannelLimit(
        channel="battery_temp",
        # The sunlit, heaters-off equilibrium of the thermal design, so "0" means
        # genuinely nominal rather than a round number. A reference that disagrees
        # with where a healthy spacecraft actually sits makes every fraction wrong.
        nominal=20.0,
        limit=config.BATTERY_TEMP_MAX_C,
        upper=True,
        anomaly_type="BATT_THERMAL",
    ),
    ChannelLimit(
        channel="battery_voltage",
        nominal=28.0,
        limit=config.BATTERY_VOLTAGE_MIN_V,
        upper=False,
        # A bus voltage sag is a power fault, not a thermal one. It is reported under
        # the battery anomaly type because the contract fixes three types and this is
        # the battery-side one; the distinction is then made properly by CASSANDRA,
        # which diagnoses a sag as an eclipse power deficit rather than a thermal
        # fault. The coarse label costs nothing because nothing downstream acts on it
        # alone.
        anomaly_type="BATT_THERMAL",
    ),
    ChannelLimit(
        channel="attitude_error",
        nominal=0.04,
        limit=config.ATTITUDE_ERROR_MAX_DEG,
        upper=True,
        anomaly_type="ADCS_DRIFT",
    ),
    ChannelLimit(
        channel="reaction_wheel_rpm",
        nominal=1500.0,
        limit=config.WHEEL_RPM_MAX,
        upper=True,
        anomaly_type="WHEEL_SATURATION",
    ),
    ChannelLimit(
        channel="comms_snr",
        nominal=14.5,
        limit=config.COMMS_SNR_MIN_DB,
        upper=False,
        anomaly_type="COMMS_DEGRADE",
    ),
    ChannelLimit(
        channel="solar_current",
        nominal=9.2,
        limit=config.SOLAR_CURRENT_MIN_A,
        upper=False,
        anomaly_type="SOLAR_DEGRADE",
    ),
)


@dataclass(frozen=True)
class Reading:
    """What one sample produced.

    Both results come back from the single ingesting call, rather than from separate
    methods, because the trend estimate needs the history that ingestion builds. Two
    entry points meant the caller's ordering decided whether early warnings worked
    at all, which is a trap not worth leaving in place.
    """

    detection: schemas.ArgusDetection | None = None
    early_warning: schemas.EarlyWarningEvent | None = None

    @property
    def opens_incident(self) -> bool:
        """Whether this reading justifies committing the whole pipeline.

        An early warning is worth showing an operator and is not an incident. The
        rule lives here so that every caller applies the same one: when the live
        loop and the injection endpoint each decided for themselves, the loop opened
        an incident on a projection and asked for approval to switch off the heaters
        of a completely healthy spacecraft.
        """
        return self.detection is not None and not self.detection.is_early_warning


@dataclass
class LiveMonitor:
    """Watches the live stream against mission limits.

    ``cooldown_ticks`` stops one developing fault producing a detection on every
    sample. Without it a slow thermal drift would open a new incident every second
    and the operator would be triaging the alarm system instead of the spacecraft.
    """

    cooldown_ticks: int = 30
    history: dict[str, deque[tuple[float, float]]] = field(default_factory=dict)
    _tick: int = 0
    _last_detection_tick: int | None = None

    def observe(self, update: schemas.TelemetryUpdate) -> Reading:
        """Ingest one sample and score it."""
        self._tick += 1
        channels = update.channels.model_dump()

        scores: dict[str, float] = {}
        for limit in LIMITS:
            value = float(channels[limit.channel])
            series = self.history.setdefault(limit.channel, deque(maxlen=TREND_WINDOW))
            series.append((float(self._tick), value))
            scores[limit.channel] = round(max(0.0, limit.severity_fraction(value)), 4)

        breaching = [limit for limit in LIMITS if scores[limit.channel] >= LIMIT_FRACTION]
        projected = self._projected_breaches(scores)

        warning = (
            schemas.EarlyWarningEvent(
                channel=projected[0][0].channel, eta_seconds=round(projected[0][1], 1)
            )
            if projected
            else None
        )

        if not breaching and not projected:
            return Reading()

        if self._last_detection_tick is not None and (
            self._tick - self._last_detection_tick
        ) < self.cooldown_ticks:
            return Reading(early_warning=warning)
        self._last_detection_tick = self._tick

        early = not breaching
        leader = (
            max(breaching, key=lambda limit: scores[limit.channel])
            if breaching
            else projected[0][0]
        )
        worst = scores[leader.channel]

        # Confidence is the distance travelled towards the limit, capped. It is a
        # margin fraction and nothing more - it is not the forecaster's confidence
        # and is not comparable with it.
        confidence = min(0.99, max(0.35, worst if not early else 0.35 + 0.4 * worst))

        return Reading(
            detection=schemas.ArgusDetection(
                satellite_id=update.satellite_id,
                anomaly_type=leader.anomaly_type,
                confidence=round(confidence, 4),
                severity=self._severity(worst, early),
                channel_errors={
                    channel: value for channel, value in scores.items() if value > 0.0
                },
                timestamp=update.timestamp,
                is_early_warning=early,
            ),
            early_warning=warning,
        )

    def reset(self) -> None:
        self.history.clear()
        self._tick = 0
        self._last_detection_tick = None

    def _projected_breaches(
        self, scores: dict[str, float]
    ) -> list[tuple[ChannelLimit, float]]:
        """Channels trending towards a limit, soonest first.

        Slope is a least-squares fit over the recent window rather than a
        difference between two samples, so sensor noise does not produce a
        projected breach that disappears on the next tick.
        """
        found: list[tuple[ChannelLimit, float]] = []
        for limit in LIMITS:
            series = self.history.get(limit.channel)
            if not series or len(series) < TREND_WINDOW:
                continue
            fraction = scores[limit.channel]
            if fraction >= LIMIT_FRACTION or fraction < EARLY_WARNING_MIN_FRACTION:
                continue

            slope = _slope([point[0] for point in series], [point[1] for point in series])
            approaching = slope > 0 if limit.upper else slope < 0
            if not approaching or slope == 0:
                continue

            remaining = (
                (limit.limit - series[-1][1]) if limit.upper else (series[-1][1] - limit.limit)
            )
            eta = remaining / abs(slope)
            if 0 < eta <= EARLY_WARNING_HORIZON_S:
                found.append((limit, eta))

        return sorted(found, key=lambda item: item[1])

    @staticmethod
    def _severity(fraction: float, early_warning: bool) -> schemas.Severity:
        if early_warning:
            return "LOW"
        if fraction >= 1.0:
            return "HIGH"
        if fraction >= 0.9:
            return "MEDIUM"
        return "LOW"


def _slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator
